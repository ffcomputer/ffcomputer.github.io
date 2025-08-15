import torch
import torch.nn as nn
import torch.nn.functional as F
from task.obstacle.head.sparse4d_util.layers import linear_relu_ln
from util.transformer_util import xavier_init, constant_init
from util.projection_util import distort_points_fisheye, distort_points_pinhole


class DeformableFeatureAggregation(nn.Module):
    def __init__(self, embed_dims, num_groups, num_levels, num_cams,
                 use_camera_embed, kps_generator,
                 proj_drop_ratio=0.15, attn_drop_ratio=0.0, residual_mode='add', num_image_kpt=0):
        super(DeformableFeatureAggregation, self).__init__()

        assert embed_dims % num_groups == 0
        self.group_dims = int(embed_dims / num_groups)
        self.embed_dims = embed_dims
        self.num_groups = num_groups
        self.num_levels = num_levels
        self.num_cams = num_cams
        self.use_camera_embed = use_camera_embed
        self.kps_generator = kps_generator
        self.num_pts = self.kps_generator.num_pts
        self.proj_drop = nn.Dropout(proj_drop_ratio)
        self.attn_drop_ratio = attn_drop_ratio
        self.residual_mode = residual_mode
        self.num_image_kpt = num_image_kpt
        self.key_points_offset_fc = nn.Linear(embed_dims, self.num_image_kpt * self.kps_generator.num_pts * 2)

        if self.use_camera_embed:
            # 12:  3x3 rot matrix and 3x1 trans matrix
            self.camera_encoder = nn.Sequential(*linear_relu_ln(embed_dims, 1, 2, 12))
            self.weights_fc = nn.Linear(embed_dims, num_groups * num_levels * self.num_pts * (self.num_image_kpt + 1))
        else:
            self.camera_encoder = None
            self.weights_fc = nn.Linear(embed_dims, num_groups * num_cams * num_levels * self.num_pts)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.linear_layer = nn.Linear(
            num_cams,
            1,
            bias=False
        )
        self.init_weights()

    def init_weights(self):
        constant_init(self.weights_fc, val=0.0, bias=0.0)
        constant_init(self.key_points_offset_fc, val=0.0, bias=0.0)
        xavier_init(self.output_proj, distribution="uniform", bias=0.0)
        linear_layer_weight = torch.ones(
            self.linear_layer.weight.size(), dtype=self.linear_layer.weight.dtype
        )
        self.linear_layer.weight = torch.nn.Parameter(
            linear_layer_weight, requires_grad=False
        )

    def forward(self, instance_feature, anchor, anchor_embed, feature_maps, metas):
        key_points = self.kps_generator(anchor)
        camera_embed_feature = None
        if self.use_camera_embed is not None:
            camera_embed_feature = self.get_camera_embed_feature(instance_feature, anchor_embed, metas)
        weights = self.get_weights(instance_feature, anchor_embed, camera_embed_feature)

        key_points_offsets = self.key_points_offset_fc(camera_embed_feature).permute(0, 2, 1, 3)  # bs * 6 * 100 * 160
        bs, _, num_anchor = key_points_offsets.shape[:3]
        point_offsets = key_points_offsets.reshape(bs, self.num_cams, num_anchor, self.kps_generator.num_pts,
                                                   self.num_image_kpt, 2)
        features = self.feature_sampling(feature_maps, key_points, point_offsets, self.num_image_kpt + 1, metas)
        features = self.multi_view_level_fusion(features, weights)
        features = features.sum(dim=2)  # fuse multi-point features
        output = self.output_proj(features)
        if self.residual_mode == 'add':
            output = output + instance_feature
        elif self.residual_mode == 'cat':
            output = torch.cat([output, instance_feature], dim=-1)
        return output

    def get_camera_embed_feature(self, instance_feature, anchor_embed, metas):
        feature = instance_feature + anchor_embed

        projection_mat = metas["projection_mat"][:, :, :3, :].flatten(2, 3).to(feature.device)
        camera_embed = self.camera_encoder(projection_mat)  # bs, num_cams, embed_dims
        # bs,num_anchors,1,embed_dims + bs,1,num_cams,embed_dims -> bs,num_anchors,num_cams,embed_dims
        feature = feature[:, :, None, :] + camera_embed[:, None, :, :]
        return feature

    def get_weights(self, instance_feature, anchor_embed, camera_embed_feature):
        bs, num_anchor = instance_feature.shape[:2]
        if camera_embed_feature is not None:
            feature = camera_embed_feature
        else:
            feature = instance_feature + anchor_embed
        weights = (
            self.weights_fc(feature)
            .reshape(bs, num_anchor, -1, self.num_groups)
            .softmax(dim=-2)
        )

        return weights

    def multi_view_level_fusion(self, features, weights):
        bs, num_anchor = weights.shape[:2]
        features = weights[..., None] * features.reshape(
            features.shape[:-1] + (self.num_groups, self.group_dims)
        )
        permute_features = features.reshape(
            features.shape[:2] + (self.num_cams, -1, self.num_groups, self.group_dims)).permute(0, 1, 3, 4, 5, 2)
        features = self.linear_layer(permute_features).squeeze(-1)
        features = features.reshape(bs, num_anchor, self.num_pts * (self.num_image_kpt + 1) * self.num_levels,
                                    self.embed_dims)
        return features

    def feature_sampling(self, feature_maps, key_points, point_offsets, num_image_kpt, metas):
        num_cams = len(feature_maps)
        image_wh = metas['image_wh']
        bs, num_anchor, num_pts = key_points.shape[:3]
        points_2d = project_points(key_points, metas)
        points_2d = points_2d.unsqueeze(dim=4)
        if point_offsets is not None:
            point_offsets = point_offsets / image_wh[:, :, None, None, None, :]
            kps_new = points_2d + point_offsets  # [0, 1] ,  [-1, 1] => [-1, 2]  ([bs, 6, polyline, 20, 4, 2])
            points_2d = torch.cat([points_2d, kps_new], dim=4)

        points_2d = points_2d * 2 - 1
        points_2d = points_2d.reshape(bs, num_cams, num_anchor, num_pts * num_image_kpt,
                                      2)  # [1, 6, 100, 100, 2])   dim 3 :: 5

        output = []
        for cam_idx in range(num_cams):
            feature_maps_cam = feature_maps[cam_idx]
            points_2d_cam = points_2d[:, cam_idx]

            came_size = feature_maps_cam[-1].shape[-2:]
            for fm in feature_maps_cam:
                feature_map_upsampled = [
                    F.interpolate(fm, size=came_size, mode='bilinear', align_corners=False)
                    for fm in feature_maps_cam
                ]
                fused_feature_map = torch.sum(torch.stack(feature_map_upsampled), dim=0)
            features = F.grid_sample(fused_feature_map, points_2d_cam)
            output.append(features)
        output = torch.cat(output, dim=3).permute(0, 2, 3, 1)
        return output


def project_points(key_points, metas):
    image_wh = metas['image_wh']
    cam_intrinsic = metas['intrinsics']
    cam_distcoeffs = metas['distorted']
    cam_types = metas['camera_type']
    rotation = metas['rotation']
    translation = metas['translation']
    points_2d = torch.matmul(
        rotation[:, :, None, None], key_points[:, None, ..., None]
    ).squeeze(-1)
    points_2d += translation[:, :, None, None]
    depth_valid = points_2d[..., 2:3] > 0
    with torch.no_grad():
        points_2d = points_add_distortion(points_2d, cam_intrinsic, cam_distcoeffs, cam_types)
    points_2d = points_2d / image_wh[:, :, None, None]  # [2, 6, 200, 20, 2])  [2, 6, 2])
    points_2d = torch.where(depth_valid, points_2d, points_2d.new_tensor(-1))
    return points_2d


def points_add_distortion(key_points, cam_intrinsic, cam_distcoeffs, camera_types):
    bs, cam_num, num_anchor, num_pts, point_dim = key_points.shape
    points_2d_list = []
    for i in range(cam_num):
        pts = key_points[:, i, ...].reshape(bs, num_anchor * num_pts, point_dim)
        intrinsic = cam_intrinsic[:, i, ...].flatten(0, 1)[..., :3, :3]
        distcoeffs = cam_distcoeffs[:, i, ...].flatten(0, 1)
        if camera_types[i] == "pinhole":
            pts_2d = distort_points_pinhole(pts, intrinsic, distcoeffs)
        elif camera_types[i] == "fisheye":
            pts_2d = distort_points_fisheye(pts, intrinsic, distcoeffs)
        points_2d_list.append(pts_2d.reshape(bs, num_anchor, num_pts, 2))
    points_2d = torch.stack(points_2d_list, dim=1)
    return points_2d
