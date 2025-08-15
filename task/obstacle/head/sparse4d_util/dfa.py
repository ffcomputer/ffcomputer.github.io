import torch
import torch.nn as nn
import torch.nn.functional as F
from task.obstacle.head.sparse4d_util.layers import linear_relu_ln
from util.transformer_util import xavier_init, constant_init
from util.projection_util import distort_points_fisheye, distort_points_pinhole


class DeformableFeatureAggregation(nn.Module):
    def __init__(self, embed_dims, num_groups, num_levels, num_cams,
                 use_camera_embed, kps_generator, neck_out_channel=None,
                 proj_drop_ratio=0.15, attn_drop_ratio=0.0, residual_mode='add'):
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

        if self.use_camera_embed:
            # 12:  3x3 rot matrix and 3x1 trans matrix
            self.camera_encoder = nn.Sequential(*linear_relu_ln(embed_dims, 1, 2, 12))
            self.weights_fc = nn.Linear(embed_dims, num_groups * num_levels * self.num_pts)
        else:
            self.camera_encoder = None
            self.weights_fc = nn.Linear(embed_dims, num_groups * num_cams * num_levels * self.num_pts)
        neck_out_channel = (
            embed_dims
            if neck_out_channel is None
            else neck_out_channel
        )
        self.output_proj = nn.Linear(neck_out_channel, embed_dims)
        self.init_weights()

    def init_weights(self):
        constant_init(self.weights_fc, val=0.0, bias=0.0)
        xavier_init(self.output_proj, distribution="uniform", bias=0.0)

    def forward(self, instance_feature, anchor, anchor_embed, feature_maps, metas):
        key_points = self.kps_generator(anchor)
        weights = self.get_weights(instance_feature, anchor_embed, metas)
        features = feature_sampling(feature_maps, key_points, metas)
        features = self.multi_view_level_fusion(features, weights)
        features = features.sum(dim=2)  # fuse multi-point features
        output = self.proj_drop(self.output_proj(features))
        if self.residual_mode == 'add':
            output = output + instance_feature
        elif self.residual_mode == 'cat':
            output = torch.cat([output, instance_feature], dim=-1)
        return output

    def get_weights(self, instance_feature, anchor_embed, metas):
        bs, num_anchor = instance_feature.shape[:2]
        feature = instance_feature + anchor_embed
        if self.use_camera_embed is not None:
            projection_mat = metas["projection_mat"][:, :, :3, :].flatten(2, 3).to(feature.device)
            camera_embed = self.camera_encoder(projection_mat)  # bs, num_cams, embed_dims
            # bs,num_anchors,1,embed_dims + bs,1,num_cams,embed_dims -> bs,num_anchors,num_cams,embed_dims
            feature = feature[:, :, None, :] + camera_embed[:, None, :, :]

        weights = (
            self.weights_fc(feature)
            .reshape(bs, num_anchor, -1, self.num_groups)
            .softmax(dim=-2)
            .reshape(bs, num_anchor, self.num_cams, self.num_levels, self.num_pts, self.num_groups)
        )
        if self.training and self.attn_drop_ratio > 0:
            mask = torch.rand_like(weights)
            mask = mask.to(device=weights.device, dtype=weights.dtype)
            weights = ((mask > self.attn_drop_ratio) * weights) / (1 - self.attn_drop_ratio)
        return weights

    def multi_view_level_fusion(self, features, weights):
        bs, num_anchor = weights.shape[:2]
        features = weights[..., None] * features.reshape(
            features.shape[:-1] + (self.num_groups, -1)
        )
        features = features.sum(dim=2).sum(dim=2)
        features = features.reshape(bs, num_anchor, self.num_pts, -1)
        return features


def feature_sampling(feature_maps, key_points, metas):
    num_cams = len(feature_maps)
    bs, num_anchor, num_pts = key_points.shape[:3]
    points_2d = project_points(key_points, metas)
    points_2d = points_2d * 2 - 1

    output = []
    for cam_idx in range(num_cams):
        feature_maps_cam = feature_maps[cam_idx]
        num_levels = len(feature_maps_cam)
        points_2d_cam = points_2d[:, cam_idx]

        features = []
        for fm in feature_maps_cam:
            features.append(F.grid_sample(fm, points_2d_cam))
        features = torch.stack(features, dim=1)
        features = features.reshape(
            bs, 1, num_levels, -1, num_anchor, num_pts
        ).permute(0, 4, 1, 2, 5, 3)  # bs, num_anchor, num_cams, num_levels, num_pts, embed_dims
        output.append(features)
    output = torch.cat(output, dim=2)
    return output


def project_points(key_points, metas):
    pts_extend = torch.cat(
        [key_points, torch.ones_like(key_points[..., :1])], dim=-1
    )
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

    with torch.no_grad():
        points_2d = points_add_distortion(points_2d, cam_intrinsic, cam_distcoeffs, cam_types)
    points_2d = points_2d / image_wh[:, :, None, None]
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
