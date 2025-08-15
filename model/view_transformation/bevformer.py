import math
import torch
from torch import nn
import numpy as np
from pytorch_lightning.utilities import rank_zero_info
from model.base_module import BaseModule
from model.builder import VIEWTRANSFORMATION
from model.view_transformation.cosformer import CosformerAttention
from util.transformer_util import _get_clones
from util.transformer_util import _get_activation_fn
from util.projection_util import project_bev_to_image
from util.version_util import get_np_int
from horizon_plugin_pytorch.quantization import QuantStub
from torch.quantization import DeQuantStub
from horizon_plugin_pytorch.fx.jit_scheme import Tracer
from horizon_plugin_pytorch.nn import MultiScaleDeformableAttention as MSDeformAttn
from model.msda.base_msda import HorizonMultiScaleDeformableAttention as HorizonMSDeformAttn


@VIEWTRANSFORMATION.register()
class BevFormer(BaseModule):
    def __init__(self, config):
        super().__init__()

        self.global_config = config['Global']
        view_transformation_config = config['ViewTransformation']
        quant_input = view_transformation_config.get("quant_input", False)
        dequant_output = view_transformation_config.get("dequant_output", False)
        self.d_model = view_transformation_config['hidden_dim']
        nhead = view_transformation_config['nhead']
        num_decoder_layers = view_transformation_config['num_decoder_layers']
        dim_feedforward = view_transformation_config['dim_feedforward']
        dropout = view_transformation_config['dropout']
        activation = "relu"
        dec_n_points = view_transformation_config['dec_n_points']

        self.camera_names = self.global_config['input_size'].keys()
        self.num_cameras = len(self.camera_names)
        self.num_feats = len(view_transformation_config['fpn_level'])

        z_range = view_transformation_config['z_range']
        grid_conf = self.global_config['grid_conf']
        self.grid_range = [grid_conf['xbound'][1], grid_conf['xbound'][0],
                           grid_conf['ybound'][1], grid_conf['ybound'][0],
                           z_range[1], z_range[0]]

        self.grid_resolution = view_transformation_config['grid_resolution']
        self.grid_align_num = view_transformation_config['grid_align_num']
        default_feats_size = [[240, 96], [240, 135], [120, 80], [120, 80], [120, 80], [120, 80], [120, 80],
                              [240, 96], [240, 135], [120, 80], [120, 80], [120, 80], [120, 80], [120, 80],
                              [240, 96], [240, 135], [120, 80], [120, 80], [120, 80], [120, 80], [120, 80],
                              [240, 96], [240, 135], [120, 80], [120, 80], [120, 80], [120, 80], [120, 80]]
        self.feats_size = view_transformation_config.get('feats_size', default_feats_size)
        self.grid = self.generate_grid()
        self.bev_x, self.bev_y, self.bev_z = self.grid.shape[:3]
        self.num_queries = self.bev_x * self.bev_y
        self.ref_points_cache = dict()
        self.valid_ref_points_cache = dict()
        self.stage = self.global_config['stage']
        self.dequant = DeQuantStub() if dequant_output else None
        self.quant = QuantStub() if quant_input else None
        # init input projection layer
        input_proj_dict = {}
        for cam_idx in range(self.num_cameras):
            input_proj_dict[str(cam_idx)] = nn.Sequential(
                nn.Conv2d(self.d_model, self.d_model, kernel_size=1),
                # nn.GroupNorm(32, self.d_model) # QAT plugin is not supported
                nn.BatchNorm2d(self.d_model)
            )
        self.input_proj = nn.ModuleDict(input_proj_dict)

        # init deformable transformer
        decoder_layer = DeformableTransformerLayer(feats_size=self.feats_size,
                                                   d_model=self.d_model,
                                                   d_ffn=dim_feedforward,
                                                   dropout=dropout,
                                                   activation=activation,
                                                   n_levels=self.num_cameras * self.num_feats * self.bev_z,
                                                   n_heads=nhead,
                                                   n_points=dec_n_points,
                                                   stage=self.stage,
                                                   grid_align_num=self.grid_align_num,
                                                   num_views=self.num_cameras * self.num_feats)
        self.transformer = DeformableTransformer(decoder_layer, num_decoder_layers)

        # init embeddings
        self.query_embed = nn.Embedding(self.num_queries, self.d_model * 2)
        self.level_embeds = nn.Parameter(torch.Tensor(self.num_feats, self.d_model))
        self.cams_embeds = nn.Parameter(torch.Tensor(self.num_cameras, self.d_model))
        # set QuantStub
        for i in range(self.num_feats):
            self.add_module(f"level_embeds_quant{i}", QuantStub())
        for i in range(self.num_cameras):
            self.add_module(f"cams_embeds_quant{i}", QuantStub())
        self.query_embeds_quant = QuantStub()
        self.ref_point_quant = QuantStub(scale=1 / 32768)

        # init weight
        self.init_weights()

    def generate_grid(self):
        grid_shape = [np.round((s - e) / r).astype(get_np_int()) for s, e, r in
                      zip(self.grid_range[::2], self.grid_range[1::2], self.grid_resolution)]
        x = np.linspace(self.grid_range[0] - self.grid_resolution[0] / 2,
                        self.grid_range[1] + self.grid_resolution[0] / 2, grid_shape[0])
        y = np.linspace(self.grid_range[2] - self.grid_resolution[1] / 2,
                        self.grid_range[3] + self.grid_resolution[1] / 2, grid_shape[1])
        z = np.linspace(self.grid_range[4] - self.grid_resolution[2] / 2,
                        self.grid_range[5] + self.grid_resolution[2] / 2, grid_shape[2])
        grid_y, grid_x = np.meshgrid(y, x)
        grid = []
        for h in z:
            grid_z = np.ones_like(grid_x) * h
            grid_2d = np.stack((grid_x, grid_y, grid_z), axis=2)
            grid.append(grid_2d)
        grid = np.array(grid)
        grid = grid.transpose(1, 2, 0, 3)
        scalar_grid = np.expand_dims(np.ones_like(grid[..., 0]), 3)
        return np.concatenate((grid, scalar_grid), axis=3)

    def init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.transformer.modules():
            if isinstance(m, HorizonMSDeformAttn):
                m.init_weights()
                rank_zero_info(
                    f'Initialized by '
                    f'user-defined `init_weights`'
                    f' in {self.__class__.__name__} {m.__class__.__name__} ')

            if isinstance(m, MSDeformAttn):
                m._reset_parameters()

        nn.init.normal_(self.level_embeds)
        nn.init.normal_(self.cams_embeds)

    def process_input(self, feats):
        cams_embeds_all = []
        for cam_idx in range(self.num_cameras):
            cams_embed = getattr(self, f"cams_embeds_quant{cam_idx}")(
                self.cams_embeds[cam_idx][None, :, None, None])
            cams_embeds_all.append(cams_embed)

        level_embeds_all = []
        for feat_idx in range(self.num_feats):
            level_embed = self.level_embeds[feat_idx][None, :, None, None]
            level_embed = getattr(self, f"level_embeds_quant{feat_idx}")(level_embed)
            level_embeds_all.append(level_embed)

        src_flatten = []
        spatial_shapes = []
        for feat_idx in range(self.num_feats):
            cur_fpn_lvl_feat = feats[feat_idx]
            with Tracer.dynamic_block(self, "bevformer_process_input"):
                for cam_idx in range(self.num_cameras):
                    src = cur_fpn_lvl_feat[cam_idx]  # [B, C, H, W]
                    src = self.input_proj[str(cam_idx)](src)
                    cams_embed = cams_embeds_all[cam_idx]  # [1, C, 1, 1]
                    src = src + cams_embed
                    level_embed = level_embeds_all[feat_idx]  # [1, C, 1, 1]
                    src = src + level_embed
                    _, _, h, w = src.shape
                    spatial_shape = (h, w)
                    spatial_shapes.append(spatial_shape)
                    src = src.flatten(2).transpose(1, 2)  # [B, C, H*W] -> [B, H*W, C]
                    src_flatten.append(src)

        src_flatten = torch.cat(src_flatten, dim=1)  # B, N*H*W, C
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=src_flatten.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        return src_flatten, spatial_shapes, level_start_index

    def gen_ref_points(self, calib):
        ref_points = []
        valid_ref_points = []
        for h in range(self.bev_z):
            fpn_lvl_points = []
            valid_fpn_lvl_points = []
            for feat_lvl in range(self.num_feats):
                cam_points = []
                valid_cam_points = []
                for camera_name in self.camera_names:
                    if camera_name == 'ego_id':
                        continue
                    intrinsic = calib[camera_name]['intrinsic'].detach().cpu().numpy()
                    extrinsic = calib[camera_name]['extrinsic'].detach().cpu().numpy()
                    dist_coeffs = calib[camera_name]['distCoeffs'].detach().cpu().numpy()

                    img_h, img_w = self.global_config['input_size'][camera_name]
                    is_fisheye = 'fisheye' in camera_name
                    dist_cam_pts, valid = project_bev_to_image(self.grid, intrinsic, extrinsic,
                                                               dist_coeffs, img_h, img_w,
                                                               is_fisheye)

                    dist_cam_pts[..., 0] = dist_cam_pts[..., 0] / img_w
                    dist_cam_pts[..., 1] = dist_cam_pts[..., 1] / img_h
                    dist_cam_pts_h = dist_cam_pts[:, :, h, :]
                    valid = valid[:, :, :, None]
                    valid_h = valid[:, :, h, :]

                    cam_points.append(dist_cam_pts_h[:, :, None])
                    valid_cam_points.append(valid_h[:, :, None])

                cam_points = np.concatenate(cam_points, axis=2)
                valid_cam_points = np.concatenate(valid_cam_points, axis=2)
                valid_cam_points = valid_cam_points.repeat(2, axis=3)

                fpn_lvl_points.append(cam_points)
                valid_fpn_lvl_points.append(valid_cam_points)

            fpn_lvl_points = np.concatenate(fpn_lvl_points, axis=2)  # x, y, num_cam*z, uv
            valid_fpn_lvl_points = np.concatenate(valid_fpn_lvl_points, axis=2)  # x, y, num_cam*z, uv
            ref_points.append(fpn_lvl_points)
            valid_ref_points.append(valid_fpn_lvl_points)

        ref_points = np.concatenate(ref_points, axis=2)
        ref_points = ref_points.transpose((2, 3, 0, 1)).reshape(
            (self.num_cameras * self.num_feats * self.bev_z, 2, self.num_queries)).transpose((2, 0, 1))
        valid_ref_points = np.concatenate(valid_ref_points, axis=2)
        valid_ref_points = valid_ref_points.transpose((2, 3, 0, 1)).reshape(
            (self.num_cameras * self.num_feats * self.bev_z, 2, self.num_queries)).transpose((2, 0, 1))

        ref_points = torch.from_numpy(ref_points).float()
        valid_ref_points = torch.from_numpy(valid_ref_points).bool()

        return ref_points, valid_ref_points

    def forward(self, x, calibration):
        feats = []
        all_feat_size = 0
        for feat_idx in range(self.num_feats):
            cur_fpn_lvl_feats = []
            for cam_id in x:
                cur_fpn_lvl_feats.append(x[cam_id][feat_idx])
            feats.append(cur_fpn_lvl_feats)
            for feat_per_cam in cur_fpn_lvl_feats:
                bs, c, h, w = feat_per_cam.shape
                all_feat_size += h * w

        src_flatten, spatial_shapes, level_start_index = self.process_input(feats)
        query_embeds = self.query_embed.weight
        query_embeds = self.query_embeds_quant(query_embeds)
        query_embed, tgt = torch.split(query_embeds, self.d_model, dim=1)
        bs = src_flatten.shape[0]
        query_embed = query_embed.unsqueeze(0).expand(bs, -1, -1)
        tgt = tgt.unsqueeze(0).expand(bs, -1, -1)

        ref_points, valid_ref_points = [], []
        for calib in calibration:
            ego_id = calib['ego_id']
            if ego_id not in self.ref_points_cache:
                cur_ref_points, cur_valid_ref_points = self.gen_ref_points(calib)
                self.ref_points_cache[ego_id] = cur_ref_points
                self.valid_ref_points_cache[ego_id] = cur_valid_ref_points
            else:
                cur_ref_points = self.ref_points_cache[ego_id]
                cur_valid_ref_points = self.valid_ref_points_cache[ego_id]

            ref_points.append(cur_ref_points)
            valid_ref_points.append(cur_valid_ref_points)

        ref_points = torch.stack([i.to(src_flatten.device) for i in ref_points], dim=0)
        valid_ref_points = torch.stack([i.to(src_flatten.device) for i in valid_ref_points], dim=0)
        ref_points[~valid_ref_points] = -1

        spatial_shapes = spatial_shapes.repeat(self.bev_z, 1)
        if self.stage == 'float':
            src_flatten = src_flatten.repeat(1, self.bev_z, 1)
            z_start_index = []
            for i in range(self.bev_z):
                next_z_start_index = (level_start_index + i * all_feat_size).clone().detach()
                z_start_index.append(next_z_start_index)
            level_start_index = torch.cat(z_start_index)

        ref_points = self.ref_point_quant(ref_points)
        hs = self.transformer(tgt, ref_points, src_flatten, spatial_shapes, level_start_index, query_embed)
        bev_feat = hs.permute(0, 2, 1)  # b, c, hw
        bev_feat = bev_feat.reshape(bs, self.d_model, self.bev_x, self.bev_y)
        return bev_feat

    def onnx_export(self, x, ref_points):
        feats = []
        all_feat_size = 0
        for feat_idx in range(self.num_feats):
            cur_fpn_lvl_feats = []
            for cam_id in x:
                if self.quant is not None:
                    cur_fpn_lvl_feats.append(self.quant(x[cam_id][feat_idx]))
                else:
                    cur_fpn_lvl_feats.append(x[cam_id][feat_idx])
            feats.append(cur_fpn_lvl_feats)
            for feat_per_cam in cur_fpn_lvl_feats:
                bs, c, h, w = feat_per_cam.shape
                all_feat_size += h * w

        src_flatten, spatial_shapes, level_start_index = self.process_input(feats)

        query_embeds = self.query_embed.weight
        query_embeds = self.query_embeds_quant(query_embeds)
        query_embed, tgt = torch.split(query_embeds, self.d_model, dim=1)
        bs = src_flatten.shape[0]
        query_embed = query_embed.unsqueeze(0).expand(bs, -1, -1)
        tgt = tgt.unsqueeze(0).expand(bs, -1, -1)
        spatial_shapes = spatial_shapes.repeat(self.bev_z, 1)
        if self.stage == 'float':
            src_flatten = src_flatten.repeat(1, self.bev_z, 1)
            z_start_index = []
            for i in range(self.bev_z):
                next_z_start_index = (level_start_index + i * all_feat_size).clone().detach()
                z_start_index.append(next_z_start_index)
            level_start_index = torch.cat(z_start_index)
        ref_points = self.ref_point_quant(ref_points)
        hs = self.transformer(tgt, ref_points, src_flatten, spatial_shapes, level_start_index, query_embed)

        bev_feat = hs.permute(0, 2, 1)  # b, c, hw
        bev_feat = bev_feat.reshape(bs, self.d_model, self.bev_x, self.bev_y)
        if self.dequant is not None:
            return self.dequant(bev_feat)
        return bev_feat


class DeformableTransformerLayer(nn.Module):
    def __init__(self, feats_size, d_model=256, d_ffn=1024, dropout=0.1, activation="relu",
                 n_levels=4, n_heads=8, n_points=4, stage='float', grid_align_num=8, num_views=1):
        super().__init__()
        self.stage = stage
        # cross attention
        if self.stage == 'float':
            self.cross_attn = MSDeformAttn(
                d_model,
                num_heads=n_heads,
                num_levels=n_levels,
                num_points=n_points,
                batch_first=True
            )
        else:
            self.cross_attn = HorizonMSDeformAttn(
                d_model,
                num_levels=n_levels,
                num_heads=n_heads,
                num_points=n_points,
                batch_first=True,
                grid_align_num=grid_align_num,
                feats_size=feats_size,
                num_views=num_views,
            )
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # self attention
        # self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)  # MHA
        self.self_attn = CosformerAttention(d_model, n_heads, stage=self.stage, dropout_rate=dropout)  # cosformer
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # ffn
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def cross_attn_v2(self, tgt, value, reference_points, spatial_shapes, chunk_size=20):
        # MLP 上 batch size 最大为20
        # 如果大于20，分块计算
        batch_size, n, _ = value.shape
        if batch_size <= chunk_size:
            tgt2 = self.cross_attn(tgt, value=value, reference_points=reference_points,
                               spatial_shapes=spatial_shapes)
            return tgt2
        n = math.ceil(batch_size / chunk_size)
        outs = []
        for i in range(n):
            start = i * chunk_size
            end = min(batch_size, (i + 1) * chunk_size)
            tgt_i = tgt[start:end, ...]
            src_i = value[start:end, ...]
            reference_points_i = reference_points[start:end, ...]
            out_i = self.cross_attn(
                tgt_i,
                value=src_i,
                reference_points=reference_points_i,
                spatial_shapes=spatial_shapes,
            )
            outs.append(out_i)  # [B,H,N_q,C]
        tgt2 = torch.cat(outs, dim=0)
        return tgt2

    def forward(self, tgt, query_pos, reference_points, src, src_spatial_shapes, level_start_index):
        q = k = self.with_pos_embed(tgt, query_pos)
        # tgt2 = self.self_attn(q.transpose(0, 1), k.transpose(0, 1), tgt.transpose(0, 1))[0].transpose(0, 1)  # MHA
        tgt2 = self.self_attn(q.transpose(0, 1), k.transpose(0, 1), tgt.transpose(0, 1)).transpose(0, 1)  # cosformer
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        if self.stage != 'float':
            assert self.cross_attn.feats_size == [[y, x] for x, y in src_spatial_shapes.tolist()]
            tgt2 = self.cross_attn(self.with_pos_embed(tgt, query_pos), value=src, reference_points=reference_points,
                               spatial_shapes=src_spatial_shapes)
        else:
            tgt2 = self.cross_attn_v2(self.with_pos_embed(tgt, query_pos), value=src, reference_points=reference_points,
                               spatial_shapes=src_spatial_shapes)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt = self.forward_ffn(tgt)
        return tgt


class DeformableTransformer(nn.Module):
    def __init__(self, decoder_layer, num_layers):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers

    def forward(self, tgt, reference_points, src, src_spatial_shapes, src_level_start_index, query_pos=None):
        output = tgt

        for lid, layer in enumerate(self.layers):
            output = layer(output, query_pos, reference_points, src, src_spatial_shapes, src_level_start_index)

        return output
