import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment
from task.base.base_head import BaseHead
from util.misc import as_list
from util.transformer_util import constant_init
from task.obstacle.head.sparse4d_util.dfa import DeformableFeatureAggregation
from task.obstacle.head.sparse4d_util.bbox3d_encoder import SparseBox3DEncoder
from task.obstacle.head.sparse4d_util.bbox3d_refine import SparseBox3DRefinementModule
from task.obstacle.head.sparse4d_util.bbox3d_kp_generator import SparseBox3DKeyPointsGenerator
from task.obstacle.head.sparse4d_util.bbox3d import Bbox3D
from task.obstacle.head.sparse4d_util.bbox3d import LastFrameInfo
from task.base.builder import HEAD
from horizon_plugin_pytorch.quantization import QuantStub
from horizon_plugin_pytorch.fx.jit_scheme import Tracer
from torch.quantization import DeQuantStub


@HEAD.register()
class ObstacleSparse4DHead(BaseHead):
    def __init__(self, vcs_range, attributes, config):
        super().__init__(vcs_range, attributes, config)

        head_config = config['Task']['obstacle']['head']
        self.is_temporal = config['Global']['temporal_len'] > 1
        self.num_queries = head_config['num_queries']
        self.embed_dims = head_config['embed_dims']
        self.num_decoder_layers = head_config['num_decoder_layers']
        self.confidence_decay = head_config.get('confidence_decay', 0.6)
        radar_replace_idx = head_config.get("radar_replace_idx")
        self.radar_replace_idx = as_list(radar_replace_idx) if radar_replace_idx is not None else None

        if self.is_temporal:
            self.num_history_queries = int(self.num_queries / 3)  # hardcode 1/3
            self.use_topk_for_single = head_config.get('use_topk_for_single', True)

        decoder_layers = []
        num_cams = len(config['Global']['input_size'])
        for i in range(self.num_decoder_layers):
            decoder_layers.append(Sparse4DDecoderLayer(head_config, num_cams))
        self.decoder_layers = nn.Sequential(*decoder_layers)
        self.anchor_encoder = SparseBox3DEncoder(self.embed_dims, is_temporal=self.is_temporal)
        if self.is_temporal:
            self.center_offsets = nn.Sequential(
                *[nn.LayerNorm(1, eps=1.0) for _ in range((Bbox3D.VEL_END - Bbox3D.VEL_START))]
            )

        self._init_anchor(head_config)
        self._reset_bank()
        self.init_weights()

        # for QAT
        self.quant_anchor = QuantStub()
        self.quant_inst_feature = QuantStub(scale=1 / 128.0)
        self.quant_projection_mat = QuantStub()
        self.quant_rotation = QuantStub()
        self.quant_translation = QuantStub()

        self.quant_intrinsics = QuantStub()
        self.quant_distorted = QuantStub()
        self.quant_image_wh = QuantStub(scale=1.0)
        self.quant_T_src2dst = QuantStub()
        self.quant_history_anchor = QuantStub()
        self.quant_history_feature = QuantStub()
        self.dequant_history_anchor = DeQuantStub()
        self.dequant_history_feature = DeQuantStub()
        self.dequant_cls_out = DeQuantStub()

        self.dequant_cls = nn.Sequential(*[DeQuantStub() for _ in range(self.num_decoder_layers)])
        self.dequant_anchor = nn.Sequential(*[DeQuantStub() for _ in range(self.num_decoder_layers)])
        if head_config['decoder_layer']['with_quality_estimation']:
            self.dequant_quality = nn.Sequential(*[DeQuantStub() for _ in range(self.num_decoder_layers)])
        if self.radar_replace_idx is not None:
            self.dequant_radar_anchor = DeQuantStub()
            self.quant_radar_anchor = QuantStub()

    def init_weights(self):
        if self.is_temporal:
            for ln in self.center_offsets:
                constant_init(ln, val=0.1, bias=0.0)

    def _reset_bank(self):
        self.last_frame_info = None

    def _init_anchor(self, head_config):
        npy_anchor = np.load(head_config['anchor_file_path'])  # 900, 6(3pos+3dim)
        anchor_dim = Bbox3D.VEL_END if self.is_temporal else Bbox3D.YAW_END
        if not self.is_temporal or self.use_topk_for_single:
            assert len(npy_anchor) == self.num_queries
            anchor = np.zeros((self.num_queries, anchor_dim))
            instance_feature_shape = [self.num_queries, self.embed_dims]
        else:
            assert len(npy_anchor) == self.num_queries - self.num_history_queries
            anchor = np.zeros((self.num_queries - self.num_history_queries, anchor_dim))
            instance_feature_shape = [self.num_queries - self.num_history_queries, self.embed_dims]
        anchor[:, Bbox3D.LOC_START:Bbox3D.LOC_END] = npy_anchor[:, Bbox3D.LOC_START:Bbox3D.LOC_END]
        anchor[:, Bbox3D.SIZE_START:Bbox3D.SIZE_END] = np.exp(npy_anchor[:, Bbox3D.SIZE_START:Bbox3D.SIZE_END])
        anchor[:, Bbox3D.YAW_START + 1] = 1
        self.anchor = nn.Parameter(
            torch.tensor(anchor, dtype=torch.float32),
            requires_grad=True
        )
        self.instance_feature = nn.Parameter(
            torch.zeros(instance_feature_shape),
            requires_grad=False
        )

    def anchor_projection(self, anchor, T_src2dst):
        T_src2dst = self.quant_T_src2dst(T_src2dst)
        T_src2dst = T_src2dst.unsqueeze(dim=1)
        sin_yaw = anchor[..., Bbox3D.YAW_START].unsqueeze(-1)
        cos_yaw = anchor[..., Bbox3D.YAW_START + 1].unsqueeze(-1)
        new_cos_yaw = T_src2dst[..., 0, 0, None] * cos_yaw + T_src2dst[..., 0, 1, None] * sin_yaw
        new_sin_yaw = T_src2dst[..., 1, 0, None] * cos_yaw + T_src2dst[..., 1, 1, None] * sin_yaw
        yaw = torch.cat([new_sin_yaw, new_cos_yaw], dim=-1)

        vel_dim = Bbox3D.VEL_END - Bbox3D.VEL_START
        vel = anchor[..., Bbox3D.VEL_START:Bbox3D.VEL_END]
        center = anchor[..., Bbox3D.LOC_START:Bbox3D.LOC_END].clone()
        center_add_offset = []
        for i in range(Bbox3D.VEL_END - Bbox3D.VEL_START):
            center_add_offset.append(center[..., [i]] + self.center_offsets[i](vel[..., [i]]))
        center_add_offset.append(center[..., vel_dim:])
        center = torch.cat(center_add_offset, dim=-1)
        center = torch.matmul(T_src2dst[..., :3, :3], center[..., None]).squeeze(dim=-1) + T_src2dst[..., :3, 3]
        vel = torch.matmul(
            T_src2dst[..., :vel_dim, :vel_dim], vel[..., None]
        ).squeeze(-1)
        size = anchor[..., Bbox3D.SIZE_START:Bbox3D.SIZE_END]

        # view angle project
        sin_view_angle = anchor[..., Bbox3D.ViewAngle_START].unsqueeze(-1)
        cos_view_angle = anchor[..., Bbox3D.ViewAngle_START + 1].unsqueeze(-1)

        new_cos_view_angle = T_src2dst[..., 0, 0, None] * cos_view_angle + T_src2dst[..., 0, 1, None] * sin_view_angle
        new_sin_view_angle = T_src2dst[..., 1, 0, None] * cos_view_angle + T_src2dst[..., 1, 1, None] * sin_view_angle
        view_angle = torch.cat([new_sin_view_angle, new_cos_view_angle], dim=-1)
        occlusion = anchor[..., Bbox3D.Occlusion_START: Bbox3D.Occlusion_END]

        dst_anchor = torch.cat([center, size, yaw, occlusion, view_angle, vel], dim=-1)
        return dst_anchor

    def topk(self, confidence, k, *inputs):
        bs, N = confidence.shape[:2]
        confidence, indices = torch.topk(confidence, k, dim=1)
        indices = (indices + torch.arange(bs, device=indices.device)[:, None] * N).reshape(-1)
        outputs = []
        for input in inputs:
            outputs.append(input.flatten(end_dim=1)[indices].reshape(bs, k, -1))
        return outputs, confidence

    def get_instance_id(self, confidence, threshold=None):
        confidence = confidence.max(dim=-1).values.sigmoid()
        instance_id = confidence.new_full(confidence.shape, -1).long()

        if self.last_frame_info.instance_id is not None:
            instance_id[:, : self.last_frame_info.instance_id.shape[1]] = self.last_frame_info.instance_id

        mask = instance_id < 0
        if threshold is not None:
            mask = mask & (confidence >= threshold)
        num_new_instance = mask.sum()
        new_ids = torch.arange(num_new_instance).to(instance_id) + self.last_frame_info.prev_id
        instance_id[torch.where(mask)] = new_ids
        self.last_frame_info.prev_id += num_new_instance
        self.update_instance_id(instance_id, confidence)
        return instance_id

    def update_instance_id(self, instance_id=None, confidence=None):
        if self.last_frame_info.temp_confidence is None:
            temp_conf = confidence
        else:
            temp_conf = self.last_frame_info.temp_confidence
        outputs, _ = self.topk(temp_conf, self.num_history_queries, instance_id)
        instance_id = outputs[0].squeeze(dim=-1)
        self.last_frame_info.instance_id = F.pad(
            instance_id,
            (0, self.num_queries - self.num_history_queries),
            value=-1
        )

    def forward_layers(self, data_dict, compile_model=False):
        flatten_pv_features = list(data_dict['pv_feature'].values())
        batch_size = flatten_pv_features[0][0].shape[0]
        if not compile_model:
            calibration_dict = format_calib(
                data_dict['calibration'], data_dict['input_size']
            )
        else:
            calibration_dict = data_dict['calibration']
        # =================== forward the layers ====================
        anchor = torch.tile(self.quant_anchor(self.anchor)[None], (batch_size, 1, 1))
        instance_feature = torch.tile(self.quant_inst_feature(self.instance_feature)[None], (batch_size, 1, 1))

        calibration_dict['projection_mat'] = self.quant_projection_mat(
            calibration_dict['projection_mat'].to(anchor.device))

        rotation = self.quant_rotation(calibration_dict["rotation"].to(anchor.device))
        translation = self.quant_translation(calibration_dict["translation"].to(anchor.device))
        calibration_dict['rotation'] = rotation
        calibration_dict['translation'] = translation

        calibration_dict['intrinsics'] = self.quant_intrinsics(calibration_dict['intrinsics'].to(anchor.device))
        calibration_dict['distorted'] = self.quant_distorted(calibration_dict['distorted'].to(anchor.device))
        calibration_dict['image_wh'] = self.quant_image_wh(calibration_dict['image_wh'].to(anchor.device))

        anchor_outputs = []
        cls_outputs = []
        quality_outputs = []
        radar_anchor_outputs = []
        last_instance_feature = None
        for layer_idx in range(self.num_decoder_layers):
            if "radar" in data_dict:
                assert self.radar_replace_idx is not None
                if layer_idx in self.radar_replace_idx:
                    radar_anchor = self.dequant_radar_anchor(anchor)
                    radar_anchor_outputs.append(radar_anchor)
                    if not compile_model:
                        radar = data_dict["radar"]
                        bs = radar.shape[0]
                        for bs_i in range(bs):
                            r = radar[bs_i]
                            mask = r[:, 0] != -1
                            radar_objs = r[mask]
                            if radar_objs.shape[0] > 0:
                                radar_anchor[bs_i] = replace_anchor(radar_anchor[bs_i], radar_objs, self.is_temporal)
                        anchor = self.quant_radar_anchor(radar_anchor)
                    else:
                        anchor = self.quant_radar_anchor(data_dict['radar_anchor'])
            anchor_embed = self.anchor_encoder(anchor)
            instance_feature, anchor, cls_output, quality_output = self.decoder_layers[layer_idx](
                flatten_pv_features,
                instance_feature,
                anchor,
                anchor_embed,
                calibration_dict
            )
            anchor_outputs.append(self.dequant_anchor[layer_idx](anchor))
            cls_outputs.append(self.dequant_cls[layer_idx](cls_output))
            quality_outputs.append(
                self.dequant_quality[layer_idx](quality_output)
                if quality_output is not None else None
            )

            if layer_idx == 0 and self.is_temporal and self.last_frame_info is not None:
                if not compile_model:
                    T_src2dst = torch.inverse(data_dict['ego_pose']) @ self.last_frame_info.ego_pose
                    history_anchor = self.anchor_projection(self.quant_history_anchor(self.last_frame_info.anchor),
                                                            T_src2dst)
                    history_instance_feature = self.quant_history_feature(self.last_frame_info.instance_feature)
                else:
                    T_src2dst = data_dict['ego_pose']
                    history_anchor = self.anchor_projection(self.quant_history_anchor(data_dict['history_anchor']),
                                                            T_src2dst)
                    history_instance_feature = self.quant_history_feature(data_dict['history_instance_feature'])

                num_keep = self.num_queries - self.num_history_queries
                if self.use_topk_for_single:
                    conf = cls_output.max(dim=-1)[0]
                    (selected_feature, selected_anchor), _ = self.topk(
                        conf, num_keep, instance_feature, anchor
                    )
                else:
                    assert num_keep == anchor.shape[1] == instance_feature.shape[1]
                    selected_anchor = anchor
                    selected_feature = instance_feature
                anchor = torch.cat([history_anchor, selected_anchor], dim=1)
                instance_feature = torch.cat(
                    [history_instance_feature, selected_feature],
                    dim=1)
            if layer_idx == self.num_decoder_layers - 1:
                last_instance_feature = instance_feature

        # =================== cache for temporal model ====================
        if self.is_temporal:
            if self.last_frame_info is None:
                (topk_anchor, topk_instance_feature), topk_confidence = self.topk(
                    self.dequant_cls_out(cls_outputs[-1].detach()).max(dim=-1)[0].sigmoid(), self.num_history_queries,
                    self.dequant_history_anchor(anchor_outputs[-1].detach()),
                    self.dequant_history_feature(last_instance_feature.detach()))
                self.last_frame_info = LastFrameInfo(data_dict['ego_pose'], topk_anchor, topk_instance_feature,
                                                     topk_confidence)
            else:
                history_confidence = self.last_frame_info.confidence
                confidence = self.dequant_cls_out(cls_outputs[-1].detach()).max(dim=-1)[0].sigmoid()
                # update history anchor
                confidence[:, : self.num_history_queries] = torch.maximum(
                    history_confidence * self.confidence_decay,
                    confidence[:, : self.num_history_queries],
                )
                (topk_anchor, topk_instance_feature), topk_confidence = self.topk(confidence, self.num_history_queries,
                                                                                  self.dequant_history_anchor(
                                                                                      anchor_outputs[-1].detach()),
                                                                                  self.dequant_history_feature(
                                                                                      last_instance_feature.detach()))
                self.last_frame_info.ego_pose = data_dict['ego_pose']
                self.last_frame_info.anchor = topk_anchor
                self.last_frame_info.instance_feature = topk_instance_feature
                self.last_frame_info.confidence = topk_confidence
                self.last_frame_info.temp_confidence = confidence

        if not self.training and self.is_temporal and not compile_model:
            instance_id = self.get_instance_id(cls_outputs[-1].detach(), 0.1)
        else:
            instance_id = cls_outputs[-1].new_tensor([-1])
        if compile_model:
            output = dict(
                cls=cls_outputs[-1],
                anchor=anchor_outputs[-1],
                quality=quality_outputs[-1]
            )
            return output, None
        # =================== prepare for output ====================
        result = []
        for cls_output, anchor_output, quality_output in zip(cls_outputs, anchor_outputs, quality_outputs):
            res = torch.concatenate([cls_output, anchor_output, quality_output], dim=-1)
            result.append(res)
        return result, instance_id

    def forward(self, data_dict, compile_model=False):
        if self.is_temporal:
            multi_layer_preds, instance_id = self.temperal_forward(data_dict, compile_model)
            if compile_model:
                return multi_layer_preds
        else:
            multi_layer_preds, instance_id = self.forward_layers(data_dict, compile_model)
            if compile_model:
                return multi_layer_preds
            multi_layer_preds = self.multi_layer_list_to_dict(multi_layer_preds)
        extra_dict = {"instance_id": instance_id}
        return None, multi_layer_preds, extra_dict

    @staticmethod
    def select_temporal_data(data_dict, idx, times):
        tmp_data = {}
        for key, data in data_dict.items():
            if key == 'pv_feature':
                tmp_data[key] = {
                    k: [d[idx::times, ...] for d in v] for k, v in data.items()
                }
            elif key == 'ego_pose':
                bs, temp = data.shape[:2]
                tmp_data[key] = data.view(bs * temp, 4, 4)[idx::times, ...]
            elif isinstance(data, torch.Tensor):
                tmp_data[key] = data[idx::times, ...]
            elif isinstance(data, list):
                tmp_data[key] = data[idx::times]
            elif key in ['input_size', 'batch_size', 't_idx'] or data is None:
                tmp_data[key] = data
            else:
                raise TypeError(f"[select_temporal_data] Unsupported type {type(data)} for key '{key}'")
        return tmp_data

    def temperal_forward_per_step(self, data_dict, t_idx, temporal_len, return_data):
        temp_data = self.select_temporal_data(data_dict, t_idx, temporal_len)
        multi_layer_preds, instance_id = self.forward_layers(temp_data)
        batch_return_data = self.multi_layer_list_to_dict(multi_layer_preds)
        for key, item in batch_return_data.items():
            if key not in return_data:
                return_data[key] = [item]
            else:
                return_data[key].append(item)
        return instance_id

    def temperal_forward(self, data_dict, compile_model=False):
        if compile_model:
            assert self.last_frame_info is not None
            multi_layer_preds, instance_id = self.forward_layers(data_dict, compile_model)
            return multi_layer_preds, instance_id

        data_dict_len = len(data_dict['calibration'])
        temporal_len = data_dict_len // data_dict['batch_size']
        return_data = {}
        if self.training:
            new_order = generate_new_order(data_dict_len, data_dict['batch_size'])
            for t_idx in range(temporal_len):
                if t_idx == 0:
                    self._reset_bank()
                with Tracer.dynamic_block(self, "temporal_forward"):
                    self.temperal_forward_per_step(data_dict, t_idx, temporal_len, return_data)
            instance_id = -1
        else:
            t_idx = data_dict['t_idx']
            if t_idx == 0:
                self._reset_bank()
            with Tracer.dynamic_block(self, "temporal_forward"):
                instance_id = self.temperal_forward_per_step(data_dict, 0, temporal_len, return_data)

        for key, item in return_data.items():
            return_data[key] = torch.cat(item, dim=0)
            if self.training:
                return_data[key] = return_data[key][new_order]
        return return_data, instance_id


class Sparse4DDecoderLayer(nn.Module):
    def __init__(self, head_config, num_cams):
        super().__init__()

        self.embed_dims = head_config['embed_dims']
        self.out_c = head_config['out_c']
        self.num_cams = num_cams
        decoder_layer_config = head_config['decoder_layer']

        self.self_attn = nn.MultiheadAttention(self.embed_dims, decoder_layer_config['num_multi_head'])
        self.self_attn_dropout = nn.Dropout(decoder_layer_config['dropout'])
        self.norm1 = nn.LayerNorm(self.embed_dims)
        self.dfa = DeformableFeatureAggregation(
            embed_dims=self.embed_dims,
            num_groups=decoder_layer_config['num_multi_head'],
            num_levels=decoder_layer_config['num_fpn_level'],
            num_cams=self.num_cams,
            use_camera_embed=decoder_layer_config['use_camera_embed'],
            kps_generator=SparseBox3DKeyPointsGenerator(
                embed_dims=self.embed_dims,
                fix_scale=decoder_layer_config['fix_scale']
            ),
            neck_out_channel=decoder_layer_config.get("neck_out_channel")
        )
        self.ffn_pre_norm = nn.LayerNorm(self.embed_dims)
        self.ffn_layers = nn.Sequential(
            nn.Linear(self.embed_dims, decoder_layer_config['dim_feedforward']),
            nn.ReLU(inplace=True),
            nn.Dropout(decoder_layer_config['dropout']),
            nn.Linear(decoder_layer_config['dim_feedforward'], self.embed_dims),
            nn.Dropout(decoder_layer_config['dropout'])
        )
        self.norm2 = nn.LayerNorm(self.embed_dims)
        self.refine = SparseBox3DRefinementModule(
            embed_dims=self.embed_dims,
            output_dim=sum(self.out_c[1:]),
            num_cls=self.out_c[0],
            with_quality_estimation=decoder_layer_config['with_quality_estimation']
        )

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, x):
        x = self.ffn_pre_norm(x)
        out = self.ffn_layers(x)
        return x + out

    def forward(self, pv_feature, instance_feature, anchor, anchor_embed, calibration_dict):
        self_attn_q = self_attn_k = self.with_pos_embed(instance_feature, anchor_embed)
        self_attn_out = self.self_attn(self_attn_q.transpose(0, 1),
                                       self_attn_k.transpose(0, 1),
                                       instance_feature.transpose(0, 1))[0].transpose(0, 1)
        self_attn_out = instance_feature + self.self_attn_dropout(self_attn_out)
        instance_feature = self.norm1(self_attn_out)
        instance_feature = self.dfa(instance_feature, anchor, anchor_embed, pv_feature, calibration_dict)
        instance_feature = self.forward_ffn(instance_feature)
        instance_feature = self.norm2(instance_feature)
        reg_output, cls_output, quality_output = self.refine(instance_feature, anchor, anchor_embed)
        return instance_feature, reg_output, cls_output, quality_output


def format_calib(calibs, input_size_dict):
    bs = len(calibs)
    n_cams = len(input_size_dict)

    all_input_size = []
    all_intrinsics = []
    all_extrinsics = []
    all_dist_coeffs = []
    all_projections = []

    for calib in calibs:
        for camera_name, camera_calib in calib.items():
            if camera_name == 'ego_id':
                continue
            all_input_size.append(torch.tensor(input_size_dict[camera_name]))
            intrinsic_matrix = camera_calib['intrinsic'].detach().cpu()
            extrinsic = camera_calib['extrinsic'].detach().cpu()
            dist_coeffs = camera_calib['distCoeffs'].detach().cpu()

            padded_intrinsic_matrix = torch.eye(4, dtype=torch.float32)
            padded_intrinsic_matrix[:3, :3] = intrinsic_matrix
            projection = padded_intrinsic_matrix @ extrinsic

            all_intrinsics.append(padded_intrinsic_matrix)
            all_extrinsics.append(extrinsic)
            all_dist_coeffs.append(dist_coeffs)
            all_projections.append(projection)

    cam_type = ['fisheye' if 'fisheye' in cam_name else 'pinhole' for cam_name in input_size_dict]
    result = {
        'intrinsics': torch.stack(all_intrinsics, dim=0).view(bs, n_cams, 4, 4)[:, :, :3, :3],
        'distorted': torch.stack(all_dist_coeffs, dim=0).view(bs, n_cams, 8),
        'projection_mat': torch.stack(all_projections, dim=0).view(bs, n_cams, 4, 4),
        'image_wh': torch.stack(all_input_size, dim=0).view(bs, n_cams, 2).flip(dims=(-1,)).float(),
        'rotation': torch.stack(all_extrinsics, dim=0).view(bs, n_cams, 4, 4)[..., :3, :3],
        'translation': torch.stack(all_extrinsics, dim=0).view(bs, n_cams, 4, 4)[..., :3, 3],
        'camera_type': cam_type,
    }
    return result


def generate_new_order(n, m):
    indices = list(range(n))
    new_order = []
    for i in range(m):
        new_order.extend(indices[i:n:m])
    return new_order


def replace_anchor(anchor, radar_objs, velocity=False):
    anchor_xy_idx = [Bbox3D.LOC_START, Bbox3D.LOC_START + 1]
    anchor_xy = anchor[:, anchor_xy_idx]
    radar_xy = radar_objs[:, [2, 3]]
    diff = anchor_xy[:, None, :] - radar_xy[None, :, :]
    distances = torch.sqrt(torch.sum(diff ** 2, dim=2))
    match_result = linear_sum_assignment(distances.detach().cpu().numpy())
    index = [anchor_xy.new_tensor(x, dtype=torch.int64) for x in match_result]
    anchor_xy[index[0]] = radar_xy[index[1]]
    anchor[:, anchor_xy_idx] = anchor_xy
    if velocity:
        anchor_vel = anchor[:, [-2, -1]]
        radar_vel = radar_objs[:, [-2, -1]]
        anchor_vel[index[0]] = radar_vel[index[1]]
        anchor[:, [-2, -1]] = anchor_vel
    return anchor
