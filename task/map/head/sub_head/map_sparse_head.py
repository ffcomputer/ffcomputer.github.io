import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from task.base.base_head import BaseHead
from task.map.head.sub_head.sparse_map_util.dfa import DeformableFeatureAggregation
from task.map.head.sub_head.sparse_map_util.sparse_point_encoder import SparsePoint3DEncoder
from task.map.head.sub_head.sparse_map_util.sparse_point_refine_module import SparsePoint3DRefinementModule
from task.map.head.sub_head.sparse_map_util.sparse_point_kp_generator import SparsePoint3DKeyPointsGenerator
from task.obstacle.head.sparse4d_util.bbox3d import LastFrameInfo
from task.map.head.builder import MAPHEAD
from task.base.util.head_util import vcs_to_img
from horizon_plugin_pytorch.quantization import QuantStub
from torch.quantization import DeQuantStub
from horizon_plugin_pytorch.fx.jit_scheme import Tracer


@MAPHEAD.register()
class MapSparse4DHead(BaseHead):
    def __init__(self, vcs_range, attributes, config):
        super().__init__(vcs_range, attributes, config)

        head_config = config['Task']['map']['head']
        self.vcs_range = vcs_range
        self.is_temporal = config['Global']['temporal_len'] > 1
        self.embed_dims = head_config['embed_dims']
        self.num_decoder_layers = head_config['num_decoder_layers']
        self.confidence_decay = head_config.get('confidence_decay', 0.6)
        self.out_c = head_config['out_c']
        self.num_polyline = head_config['num_polyline']
        self.attri_num = sum(self.out_c[2:])
        self.analysis_calib = False
        self.attributes = list(attributes.keys())
        num_pts_per_polyline = head_config['num_pts_per_polyline']
        self.softmax = nn.Softmax(dim=-1)
        if isinstance(num_pts_per_polyline, list):
            assert len(num_pts_per_polyline) == self.num_decoder_layers
            self.num_pts_per_polyline = num_pts_per_polyline
        else:
            self.num_pts_per_polyline = [num_pts_per_polyline] * self.num_decoder_layers
        self.pts_dim = self.num_pts_per_polyline[-1] * 2
        if self.is_temporal:
            self.num_history_queries = int(self.num_polyline / 3)  # hardcode 1/3
            self.use_topk_for_single = head_config.get('use_topk_for_single', True)

        decoder_layers = []
        num_cams = len(config['Global']['input_size'])
        for i in range(self.num_decoder_layers):
            decoder_layers.append(SparsePoint3DDecoderLayer(head_config, num_cams))
        self.decoder_layers = nn.Sequential(*decoder_layers)
        self.anchor_encoder = SparsePoint3DEncoder(embed_dims=self.embed_dims, num_sample=self.num_pts_per_polyline[-1],
                                                   attri_dim=sum(self.out_c[2:]), coords_dim=2)

        # for QAT
        self.quant_anchor = QuantStub()
        self.quant_history_anchor = QuantStub()
        self.quant_T_src2dst = QuantStub()
        self.quant_inst_feature = QuantStub()
        self.quant_history_inst_feature = QuantStub()
        self.quant_projection_mat = QuantStub()

        self.quant_intrinsics = QuantStub()
        self.quant_rotation = QuantStub()
        self.quant_translation = QuantStub()
        self.quant_distorted = QuantStub()
        self.quant_image_wh = QuantStub()

        self.dequant_history_anchor = DeQuantStub()
        self.dequant_history_feature = DeQuantStub()
        self.dequant_cls_out = DeQuantStub()
        self.reset_bank = True

        self.dequant_cls = nn.Sequential(*[DeQuantStub() for _ in range(self.num_decoder_layers)])
        self.dequant_anchor = nn.Sequential(*[DeQuantStub() for _ in range(self.num_decoder_layers)])
        self.dequant_attr = nn.Sequential(*[DeQuantStub() for _ in range(self.num_decoder_layers)])

        self._init_anchor(head_config)
        self._reset_bank()

    def _reset_bank(self):
        self.last_frame_info = None
        self.instance_id = None
        self.prev_id = 0

    def _init_anchor(self, head_config):
        npy_anchor = np.load(head_config['anchor_file_path'])  # 900, 6(3pos+3dim)
        npy_anchor = npy_anchor[:self.num_polyline]
        anchor_dim = self.pts_dim
        if len(npy_anchor.shape) == 3:  # for map
            npy_anchor = npy_anchor.reshape(npy_anchor.shape[0], -1)
        assert len(npy_anchor) == self.num_polyline
        anchor = np.zeros((self.num_polyline, anchor_dim))
        anchor[..., :npy_anchor.shape[-1]] = npy_anchor
        self.anchor = nn.Parameter(
            torch.tensor(anchor, dtype=torch.float32),
            requires_grad=True
        )
        self.instance_feature = nn.Parameter(
            torch.zeros([anchor.shape[0], self.embed_dims]),
            requires_grad=False
        )
        self.instance_id = None
        self.prev_id = 0

    def anchor_projection(self, anchor, T_src2dst):
        # todo layer norm
        T_src2dst = self.quant_T_src2dst(T_src2dst)
        T_src2dst = T_src2dst.unsqueeze(dim=1).unsqueeze(dim=2)
        pts = anchor[..., :self.pts_dim]
        # attr = anchor[..., self.pts_dim:]
        bs, num_anchor, _ = pts.shape
        pts = pts.reshape(bs, num_anchor, self.num_pts_per_polyline[-1], 2)
        pts = F.pad(pts, (0, 1), "constant", 0)
        pts = torch.matmul(T_src2dst[..., :3, :3], pts[..., None]).squeeze(dim=-1) + T_src2dst[..., :3, 3]
        pts = pts[..., :2].reshape(bs, num_anchor, self.pts_dim)
        # dst_anchor = torch.cat([pts, attr], dim=-1)
        return pts

    def topk(self, confidence, k, *inputs):
        bs, N = confidence.shape[:2]
        confidence, indices = torch.topk(confidence, k, dim=1)
        indices = (indices + torch.arange(bs, device=indices.device)[:, None] * N).reshape(-1)
        # anchor = anchor.flatten(end_dim=1)[indices].reshape(bs, k, -1)
        outputs = []
        for input in inputs:
            outputs.append(input.flatten(end_dim=1)[indices].reshape(bs, k, -1))
        return outputs, confidence

    def get_instance_id(self, confidence, threshold=None):
        confidence = confidence.max(dim=-1)[0].sigmoid()
        instance_id = confidence.new_full(confidence.shape, -1).long()

        if (
                self.instance_id is not None
                and self.instance_id.shape[0] == instance_id.shape[0]
        ):
            instance_id[:, : self.instance_id.shape[1]] = self.instance_id

        mask = instance_id < 0
        if threshold is not None:
            mask = mask & (confidence >= threshold)
        num_new_instance = mask.sum()
        new_ids = torch.arange(num_new_instance).to(instance_id) + self.prev_id
        instance_id[torch.where(mask)] = new_ids
        self.prev_id += num_new_instance
        self.update_instance_id(instance_id, confidence)
        return instance_id

    def update_instance_id(self, instance_id=None, confidence=None):
        if self.last_frame_info.confidence is None:
            if confidence.dim() == 3:  # bs, num_anchor, num_cls
                temp_conf = confidence.max(dim=-1).values
            else:  # bs, num_anchor
                temp_conf = confidence
        else:
            temp_conf = self.last_frame_info.confidence
        outputs, confidence = self.topk(temp_conf, self.num_history_queries, instance_id)
        instance_id = outputs[0].squeeze(dim=-1)
        self.instance_id = F.pad(
            instance_id,
            (0, self.num_polyline - self.num_history_queries),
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
        attri_outputs = []
        last_instance_feature = None

        for layer_idx in range(self.num_decoder_layers):
            anchor_embed = self.anchor_encoder(anchor)
            instance_feature, anchor, cls_output, attri_output, _ = self.decoder_layers[layer_idx](
                flatten_pv_features,
                instance_feature,
                anchor,
                anchor_embed,
                calibration_dict
            )
            anchor_outputs.append(self.dequant_anchor[layer_idx](anchor))
            cls_outputs.append(self.dequant_cls[layer_idx](cls_output))
            attri_outputs.append(self.dequant_attr(attri_output))

            if layer_idx == 0 and self.is_temporal and self.last_frame_info is not None:
                if not compile_model:
                    T_src2dst = torch.inverse(data_dict['ego_pose']) @ self.last_frame_info.ego_pose
                    history_anchor = self.anchor_projection(self.quant_history_anchor(self.last_frame_info.anchor),
                                                            T_src2dst)
                    history_instance_feature = self.last_frame_info.instance_feature
                else:
                    T_src2dst = data_dict['ego_pose']
                    history_anchor = self.anchor_projection(self.quant_history_anchor(data_dict['history_anchor']),
                                                            T_src2dst)
                    history_instance_feature = data_dict['history_instance_feature']
                num_keep = self.num_polyline - self.num_history_queries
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
            if self.last_frame_info is None:  # todo ego_pose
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
                    history_confidence.to(confidence.device) * self.confidence_decay,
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

        if not self.training and self.is_temporal and not compile_model:
            instance_id = self.get_instance_id(cls_outputs[-1].detach(), 0.1)
        else:
            instance_id = cls_outputs[-1].new_tensor([-1])
        if compile_model:
            output = dict(
                cls=cls_outputs[-1],
                anchor=anchor_outputs[-1],
                attr=attri_outputs[-1]
            )
            return [output, ], None
        elif self.analysis_calib:
            ananlysic_result = []
            for cls_output, anchor_output, attr in zip(cls_outputs, anchor_outputs, attri_outputs):
                bs, num_line, _ = cls_output.shape
                anchor_points = anchor_output.reshape(bs, num_line, self.num_pts_per_polyline[-1], 2)
                normalized_target_polyline = vcs_to_img(anchor_points, self.vcs_range)
                attr = attr.reshape(bs, num_line, self.num_pts_per_polyline[-1], self.attri_num)
                attr_out_list = []
                out_cs = np.insert(np.cumsum(self.out_c[2:]), 0, 0)
                for i, (attr_name, out_c) in enumerate(zip(self.attributes[2:], out_cs)):
                    cur_attr_out = attr[..., out_c:out_cs[i + 1]]
                    if attr_name in ['MapExtraArrowYaw', 'MapExtraSlotYaw']:
                        attr_out_list.append(torch.arctan2(cur_attr_out[..., 0], cur_attr_out[..., 1])[..., None])
                    elif attr_name == 'MapExtraVisibility':
                        attr_out_list.append(cur_attr_out.sigmoid())
                    else:
                        attr_out_list.append(self.softmax(cur_attr_out))
                attr_out = torch.concatenate(attr_out_list, dim=-1)
                cls_output = cls_output[..., :self.out_c[0]].unsqueeze(
                    2)  # Adds an extra dimension of size 1: shape becomes [2, 80, 1, 34]
                cls_output = torch.tile(cls_output, (1, self.num_pts_per_polyline[-1], 1))
                cls_output = cls_output.reshape(bs, num_line, self.num_pts_per_polyline[-1], -1)
                res = torch.concatenate([cls_output, normalized_target_polyline, attr_out], dim=-1)
                # ananlysic_result.append([cls_output, normalized_target_polyline, attr_out_list])
                ananlysic_result.append(res)
            return ananlysic_result, None

        # =================== prepare for output ====================
        result = []
        for cls_output, anchor_output, attri_output in zip(cls_outputs, anchor_outputs, attri_outputs):
            bs, num_line, _ = cls_output.shape
            anchor_points = anchor_output.reshape(bs, num_line, self.num_pts_per_polyline[-1], 2)

            normalized_target_polyline = vcs_to_img(anchor_points, self.vcs_range)
            attr = attri_output.reshape(bs, num_line, self.num_pts_per_polyline[-1], self.attri_num)

            cls_output = cls_output[..., :self.out_c[0]].unsqueeze(
                2)  # Adds an extra dimension of size 1: shape becomes [2, 80, 1, 34]
            cls_output = torch.tile(cls_output, (1, self.num_pts_per_polyline[-1], 1))
            cls_output = cls_output.reshape(bs, num_line, self.num_pts_per_polyline[-1], -1)
            res = torch.concatenate([cls_output, normalized_target_polyline, attr], dim=-1)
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
        extra_dict = {}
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

        if self.training or self.analysis_calib:
            new_order = generate_new_order(data_dict_len, data_dict['batch_size'])
            for t_idx in range(temporal_len):
                if t_idx == 0 and self.reset_bank:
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


class SparsePoint3DDecoderLayer(nn.Module):
    def __init__(self, head_config, num_cams):
        super().__init__()

        self.embed_dims = head_config['embed_dims']
        self.out_c = head_config['out_c']
        self.num_cams = num_cams
        decoder_layer_config = head_config['decoder_layer']
        self.num_pts_per_polyline = head_config['num_pts_per_polyline']
        self.num_polyline = head_config['num_polyline']
        self.image_offset_num = head_config['decoder_layer'].get('image_offset_num', 0)
        self.self_attn = nn.MultiheadAttention(self.embed_dims, decoder_layer_config['num_multi_head'])
        self.self_attn_dropout = nn.Dropout(decoder_layer_config['dropout'])
        self.norm1 = nn.LayerNorm(self.embed_dims)
        self.dfa = DeformableFeatureAggregation(
            embed_dims=self.embed_dims,
            num_groups=decoder_layer_config['num_multi_head'],
            num_levels=decoder_layer_config['num_fpn_level'],
            num_cams=self.num_cams,
            use_camera_embed=decoder_layer_config['use_camera_embed'],
            kps_generator=SparsePoint3DKeyPointsGenerator(
                embed_dims=self.embed_dims, num_polyline=self.num_polyline,
                num_pts_per_polyline=self.num_pts_per_polyline[-1],
                fix_scale=decoder_layer_config['fix_scale']
            ),
            num_image_kpt=self.image_offset_num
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
        self.refine = SparsePoint3DRefinementModule(
            embed_dims=self.embed_dims,
            num_sample=self.num_pts_per_polyline[-1],
            coords_dim=2,
            attr_dim=sum(self.out_c[2:]),
            num_cls=self.out_c[0]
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
        reg_output, cls_output, attri_output, quality_output = self.refine(instance_feature, anchor, anchor_embed)
        return instance_feature, reg_output, cls_output, attri_output, quality_output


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


def generate_new_order(n, M):
    indices = list(range(n))
    new_order = []
    for i in range(M):
        new_order.extend(indices[i:n:M])
    return new_order
