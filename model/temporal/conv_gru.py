import torch
from model.builder import TEMPORAL
from model.base_module import BaseModule
from model.temporal.conv_gru_cell import ConvGRUCell
from model.temporal.motion_alignment import MotionAlignment
from model.temporal.mln import MLN
from torch.quantization import DeQuantStub
from horizon_plugin_pytorch.quantization import QuantStub
import torch.nn as nn

@TEMPORAL.register()
class ConvGRU(BaseModule):
    def __init__(self, config):
        super().__init__()

        temporal_config = config['Temporal']
        quant_input = temporal_config.get('quant_input', False)
        dequant_output = temporal_config.get('dequant_output', False)
        global_config = config['Global']
        self.hidden_c = temporal_config['hidden_c']
        self.use_mln = temporal_config['use_mln']
        self.quant = QuantStub() if quant_input else None
        self.dequant = DeQuantStub() if dequant_output else None
        if self.use_mln:
            bev_size = global_config['bev_size']
            self.mln_layer = MLN(12, self.hidden_c, bev_size)
        else:
            self.motion_align = MotionAlignment(global_config['grid_conf'])

        self.cell = ConvGRUCell(in_c=temporal_config['in_c'],
                                hidden_c=temporal_config['hidden_c'],
                                kernel=temporal_config['kernel'],
                                stride=temporal_config['stride'])
        self.offset_head = nn.Sequential(
            nn.Conv2d(self.hidden_c, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 2, 1)  
        )
        self.init_offset_head()
        self.prev_hs_quant_1 = QuantStub()
        self.prev_hs_quant_2 = QuantStub()

    def init_offset_head(self):
        nn.init.zeros_(self.offset_head[-1].weight)
        nn.init.zeros_(self.offset_head[-1].bias)

    def forward_single_frame(self, feat, prev_hs, prev_cs, cur_ego_pose):
        bs, _, h, w = feat.shape
        if prev_hs is None:
            prev_hs = torch.zeros([bs, self.hidden_c, h, w]).to(feat.device)
            prev_hs = self.prev_hs_quant_1(prev_hs)
        else:
            prev_hs = self.prev_hs_quant_2(prev_hs)
        offset_out = self.offset_head(feat)
        if cur_ego_pose is not None and cur_ego_pose.size(1) >= 2:
            if self.use_mln:
                align_prev_hs = self.mln_layer(prev_hs, cur_ego_pose[:, 0, ...], cur_ego_pose[:, 1, ...])
            else:
                align_prev_hs = self.motion_align(prev_hs, cur_ego_pose[:, 0, ...], cur_ego_pose[:, 1, ...], offset=offset_out)
        else:
            align_prev_hs = prev_hs
        hs = self.cell(feat, align_prev_hs)
        hs = self.prev_hs_quant_2(hs)
        return hs, None

    def forward_all_frames(self, feats, prev_hs,  prev_cs, ego_pose):
        time = feats.shape[1]
        outputs = []
        for t in range(time):
            if t > 0 and ego_pose.size(1) > t:
                cur_ego_pose = ego_pose[:, t - 1:t + 1, ...]
            else:
                cur_ego_pose = None
            prev_hs, _ = self.forward_single_frame(feats[:, t, ...], prev_hs, prev_cs, cur_ego_pose)
            outputs.append(prev_hs)
        outputs = torch.stack(outputs, dim=1)
        return outputs

    def forward(self, feats, prev_hs, prev_cs, ego_pose):
        feats_dim = len(feats.size())
        if feats_dim == 4:  # bs, c, h, w
            return self.forward_single_frame(feats, prev_hs, None, ego_pose)
        elif feats_dim == 5:  # bs, time, c, h, w
            return self.forward_all_frames(feats, prev_hs, None, ego_pose)

    def onnx_export(self, feat, align_prev_hs, grid):
        align_prev_hs = self.prev_hs_quant_2(align_prev_hs)
        offset_out = self.offset_head(feat)
        if self.use_mln:
            self.mln_layer.forward = self.mln_layer.onnx_export
            align_prev_hs = self.mln_layer(align_prev_hs)
        else:
            self.motion_align.forward = self.motion_align.onnx_export
            align_prev_hs = self.motion_align(align_prev_hs, grid=grid, offset=offset_out)
        hs = self.cell(feat, align_prev_hs)
        hs = self.prev_hs_quant_2(hs)
        return hs
