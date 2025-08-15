import torch
from model.builder import TEMPORAL
from model.base_module import BaseModule
from model.temporal.conv_lstm_cell import ConvLSTMCell
from model.temporal.motion_alignment import MotionAlignment
from model.temporal.mln import MLN
from torch.quantization import DeQuantStub
from horizon_plugin_pytorch.quantization import QuantStub


@TEMPORAL.register()
class ConvLSTM(BaseModule):
    def __init__(self, config):
        super().__init__()

        temporal_config = config['Temporal']
        global_config = config['Global']
        self.hidden_c = temporal_config['hidden_c']
        self.use_mln = temporal_config['use_mln']
        if self.use_mln:
            bev_size = global_config['bev_size']
            self.mln_layer = MLN(12, self.hidden_c, bev_size)
        else:
            self.motion_align_1 = MotionAlignment(global_config['grid_conf'])
            self.motion_align_2 = MotionAlignment(global_config['grid_conf'])

        self.cell = ConvLSTMCell(in_c=temporal_config['in_c'],
                                 hidden_c=temporal_config['hidden_c'],
                                 kernel=temporal_config['kernel'],
                                 stride=temporal_config['stride'])

        self.prev_hs_quant_1 = QuantStub()
        self.prev_cs_quant_1 = QuantStub()
        self.prev_hs_quant_2 = QuantStub()
        self.prev_cs_quant_2 = QuantStub()
        self.prev_cs_dequant = DeQuantStub()
        self.prev_hs_dequant = DeQuantStub()

    def forward_single_frame(self, feat, prev_hs, prev_cs, cur_ego_pose):
        bs, _, h, w = feat.shape
        if prev_hs is None and prev_cs is None:
            prev_hs = torch.zeros([bs, self.hidden_c, h, w]).to(feat.device)
            prev_cs = torch.zeros([bs, self.hidden_c, h, w]).to(feat.device)
            prev_hs = self.prev_hs_quant_1(prev_hs)
            prev_cs = self.prev_cs_quant_1(prev_cs)
        else:
            prev_hs = self.prev_hs_quant_2(prev_hs)
            prev_cs = self.prev_cs_quant_2(prev_cs)

        if cur_ego_pose is not None:
            if self.use_mln:
                align_prev_hs = self.mln_layer(prev_hs, cur_ego_pose[:, 0, ...], cur_ego_pose[:, 1, ...])
                align_prev_cs = self.mln_layer(prev_cs, cur_ego_pose[:, 0, ...], cur_ego_pose[:, 1, ...])
            else:
                align_prev_hs = self.motion_align_1(prev_hs, cur_ego_pose[:, 0, ...], cur_ego_pose[:, 1, ...])
                align_prev_cs = self.motion_align_2(prev_cs, cur_ego_pose[:, 0, ...], cur_ego_pose[:, 1, ...])
        else:
            align_prev_hs = prev_hs
            align_prev_cs = prev_cs

        hs, cs = self.cell(feat, align_prev_hs, align_prev_cs)

        return hs, cs

    def forward_all_frames(self, feats, prev_hs, prev_cs, ego_pose):
        time = feats.shape[1]
        outputs = []
        for t in range(time):
            if t > 0:
                cur_ego_pose = ego_pose[:, t - 1:t + 1, ...]
            else:
                cur_ego_pose = None
            prev_hs, prev_cs = self.forward_single_frame(feats[:, t, ...], prev_hs, prev_cs, cur_ego_pose)
            outputs.append(prev_hs)
        outputs = torch.stack(outputs, dim=1)  # b,t,c,h,w
        return outputs

    def forward(self, feats, prev_hs, prev_cs, ego_pose):
        feats_dim = len(feats.size())
        if feats_dim == 4:  # bs, c, h, w
            return self.forward_single_frame(feats, prev_hs, prev_cs, ego_pose)
        elif feats_dim == 5:  # bs, time, c, h, w
            return self.forward_all_frames(feats, prev_hs, prev_cs, ego_pose)

    def onnx_export(self, feat, align_prev_hs, align_prev_cs, grid):
        align_prev_hs = self.prev_hs_quant_2(align_prev_hs)
        align_prev_cs = self.prev_cs_quant_2(align_prev_cs)
        if self.use_mln:
            self.mln_layer.forward = self.mln_layer.onnx_export
            align_prev_hs = self.mln_layer(align_prev_hs)
            align_prev_cs = self.mln_layer(align_prev_cs)
        else:
            self.motion_align_1.forward = self.motion_align_1.onnx_export
            self.motion_align_2.forward = self.motion_align_2.onnx_export
            align_prev_hs = self.motion_align_1(align_prev_hs, grid=grid)
            align_prev_cs = self.motion_align_2(align_prev_cs, grid=grid)
        hs, cs = self.cell(feat, align_prev_hs, align_prev_cs)
        return hs, cs
