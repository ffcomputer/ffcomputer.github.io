import torch
import torch.nn as nn
from model.builder import TEMPORAL
from model.base_module import BaseModule
from model.temporal.motion_alignment import MotionAlignment
from horizon_plugin_pytorch.quantization import QuantStub


@TEMPORAL.register()
class RecurrentConcat(BaseModule):
    def __init__(self, config):
        super().__init__()

        temporal_config = config['Temporal']
        global_config = config['Global']
        in_c = temporal_config['in_c']
        kernel = temporal_config['kernel']
        stride = temporal_config['stride']
        padding = (kernel - 1) // 2
        self.motion_align = MotionAlignment(global_config['grid_conf'])
        self.conv_layer = nn.Conv2d(2 * in_c, in_c, kernel, stride, padding, bias=True)
        self.init_weights()
        self.prev_hs_quant = QuantStub()

    def forward_single_frame(self, feat, prev_hs, prev_cs, cur_ego_pose):
        if prev_hs is None:
            prev_hs = feat
        else:
            prev_hs = self.prev_hs_quant(prev_hs)
        if cur_ego_pose is not None:
            prev_hs = self.motion_align(prev_hs, cur_ego_pose[:, 0, ...], cur_ego_pose[:, 1, ...])
        hs = self.conv_layer(torch.cat([prev_hs, feat], dim=1))
        return hs, None

    def forward_all_frames(self, feats, prev_hs, prev_cs, ego_pose):
        time = feats.shape[1]
        outputs = []
        for t in range(time):
            if t > 0:
                cur_ego_pose = ego_pose[:, t - 1: t + 1, ...]
            else:
                cur_ego_pose = None
            prev_hs, _ = self.forward_single_frame(feats[:, t, ...], prev_hs,
                                                   None, cur_ego_pose)
            outputs.append(prev_hs)
        outputs = torch.stack(outputs, dim=1)  # b,t,c,h,w
        return outputs

    def forward(self, feats, prev_hs, prev_cs, ego_pose):
        feats_dim = len(feats.size())
        if feats_dim == 4:  # bs, c, h, w
            return self.forward_single_frame(feats, prev_hs, None, ego_pose)
        elif feats_dim == 5:  # bs, time, c, h, w
            return self.forward_all_frames(feats, prev_hs, None, ego_pose)

    def onnx_export(self, feat, prev_hs, ego0_to_ego1):
        prev_hs = self.prev_hs_quant(prev_hs)
        self.motion_align.forward = self.motion_align.onnx_export
        prev_hs = self.motion_align(prev_hs, ego0_to_ego1=ego0_to_ego1)

        hs = self.conv_layer(torch.cat([prev_hs, feat], dim=1))
        return hs
