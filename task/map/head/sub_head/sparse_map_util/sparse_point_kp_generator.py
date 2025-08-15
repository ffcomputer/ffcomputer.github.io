import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from horizon_plugin_pytorch.quantization import QuantStub


class SparsePoint3DKeyPointsGenerator(nn.Module):
    def __init__(self, embed_dims, num_polyline, num_pts_per_polyline, fix_scale=None):
        super(SparsePoint3DKeyPointsGenerator, self).__init__()
        self.embed_dims = embed_dims
        fix_height = (0,)
        self.num_pts_per_polyline = num_pts_per_polyline
        self.num_polyline = num_polyline
        self.ground_height = 0
        if fix_scale is None:
            fix_scale = [[0, 0], ]
        self.fix_height = np.array(fix_height)
        self.ground_height = 0
        self.num_pts = self.num_pts_per_polyline * len(fix_scale)
        self.fix_scale = nn.Parameter(torch.tensor(fix_scale, dtype=torch.float32), requires_grad=False)
        self.quant_scale = QuantStub()
        self.fix_height_quant = QuantStub()

    def forward(self, anchor, instance_feature=None):
        bs, num_anchor, _ = anchor.shape
        key_points = anchor[..., None, :self.num_pts_per_polyline * 2]

        key_points = key_points.reshape(bs, num_anchor, self.num_pts_per_polyline, 2)
        key_points = torch.cat(
            [
                key_points,
                key_points.new_zeros(key_points.shape[:-1] + (1,)),
            ],
            dim=-1,
        )
        return key_points

    @staticmethod
    def distance(anchor):
        return torch.norm(anchor[..., :2], p=2, dim=-1)
