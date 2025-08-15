import torch
import torch.nn as nn
from task.obstacle.attribute.obstacle_yaw import decode_multibin_torch
from task.obstacle.head.sparse4d_util.bbox3d import Bbox3D
from horizon_plugin_pytorch.quantization import QuantStub


class SparseBox3DKeyPointsGenerator(nn.Module):
    def __init__(self, embed_dims, fix_scale):
        super(SparseBox3DKeyPointsGenerator, self).__init__()
        self.embed_dims = embed_dims
        if fix_scale is None:
            fix_scale = ((0.0, 0.0, 0.0),)
        self.fix_scale = nn.Parameter(torch.tensor(fix_scale), requires_grad=False)
        self.num_pts = len(self.fix_scale)
        self.quant_scale = QuantStub()

    def forward(self, anchor):
        bs, num_anchor = anchor.shape[:2]
        anchor_dim = anchor[..., Bbox3D.SIZE_START:Bbox3D.SIZE_END]
        size = anchor_dim[:, :, None]
        scale = self.quant_scale(self.fix_scale)[None, None].repeat(bs, num_anchor, 1, 1)
        key_points = scale * size
        sin_yaw = anchor[..., Bbox3D.YAW_START].unsqueeze(-1)
        cos_yaw = anchor[..., Bbox3D.YAW_START + 1].unsqueeze(-1)
        key_points_x = cos_yaw * key_points[..., 0] - sin_yaw * key_points[..., 1]
        key_points_y = sin_yaw * key_points[..., 0] + cos_yaw * key_points[..., 1]
        key_points_z = key_points[..., 2]

        key_points = torch.stack([key_points_x, key_points_y, key_points_z], dim=-1)
        key_points = key_points + anchor[..., None, Bbox3D.LOC_START:Bbox3D.LOC_END]
        return key_points

    @staticmethod
    def distance(anchor):
        return torch.norm(anchor[..., :2], p=2, dim=-1)
