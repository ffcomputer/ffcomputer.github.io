import torch
from torch import nn
import numpy as np


class RegLayer(nn.Module):
    def __init__(self, embed_dims, shared_reg_fcs, group_reg_dims, num_reg=1):
        super().__init__()

        self.num_reg = num_reg
        reg_branch = []
        for _ in range(shared_reg_fcs):
            reg_branch.append(nn.Linear(embed_dims, embed_dims))
            reg_branch.append(nn.LayerNorm(embed_dims))
            reg_branch.append(nn.ReLU(inplace=True))
        self.reg_branch = nn.Sequential(*reg_branch)

        self.task_heads = nn.ModuleDict()
        for reg_key, reg_dim in group_reg_dims.items():
            self.task_heads[reg_key] = nn.Sequential(
                nn.Linear(embed_dims, embed_dims),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dims, reg_dim * num_reg)
            )

    def forward(self, x):
        reg_feat = self.reg_branch(x)
        outs = []
        for _, task_head in self.task_heads.items():
            out = task_head(reg_feat)
            outs.append(out)
        return outs


def img_to_vcs(x, vcs_range):
    img_pts = x[..., :2]
    others = x[..., 2:]
    vcs_y = (1 - img_pts[..., 0:1]) * (vcs_range[0] - vcs_range[2]) + vcs_range[2]
    vcs_x = (1 - img_pts[..., 1:2]) * (vcs_range[1] - vcs_range[3]) + vcs_range[3]
    if isinstance(x, torch.Tensor):
        result = torch.cat([vcs_x, vcs_y, others], dim=-1)
    elif isinstance(x, np.ndarray):
        result = np.concatenate([vcs_x, vcs_y, others], axis=-1)
    else:
        raise ValueError(f'{type(x)} is not supported')
    return result


def vcs_to_img(x, vcs_range):
    vcs_pts = x[..., :2]
    others = x[..., 2:]
    img_y = -((vcs_pts[..., 0:1] - vcs_range[3]) / (vcs_range[1] - vcs_range[3]) - 1)
    img_x = -((vcs_pts[..., 1:2] - vcs_range[2]) / (vcs_range[0] - vcs_range[2]) - 1)

    if isinstance(x, torch.Tensor):
        result = torch.cat([img_x, img_y, others], dim=-1)
    elif isinstance(x, np.ndarray):
        result = np.concatenate([img_x, img_y, others], axis=-1)
    else:
        raise ValueError(f'{type(x)} is not supported')
    return result
