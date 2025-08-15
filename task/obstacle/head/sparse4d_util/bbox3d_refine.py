import torch
import torch.nn as nn
import numpy as np
from task.obstacle.head.sparse4d_util.layers import linear_relu_ln
from task.obstacle.head.sparse4d_util.bbox3d import Bbox3D


class SparseBox3DRefinementModule(nn.Module):
    def __init__(self, embed_dims, output_dim, num_cls, with_quality_estimation):
        super(SparseBox3DRefinementModule, self).__init__()

        self.embed_dims = embed_dims
        self.output_dim = output_dim
        self.num_cls = num_cls
        self.refine_state = (list(range(Bbox3D.LOC_START, Bbox3D.LOC_END)) +
                             list(range(Bbox3D.SIZE_START, Bbox3D.SIZE_END)))
        # enable yaw refine
        self.refine_state += list(range(Bbox3D.YAW_START, Bbox3D.YAW_END))

        self.cls_layers = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2),
            nn.Linear(self.embed_dims, self.num_cls)
        )
        self.reg_layers = nn.Sequential(
            *linear_relu_ln(embed_dims, 2, 2),
            nn.Linear(self.embed_dims, self.output_dim)
        )
        self.with_quality_estimation = with_quality_estimation
        if self.with_quality_estimation:
            self.quality_layers = nn.Sequential(
                *linear_relu_ln(embed_dims, 1, 2),
                nn.Linear(self.embed_dims, 2)
            )
        self.init_weights()

    def init_weights(self):
        prior_prob = 0.01
        bias_init = float(-np.log((1 - prior_prob) / prior_prob))
        nn.init.constant_(self.cls_layers[-1].bias, bias_init)

    def forward(self, instance_feature, anchor, anchor_embed):
        cls_output = self.cls_layers(instance_feature)
        feature = instance_feature + anchor_embed
        reg_output = self.reg_layers(feature)
        refine_output = reg_output[..., :len(self.refine_state)] + anchor[..., :len(self.refine_state)]
        # plugin don't support cat empty tensor
        if self.output_dim == len(self.refine_state):
            reg_output = refine_output
        else:
            reg_output = torch.cat(
                [refine_output, reg_output[..., len(self.refine_state):]],
                dim=-1,
            )
        if self.with_quality_estimation:
            quality_output = self.quality_layers(feature)
        else:
            quality_output = None
        return reg_output, cls_output, quality_output
