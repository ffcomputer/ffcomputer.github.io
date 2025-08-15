import torch
import torch.nn as nn
import numpy as np
from task.obstacle.head.sparse4d_util.layers import linear_relu_ln


class SparsePoint3DRefinementModule(nn.Module):
    def __init__(self, embed_dims, num_sample, coords_dim, attr_dim, num_cls):
        super(SparsePoint3DRefinementModule, self).__init__()

        self.embed_dims = embed_dims
        self.output_dim = num_sample * coords_dim  # 40 
        self.coords_dim = coords_dim
        self.num_sample = num_sample
        self.num_cls = num_cls
        self.cls_layers = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2),
            nn.Linear(self.embed_dims, self.num_cls)
        )
        self.reg_layers = nn.Sequential(
            *linear_relu_ln(embed_dims, 2, 2),
            nn.Linear(self.embed_dims, self.output_dim)
        )
        self.attri_layers = nn.Sequential(
            *linear_relu_ln(embed_dims, 2, 2),
            nn.Linear(self.embed_dims, attr_dim * num_sample)
        )
        self.init_weight()

    def init_weight(self):
        prior_prob = 0.01
        bias_init = float(-np.log((1 - prior_prob) / prior_prob))
        nn.init.constant_(self.cls_layers[-1].bias, bias_init)

    def forward(self, instance_feature, anchor, anchor_embed):
        cls_output = self.cls_layers(instance_feature)
        attri_output = self.attri_layers(instance_feature)
        feature = instance_feature + anchor_embed
        reg_output = self.reg_layers(feature)
        refine_output = reg_output[..., :self.coords_dim * self.num_sample] + anchor[...,
                                                                              :self.coords_dim * self.num_sample]
        return refine_output, cls_output, attri_output, None
