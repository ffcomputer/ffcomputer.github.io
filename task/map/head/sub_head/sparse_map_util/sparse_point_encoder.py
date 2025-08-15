import torch.nn as nn
from task.obstacle.head.sparse4d_util.layers import linear_relu_ln


class SparsePoint3DEncoder(nn.Module):
    def __init__(self, embed_dims, num_sample, attri_dim, coords_dim):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_sample = num_sample
        self.input_dims = num_sample * coords_dim
        self.feature_fc = self.embedding_layer(self.input_dims)
        self.init_weight()

    def init_weight(self):
        for p in self.parameters():
            if p.dim() > 2:
                nn.init.xavier_uniform_(p)

    def embedding_layer(self, input_dims):
        return nn.Sequential(
            *linear_relu_ln(self.embed_dims, 1, 2, input_dims)
        )

    def forward(self, anchor):
        pos_feat = self.feature_fc(anchor)
        return pos_feat
