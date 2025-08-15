import torch.nn as nn
from task.obstacle.head.sparse4d_util.layers import linear_relu_ln
from task.obstacle.head.sparse4d_util.bbox3d import Bbox3D


class SparseBox3DEncoder(nn.Module):
    def __init__(self, embed_dims, is_temporal):
        super().__init__()

        self.embed_dims = embed_dims
        self.is_temporal = is_temporal

        self.loc_fc = self.embedding_layer(Bbox3D.LOC_END - Bbox3D.LOC_START)
        self.size_fc = self.embedding_layer(Bbox3D.SIZE_END - Bbox3D.SIZE_START)
        self.yaw_fc = self.embedding_layer(Bbox3D.YAW_END - Bbox3D.YAW_START)
        if self.is_temporal:
            self.vel_fc = self.embedding_layer(Bbox3D.VEL_END - Bbox3D.VEL_START)

        self.output_fc = self.embedding_layer(embed_dims)
        self.init_weights()

    def init_weights(self):
        for p in self.parameters():
            if p.dim() > 2:
                nn.init.xavier_uniform_(p)

    def embedding_layer(self, input_dims):
        return nn.Sequential(
            *linear_relu_ln(self.embed_dims, 1, 2, input_dims)
        )

    def forward(self, box_3d):
        loc_feat = self.loc_fc(box_3d[..., Bbox3D.LOC_START:Bbox3D.LOC_END])
        size_feat = self.size_fc(box_3d[..., Bbox3D.SIZE_START:Bbox3D.SIZE_END])
        yaw_feat = self.yaw_fc(box_3d[..., Bbox3D.YAW_START:Bbox3D.YAW_END])
        output = loc_feat + size_feat + yaw_feat
        if self.is_temporal:
            vel_feat = self.vel_fc(box_3d[..., Bbox3D.VEL_START:Bbox3D.VEL_END])
            output = output + vel_feat
        output = self.output_fc(output)
        return output
