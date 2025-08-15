import random

import torch
from horizon_plugin_pytorch.quantization import QuantStub
from torch import nn
from torch.nn import functional as F

from task.planning.modules.deformable_layers import (
    DeformableTransformerDecoder,
    DeformableTransformerDecoderLayer,
)
from task.planning.modules.layers import MLP
from task.planning.modules.navi_encoder import NaviNet


class PlanningEncoder(nn.Module):
    def __init__(self, head_config, stage):
        super().__init__()
        self.head_config = head_config
        self.stage = stage
        self.num_trajectory = self.head_config["num_trajectory"]
        self.d_model = self.head_config["d_model"]
        self.num_pts_per_trajectory = self.head_config["num_pts_per_trajectory"]
        self.num_decoder_layers = self.head_config["num_decoder_layers"]
        self.use_ego_info = (
            self.head_config["use_ego_info"]
            if "use_ego_info" in self.head_config
            else False
        )
        self.use_map_in_planning_head = (
            self.head_config["use_map_in_planning_head"]
            if "use_map_in_planning_head" in self.head_config
            else True
        )
        self.map_fusion_attention_type = (
            self.head_config["map_fusion_attention_type"]
            if "map_fusion_attention_type" in self.head_config
            else "v2"
        )
        self.navi_with_post = (
            self.head_config["navi_with_post"]
            if "navi_with_post" in self.head_config
            else False
        )
        self.num_navi_points = self.head_config["num_navi_points"]
        self.mask_navi_rate = (
            self.head_config["mask_navi_rate"] if "mask_navi_rate" in head_config else 0.0
        )

        self.instance_embed_quant = QuantStub()
        self.navi_info_quant = QuantStub()
        self.ego_info_quant = QuantStub()
        self.instance_embedding = nn.Embedding(self.num_trajectory, self.d_model * 2)

        self.navi_embedder = nn.Sequential(
            nn.Linear(self.num_navi_points * 3, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        if self.use_ego_info:
            self.egoinfo_embedder = nn.Sequential(
                nn.Linear(16, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.d_model),
                nn.Dropout(p=0.5),
            )
        if self.map_fusion_attention_type in ["v1", "v2"]:
            self.mlp = MLP(
                self.head_config["in_c"],
                2 * self.head_config["in_c"],
                self.head_config["in_c"],
            )
        self.query_pos_proj = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.num_pts_per_trajectory * self.d_model),
        )
        self.reference_points = nn.Sequential(
            nn.Linear(self.d_model, self.d_model), nn.ReLU(), nn.Linear(self.d_model, 2)
        )
        if self.navi_with_post:
            self.navi_post_net = NaviNet(in_size=3, hidden_size=self.d_model)

        decoder_layer = DeformableTransformerDecoderLayer(
            feats_size=self.head_config["feats_size"],
            d_model=self.d_model,
            d_ffn=self.head_config["dim_feedforward"],
            dropout=self.head_config["dropout"],
            activation=self.head_config["activation"],
            n_levels=1,
            n_heads=head_config["nhead"],
            n_points=head_config["dec_n_points"],
            num_pts_per_query=self.num_pts_per_trajectory,
            stage=self.stage,
            grid_align_num=self.head_config["grid_align_num"],
        )
        self.decoder = DeformableTransformerDecoder(
            decoder_layer=decoder_layer,
            num_layers=self.num_decoder_layers,
            return_intermediate=True,
        )

    def forward(
        self,
        bev_feature,
        ego_info,  # bs, 1, 16
        obstacle_feature,  # bs, 600, 256
        map_feature,  # bs, 100, 256
        navi_info,  # bs, 1024, 3
        driving_action_feature,  # None
    ):
        bs, c, h, w = bev_feature.shape
        spatial_shapes = [(h, w)]
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=bev_feature.device
        )
        level_start_index = torch.cat(
            (spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1])
        )
        memory = bev_feature.flatten(2).transpose(
            1, 2
        )  # b,c,h,w --> b,c,h*w --> b,h*w,c

        instance_embed = (
            self.instance_embed_quant(self.instance_embedding.weight)
            .unsqueeze(0)
            .expand(bs, -1, -1)
        )  # bs,n,512
        query_mask = torch.ones(
            bs, self.num_trajectory, device=bev_feature.device
        )  # bs,n
        query_mask = ~query_mask.bool()

        query_embed, tgt = torch.split(instance_embed, self.d_model, dim=2)  # bs,n,512

        # cond: ego_info and navi_info
        navi_info = self.navi_info_quant(navi_info).reshape(bs, -1)
        navi_info = self.random_mask_navi_info(navi_info, self.mask_navi_rate)
        navi_embed = self.navi_embedder(navi_info)

        if self.use_ego_info:
            ego_info = self.ego_info_quant(ego_info).reshape(bs, -1)
            egoinfo_embed = self.egoinfo_embedder(ego_info)
            navi_embed = navi_embed + egoinfo_embed

        if self.use_map_in_planning_head:
            if self.map_fusion_attention_type in ["v1"]:
                navi_embed = self.cross_attention(map_feature, navi_embed, navi_embed)
            elif self.map_fusion_attention_type in ["v2"]:
                navi_embed = self.cross_attention(
                    map_feature, navi_embed.unsqueeze(1), navi_embed.unsqueeze(1)
                )
            elif self.map_fusion_attention_type in ["v3"]:
                navi_embed = self.cross_attention_v2(
                    navi_embed.unsqueeze(1), map_feature, map_feature
                )

        cond = navi_embed.unsqueeze(1).repeat(1, self.num_trajectory, 1)

        query_pos = self.query_pos_proj(query_embed).view(
            bs, self.num_trajectory, self.num_pts_per_trajectory, self.d_model
        )
        reference_points = self.reference_points(query_pos)  # bs,n,m,2
        hs, inter_references = self.decoder(
            tgt,
            reference_points,
            memory,
            cond,
            spatial_shapes,
            level_start_index,
            query_pos,
            key_padding_mask=query_mask,
        )
        if self.navi_with_post:
            # 导航特征再次编码加在hidden state 中
            navi_info2 = navi_info.reshape(navi_info.size(0), self.num_navi_points, -1)
            navi_embed = self.navi_post_net(navi_info2)
            navi_embed = navi_embed.repeat(1, hs[0].size(1), 1)
            new_hs = []
            for item in hs:
                new_item = item + navi_embed
                new_hs.append(new_item)
            hs = [item for item in new_hs]
        return hs, reference_points, inter_references

    def random_mask_navi_info(self, navi_info, mask_navi_rate=0.0, mask_near=False):
        if mask_navi_rate < 1e-6:
            return navi_info
        batch_size = navi_info.size(0)
        navi_info2 = navi_info.reshape(batch_size, self.num_navi_points, 3)
        navi_mask = navi_info2[:, :, 2]
        batch_navi_mask = (
            navi_mask.sum(dim=1) > 20
        )  # 1024 个点，大于20个点认为有比较合理的导航
        navi_sum = batch_navi_mask.sum()
        mask_num = int(navi_sum * mask_navi_rate)
        if mask_num == 0:
            mask_num = random.choice([0, 1])
        if mask_num == 0:
            return navi_info
        # 从 batch_navi_mask 中随机选择 mask_num 个 navi 设置成0
        true_indices = torch.nonzero(batch_navi_mask).squeeze(1)
        if len(true_indices) >= mask_num:
            selected_indices = true_indices[
                torch.randperm(len(true_indices))[:mask_num]
            ]
        else:
            return navi_info
        navi_info[selected_indices, :] = 0
        if mask_near:
            # mask 掉近处的导航
            navi_info2 = navi_info.reshape(batch_size, self.num_navi_points, 3)
            navi_mask = navi_info2[:, :, 2]
            batch_navi_mask = navi_mask.sum(dim=1) > 20
            true_indices = torch.nonzero(batch_navi_mask).squeeze()
            selected_indices = true_indices[
                torch.randperm(len(true_indices))[:mask_num]
            ]
            navi_info2[selected_indices, :800, :] = 0
            navi_info = navi_info2.reshape(batch_size, -1)
            return navi_info
        return navi_info

    def cross_attention_v2(self, query, key, value):
        output = F.scaled_dot_product_attention(
            query, key, value, dropout_p=(self.p if self.training else 0.0)
        )
        output = query + output
        output = output.squeeze(1)
        return output

    def cross_attention(self, query, key, value):
        attention_scores = torch.matmul(query, key.transpose(-2, -1))
        d_k = query.size(-1)
        scaled_attention_scores = attention_scores / torch.sqrt(
            torch.tensor(d_k, dtype=torch.float32)
        )
        attention_weights = F.softmax(scaled_attention_scores, dim=-1)
        output = torch.matmul(attention_weights, value)
        output = output.sum(dim=1)
        output = self.mlp(output)
        return output
