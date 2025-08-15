import torch
from torch import nn
from torch.nn import functional as F
import copy
import random
from pytorch_lightning.utilities import rank_zero_info
from model.base_module import BaseModule
from task.base.builder import HEAD
from util.transformer_util import xavier_init
from torch.quantization import DeQuantStub
from util.transformer_util import _get_activation_fn
from util.transformer_util import _get_clones
from horizon_plugin_pytorch.quantization import QuantStub
from horizon_plugin_pytorch.nn import MultiScaleDeformableAttention as MSDeformAttn
from model.msda.base_msda import HorizonMultiScaleDeformableAttention as HorizonMSDeformAttn

class AttentionFusion(nn.Module):
    def __init__(self):
        super(AttentionFusion, self).__init__()
        # 定义 MLP 层
        self.mlp = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 256)
        )

    def forward(self, tensor1, tensor2):
        # tensor1: [20, 10, 256]
        # tensor2: [20, 100, 256]
        scores = torch.bmm(tensor1, tensor2.transpose(1, 2)) / (256 ** 0.5)
        attention_weights = F.softmax(scores, dim=-1)
        weighted_tensor2 = torch.bmm(attention_weights, tensor2)
        # 注意力融合后的特征
        attention_fused = weighted_tensor2 + tensor1
        # 通过 MLP 进行非线性变换
        output = self.mlp(attention_fused)
        return output

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class PointAggregateBlock(nn.Module):
    def __init__(self, hidden_size: int, aggre_out: bool, dropout: float = 0.1) -> None:
        super(PointAggregateBlock, self).__init__()
        self.aggre_out = aggre_out

        self.fc1 = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(inplace=True),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(inplace=True),
        )
        self.norm = nn.LayerNorm(hidden_size)

    def _global_maxpool_aggre(self, feat):
        return F.adaptive_avg_pool1d(feat.permute(0, 2, 1), 1).permute(0, 2, 1)

    def forward(self, x_inp):
        x = self.fc1(x_inp)  # [N_{lane}, 10, hidden_size]
        x_aggre = self._global_maxpool_aggre(x)
        x_aggre = torch.cat([x, x_aggre.repeat([1, x.shape[1], 1])], dim=-1)

        out = self.norm(x_inp + self.fc2(x_aggre))
        if self.aggre_out:
            return self._global_maxpool_aggre(out)
        else:
            return out

class NaviNet(nn.Module):
    def __init__(self, in_size=3, hidden_size=128, dropout=0.1):
        super(NaviNet, self).__init__()

        self.proj = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(inplace=True),
        )
        self.aggre1 = PointAggregateBlock(
            hidden_size=hidden_size, aggre_out=False, dropout=dropout
        )
        self.aggre2 = PointAggregateBlock(
            hidden_size=hidden_size, aggre_out=True, dropout=dropout
        )

    def forward(self, feats):
        x = self.proj(feats)
        x = self.aggre1(x)
        x = self.aggre2(x)
        return x

@HEAD.register()
class PlanningHeadXy(BaseModule):
    def __init__(self, vcs_range, attributes, config):
        super().__init__()
        head_config = config['Task']['planning']['head']
        quant_input = head_config.get('quant_input', False)
        self.quant = QuantStub() if quant_input else None
        self.stage = config['Global']['stage']

        in_c = head_config['in_c']
        self.d_model = head_config['d_model']
        assert in_c == self.d_model
        self.only_last_layer = head_config['only_last_layer'] if 'only_last_layer' in head_config else False
        self.with_speed = head_config['with_speed'] if 'with_speed' in head_config else False
        self.mask_navi_rate = head_config['mask_navi_rate'] if 'mask_navi_rate' in head_config else 0.0
        self.navi_with_post = head_config['navi_with_post'] if 'navi_with_post' in head_config else False
        self.use_ego_info = head_config['use_ego_info'] if 'use_ego_info' in head_config else False
        self.use_map_in_panning_head = head_config['use_map_in_panning_head'] if 'use_map_in_panning_head' in head_config else True
        # v1 是原版， v2 是小改，unsqueeze(1), v3 是 query 改成导航
        self.map_fusion_attetion_type = head_config['map_fusion_attetion_type'] if 'map_fusion_attetion_type' in head_config else 'v2'
        nhead = head_config['nhead']
        dim_feedforward = head_config['dim_feedforward']
        dropout = head_config['dropout']
        dec_n_points = head_config['dec_n_points']
        activation = head_config['activation']
        num_decoder_layers = head_config['num_decoder_layers']
        # 最后一层head的数量，一种是只有一个，一种是和num_decoder_layers相等
        if self.only_last_layer:
            num_out_decoder_layers = 1
        else:
            num_out_decoder_layers = num_decoder_layers
        grid_align_num = head_config['grid_align_num']
        feats_size = head_config['feats_size']
        self.num_trajectory = head_config['num_trajectory']
        self.num_pts_per_trajectory = head_config['num_pts_per_trajectory']
        self.num_navi_points = head_config['num_navi_points']
        num_feature_levels = 1
        decoder_layer = DeformableTransformerDecoderLayer(feats_size, self.d_model, dim_feedforward,
                                                          dropout, activation,
                                                          num_feature_levels, nhead,
                                                          dec_n_points, self.num_pts_per_trajectory,
                                                          stage=self.stage,
                                                          grid_align_num=grid_align_num)
        self.decoder = DeformableTransformerDecoder(decoder_layer, num_decoder_layers,
                                                    return_intermediate=True)

        self.instance_embedding = nn.Embedding(self.num_trajectory, self.d_model * 2)

        self.navi_embedder = nn.Sequential(
            nn.Linear(self.num_navi_points*3, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.d_model)
        )

        if self.use_ego_info:
            self.egoinfo_embedder = nn.Sequential(
                nn.Linear(16, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.d_model),
                nn.Dropout(p=0.5)
            )

        self.query_pos_proj = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.num_pts_per_trajectory * self.d_model)
        )
        self.reference_points = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 2)
        )

        num_fc = head_config['num_fc']
        self.num_decoder_layers = num_decoder_layers

        if self.with_speed:
             # init speed branches
            speed_branch = []
            for _ in range(num_fc):
                speed_branch.append(nn.Linear(self.d_model, self.d_model))
                speed_branch.append(nn.LayerNorm(self.d_model))
                speed_branch.append(nn.ReLU(inplace=True))
            speed_branch.append(nn.Linear(self.d_model, self.num_pts_per_trajectory * 1))
            speed_branch = nn.Sequential(*speed_branch)
            self.speed_branch = nn.ModuleList(
                [copy.deepcopy(speed_branch) for _ in range(num_out_decoder_layers)])
        else:
            self.speed_branch = None
        # init pts branches
        pts_branch = []
        for _ in range(num_fc):
            pts_branch.append(nn.Linear(self.d_model, self.d_model))
            pts_branch.append(nn.LayerNorm(self.d_model))
            pts_branch.append(nn.ReLU(inplace=True))
        pts_branch.append(nn.Linear(self.d_model, self.num_pts_per_trajectory * 2))
        pts_branch = nn.Sequential(*pts_branch)
        self.pts_branches = nn.ModuleList(
            [copy.deepcopy(pts_branch) for _ in range(num_out_decoder_layers)])

        # init modality branches
        cls_branch = []
        for _ in range(num_fc):
            cls_branch.append(nn.Linear(self.d_model, self.d_model))
            cls_branch.append(nn.LayerNorm(self.d_model))
            cls_branch.append(nn.ReLU(inplace=True))
        cls_branch.append(nn.Linear(self.d_model, 1))
        cls_branch = nn.Sequential(*cls_branch)
        self.cls_branches = nn.ModuleList(
            [copy.deepcopy(cls_branch) for _ in range(num_out_decoder_layers)])
        self.instance_embed_quant = QuantStub()
        self.navi_info_quant = QuantStub()
        self.ego_info_quant = QuantStub()

        for i in range(num_out_decoder_layers):
            self.add_module(f"pts_out_dequant{i}", DeQuantStub())
            self.add_module(f"cls_out_dequant{i}", DeQuantStub())
        self.analysis_calib = False
        self.deploy = False

        if self.navi_with_post:
            self.navi_post_net = NaviNet(in_size=3, hidden_size=self.d_model)

        if self.map_fusion_attetion_type in ['v1', 'v2']:
            self.mlp = MLP(in_c, 2 * in_c, in_c)
        self.p = 0.1
        self.d_k_quant = QuantStub()

    def set_qat_output(self):
        self.add_module(
            "pts_branches_output", copy.deepcopy(self.pts_branches)
        )
        for i in range(self.num_decoder_layers):
            self.decoder.layers[i].set_qat_output()
        self.deploy = True

    def init_weight(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, HorizonMSDeformAttn):
                m.init_weights()
                rank_zero_info(
                    f'Initialized by '
                    f'user-defined `init_weights`'
                    f' in {self.__class__.__name__} {m.__class__.__name__} ')

            if isinstance(m, MSDeformAttn):
                m._reset_parameters()
        xavier_init(self.reference_points, distribution='uniform', bias=0.)

    def random_mask_navi_info(self, navi_info, mask_navi_rate=0.0, mask_near=False):
        if mask_navi_rate < 1e-6:
            return navi_info
        batch_size = navi_info.size(0)
        navi_info2 = navi_info.reshape(batch_size, self.num_navi_points, 3)
        navi_mask = navi_info2[:, :, 2]
        batch_navi_mask = navi_mask.sum(dim=1) > 20 # 1024 个点，大于20个点认为有比较合理的导航
        navi_sum = batch_navi_mask.sum()
        mask_num = int(navi_sum * mask_navi_rate)
        if mask_num == 0:
            mask_num = random.choice([0, 1])
        if mask_num == 0:
            return navi_info
        # 从 batch_navi_mask 中随机选择 mask_num 个 navi 设置成0
        true_indices = torch.nonzero(batch_navi_mask).squeeze(1)
        if len(true_indices) >= mask_num:
            selected_indices = true_indices[torch.randperm(len(true_indices))[:mask_num]]
        else:
            return navi_info
        navi_info[selected_indices, :] = 0
        if mask_near:
            # mask 掉近处的导航
            navi_info2 = navi_info.reshape(batch_size, self.num_navi_points, 3)
            navi_mask = navi_info2[:, :, 2]
            batch_navi_mask = navi_mask.sum(dim=1) > 20
            true_indices = torch.nonzero(batch_navi_mask).squeeze()
            selected_indices = true_indices[torch.randperm(len(true_indices))[:mask_num]]
            navi_info2[selected_indices, :800, :] = 0
            navi_info = navi_info2.reshape(batch_size, -1)
            return navi_info
        return navi_info

    def cross_attention_v2(self, query, key, value):
        output = F.scaled_dot_product_attention(query, key, value,
            dropout_p=(self.p if self.training else 0.0))
        output = query + output
        output = output.squeeze(1)
        return output

    def cross_attention(self, query, key, value):
        attention_scores = torch.matmul(query, key.transpose(-2, -1))
        d_k = self.d_k_quant(torch.tensor([query.size(-1)], dtype=torch.float32).to(attention_scores.device))
        scaled_attention_scores = attention_scores / torch.sqrt(d_k)
        attention_weights = F.softmax(scaled_attention_scores, dim=-1)
        output = torch.matmul(attention_weights, value)
        output = output.sum(dim=1)
        output = self.mlp(output)
        return output

    def forward_transformer(self, data_dict):
        x = data_dict['bev_feature']
        if self.quant is not None:
            x = self.quant(x)
        bs, c, h, w = x.shape
        spatial_shapes = [(h, w)]
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=x.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        memory = x.flatten(2).transpose(1, 2)  # b,c,h,w --> b,c,h*w --> b,h*w,c

        instance_embed = self.instance_embed_quant(self.instance_embedding.weight).unsqueeze(0).expand(bs, -1, -1)  # bs,n,512
        query_mask = torch.ones(bs, self.num_trajectory, device=x.device)  # bs,n
        query_mask = ~query_mask.bool()

        query_embed, tgt = torch.split(instance_embed, self.d_model, dim=2)  # bs,n,512

        # cond: ego_info and navi_info
        navi_info = data_dict['navi_info']
        navi_info = self.navi_info_quant(navi_info).reshape(bs, -1)
        navi_info = self.random_mask_navi_info(navi_info, self.mask_navi_rate)
        # 记录 mask 之后的导航信息在后续模块中使用
        data_dict['navi_info_masked'] = navi_info
        navi_embed = self.navi_embedder(navi_info)

        if self.use_ego_info:
            ego_info = data_dict['ego_info']
            ego_info = self.ego_info_quant(ego_info).reshape(bs, -1)
            egoinfo_embed = self.egoinfo_embedder(ego_info)
            navi_embed = navi_embed + egoinfo_embed

        if self.use_map_in_panning_head:
            assert('map' in data_dict)
            map_feat = data_dict['map']['query'][-1]
            if self.quant is not None:
                map_feat = self.quant(map_feat)
            if map_feat is not None:
                if self.map_fusion_attetion_type in ['v1']:
                    navi_embed = self.cross_attention(map_feat, navi_embed, navi_embed)
                elif self.map_fusion_attetion_type in ['v2']:
                    navi_embed = self.cross_attention(map_feat, navi_embed.unsqueeze(1), navi_embed.unsqueeze(1))
                elif self.map_fusion_attetion_type in ['v3']:
                    navi_embed = self.cross_attention_v2(navi_embed.unsqueeze(1), map_feat, map_feat)

        cond = navi_embed.unsqueeze(1).repeat(1, self.num_trajectory, 1)

        query_pos = self.query_pos_proj(query_embed).view(bs, self.num_trajectory,
                                                          self.num_pts_per_trajectory, self.d_model)
        reference_points = self.reference_points(query_pos)  # bs,n,m,2
        hs, inter_references = self.decoder(tgt, reference_points, memory, cond,
                                            spatial_shapes, level_start_index, query_pos,
                                            key_padding_mask=query_mask,
                                            reg_branch=self.pts_branches)
        return hs, reference_points, inter_references

    def forward_branch(self, hs, init_reference, inter_references, data_dict, compile_model):
        outputs = []
        if self.only_last_layer:
            bs = hs[0].shape[0]
            cls_out = self.cls_branches[0](hs[-1])
            cls_out = getattr(self, f"cls_out_dequant{0}")(cls_out)
            if self.deploy:
                pts_out = getattr(self, "pts_branches_output")[0](hs[-1])
            else:
                pts_out = self.pts_branches[0](hs[-1])
            pts_out = getattr(self, f"pts_out_dequant0")(pts_out)

            if self.speed_branch:
                speed_out = self.speed_branch[0]((hs[-1]))
                speed_out = speed_out.view(bs, self.num_trajectory, self.num_pts_per_trajectory, 1)
            cls_out = cls_out.view(bs, self.num_trajectory, -1)
            pts_out = pts_out.view(bs, self.num_trajectory, self.num_pts_per_trajectory, 2)

            # 暂时打桩保持输出是4个，实际只使用 前面 2个， x, y
            if self.with_speed:
                pts_out = torch.cat([pts_out, speed_out, speed_out], dim=-1)
            else:
                pts_out = torch.cat([pts_out, pts_out], dim=-1)
            pts_out = pts_out.view(bs, self.num_trajectory, -1) # bs,N,mx4
            y = torch.cat([pts_out, cls_out], dim=-1) # bs,N,mx4+1
            outputs.append(y)
            return outputs

        for lvl in range(len(hs)):  # hs: 6,bs,nq,256
            bs = hs[lvl].shape[0]

            # cls
            cls_out = self.cls_branches[lvl](hs[lvl]) # bs,N,1
            cls_out = getattr(self, f"cls_out_dequant{lvl}")(cls_out)
            # speed
            if self.speed_branch:
                speed_out = self.speed_branch[lvl]((hs[lvl]))
                speed_out = speed_out.view(bs, self.num_trajectory, -1)
            # points
            if self.deploy:
                pts_out = getattr(self, "pts_branches_output")[lvl](hs[lvl])
            else:
                pts_out = self.pts_branches[lvl](hs[lvl])
            pts_out = getattr(self, f"pts_out_dequant{lvl}")(pts_out)

            if compile_model:
                if self.analysis_calib:
                    cls_out = cls_out.view(bs, self.num_trajectory, -1)
                    pts_out = pts_out.view(bs,
                        self.num_trajectory, self.num_pts_per_trajectory, 2)
                    if self.with_speed:
                        pts_out = torch.cat([pts_out, speed_out, speed_out], dim=-1)
                    else:
                        pts_out = torch.cat([pts_out, pts_out], dim=-1)
                    analysis_calib_out_list = [cls_out.sigmoid(), pts_out]
                    outputs.append(analysis_calib_out_list)
                else:
                    out_list = [cls_out, pts_out]
                    outputs.append(out_list)
            else:
                cls_out = cls_out.view(bs, self.num_trajectory, -1)
                pts_out = pts_out.view(bs, self.num_trajectory, self.num_pts_per_trajectory, 2)

                # 暂时打桩保持输出是4个，实际只使用 前面 2个， x, y
                if self.with_speed:
                    pts_out = torch.cat([pts_out, speed_out, speed_out], dim=-1)
                else:
                    pts_out = torch.cat([pts_out, pts_out], dim=-1)
                pts_out = pts_out.view(bs, self.num_trajectory, -1) # bs,N,mx4
                y = torch.cat([pts_out, cls_out], dim=-1) # bs,N,mx4+1
                outputs.append(y)
        return outputs

    def forward(self, data_dict, compile_model=False):
        hs, init_reference, inter_reference = self.forward_transformer(data_dict)
        if self.navi_with_post:
            # 导航特征再次编码加在hidden state 中
            navi_info = data_dict['navi_info_masked']
            navi_info2 = navi_info.reshape(navi_info.size(0), self.num_navi_points, -1)
            navi_embed = self.navi_post_net(navi_info2)
            navi_embed = navi_embed.repeat(1, hs[0].size(1), 1)
            new_hs = []
            for item in hs:
                new_item = item + navi_embed
                new_hs.append(new_item)
            hs = [item for item in new_hs]

        multi_layer_preds = self.forward_branch(hs, init_reference, inter_reference, data_dict, compile_model)
        preds_dict = self.multi_layer_list_to_dict(multi_layer_preds)
        if compile_model:
            return preds_dict
        return hs, preds_dict, {}

class DeformableTransformerDecoderLayer(nn.Module):
    def __init__(self, feats_size, d_model=256, d_ffn=1024,
                 dropout=0.1, activation="relu",
                 n_levels=4, n_heads=8, n_points=4,
                 num_pts_per_query=60,
                 stage='float',
                 grid_align_num=60):
        super().__init__()
        self.stage = stage
        self.output_proj_down = True
        # self attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # cross attention
        if self.stage == 'float':
            self.cross_attn = MSDeformAttn(
                d_model,
                n_heads,
                n_levels,
                n_points,
                batch_first=True
            )
        else:
            self.cross_attn = HorizonMSDeformAttn(
                d_model,
                num_levels=n_levels,
                num_heads=n_heads,
                num_points=n_points,
                batch_first=True,
                grid_align_num=grid_align_num,
                feats_size=feats_size
            )
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)


        if self.output_proj_down:
            self.output_proj = nn.Sequential(
                nn.Linear(d_model * num_pts_per_query, d_model * 2),
                nn.ReLU(),
                nn.Linear(d_model * 2, d_model),
            )
        else:
            self.output_proj = nn.Sequential(
                nn.Linear(d_model * num_pts_per_query, d_model * num_pts_per_query // 2),
                nn.ReLU(),
                nn.Linear(d_model * num_pts_per_query // 2, d_model),
                nn.ReLU(),
                nn.Linear(d_model, d_model),
            )

        # AdaLN
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model, bias=True)
        )

        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )

        # ffn
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.deploy = False

    def set_qat_output(self):
        self.deploy = True
        self.norm11 = copy.deepcopy(self.norm1)
        self.norm12 = copy.deepcopy(self.norm1)
        self.norm21 = copy.deepcopy(self.norm2)
        self.norm22 = copy.deepcopy(self.norm2)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward(self, tgt, query_pos, reference_points, src, cond, src_spatial_shapes, level_start_index,
                key_padding_mask):
        bs, n_queries, d_model = tgt.shape  # bs,n,256

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(cond).chunk(6, dim=-1)
        if not self.deploy:
            tgt2 = modulate(self.norm1(tgt), shift_msa, scale_msa)
        else:
            tgt2 = modulate(self.norm11(tgt), shift_msa, scale_msa)

        # self attention
        q = k = tgt2
        tgt2 = self.self_attn(q.transpose(0, 1), k.transpose(0, 1), tgt.transpose(0, 1),
                               key_padding_mask=key_padding_mask)[0].transpose(0, 1) * gate_msa
        tgt = tgt + self.dropout1(tgt2)

        if not self.deploy:
            tgt = self.norm1(tgt)
        else:
            tgt = self.norm12(tgt)

        # cross attention
        if self.stage != 'float':
            assert self.cross_attn.feats_size == [[y, x] for x, y in src_spatial_shapes.tolist()]

        tgt2 = self.cross_attn(self.with_pos_embed(tgt.unsqueeze(2), query_pos).flatten(1, 2),
                               reference_points=reference_points, value=src, spatial_shapes=src_spatial_shapes)
        tgt2 = tgt2.view(bs, n_queries, -1) # bs, n, d_model*m
        tgt2 = self.output_proj(tgt2)
        tgt2 = tgt2 + gate_msa * tgt2

        tgt = tgt + self.dropout2(tgt2)
        if not self.deploy:
            tgt = self.norm2(tgt)
            tgt = tgt + gate_mlp * self.mlp(modulate(self.norm2(tgt), shift_mlp, scale_mlp))
        else:
            tgt = self.norm21(tgt)
            tgt = tgt + gate_mlp * self.mlp(modulate(self.norm22(tgt), shift_mlp, scale_mlp))

        # ffn
        tgt = self.forward_ffn(tgt)
        return tgt


class DeformableTransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.return_intermediate = return_intermediate

    def forward(self, tgt, reference_points_unnormalized, src, cond, src_spatial_shapes, src_level_start_index, query_pos,
                key_padding_mask=None, reg_branch=None):
        output = tgt
        intermediate = []
        intermediate_reference_points = []
        bs = reference_points_unnormalized.shape[0]
        for lid, layer in enumerate(self.layers):
            reference_points = reference_points_unnormalized.sigmoid()
            ref_shape = reference_points.shape # bs,n,m,2
            assert ref_shape[-1] == 2
            reference_points_reshape = reference_points.view(bs, -1, 2)  # bs,n*m,2
            reference_points_input = reference_points_reshape.unsqueeze(2)
            output = layer(output, query_pos, reference_points_input, src, cond, src_spatial_shapes, src_level_start_index,
                           key_padding_mask=key_padding_mask)

            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)
        if self.return_intermediate:
            return intermediate, intermediate_reference_points
        else:
            return [output], [reference_points]


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


def control_to_traj(controls, v_0):
    theta_0 = x_0 = y_0 = torch.zeros_like(v_0)
    trajs = bicycle_model(controls, v_0, x_0, y_0, theta_0)
    return trajs


def bicycle_model(control, v_0, x_0, y_0, theta_0):
    """Implements a bicycle model to predict vehicle trajectory given control inputs and initial state.

    The bicycle model approximates vehicle motion using a simplified kinematic model with two control inputs:
    acceleration and steering angle. It integrates the motion equations over time to generate the trajectory.

    Args:
        control (torch.Tensor): Control inputs of shape (N, L, 2) where N is batch size, L is sequence length.
                              control[:,:,0] is acceleration, control[:,:,1] is steering angle.
        v_0 (torch.Tensor): Initial velocity of shape (N,1)
        x_0 (torch.Tensor): Initial x position of shape (N,1)
        y_0 (torch.Tensor): Initial y position of shape (N,1)
        theta_0 (torch.Tensor): Initial heading angle of shape (N,1)

    Returns:
        torch.Tensor: Predicted trajectory coordinates of shape (N, L, 2) where each point is (x,y)

    Note:
        - Uses discrete time integration with dt=0.1s
        - Clamps acceleration to [-5,5] m/s^2 and steering to [-0.5,0.5] rad
        - Assumes constant wheelbase L=3.089m
        - Approximates tan(delta) ≈ delta for small steering angles
    """
    # https://github.com/MCZhi/DIPP/blob/main/model/planner.py#L39
    # https://arxiv.org/pdf/2207.10422
    dt = 0.1 # discrete time period [s]
    max_a = 5. # vehicle's accleration limits [m/s^2]
    max_d = 0.5 # vehicle's steering limits [rad]
    L = 3.089 # vehicle's wheelbase [m]

    # control normalization
    control = control.sigmoid() * 2. - 1. # [-1, 1]
    acc = control[:, :, 0] * max_a # vehicle's accleration [m/s^2]
    delta = control[:, :, 1] * max_d # vehicle's steering [rad]

    # speed
    v = v_0 + torch.cumsum(acc * dt, dim=1)
    v = torch.clamp(v, min=0)

    # angle
    d_theta = v * delta / L # use delta to approximate tan(delta)
    theta = theta_0 + torch.cumsum(d_theta * dt, dim=-1)
    theta = torch.fmod(theta, 2*torch.pi)

    # x and y coordniate
    x = x_0 + torch.cumsum(v * torch.cos(theta) * dt, dim=-1)
    y = y_0 + torch.cumsum(v * torch.sin(theta) * dt, dim=-1)

    # output trajectory
    traj = torch.stack([x, y, theta, v], dim=-1)

    return traj


def generate_new_order(n, m):
    indices = list(range(n))
    new_order = []
    for i in range(m):
        new_order.extend(indices[i:n:m])
    return new_order