import torch
from torch import nn
import copy
from pytorch_lightning.utilities import rank_zero_info
from collections import OrderedDict
from task.base.base_head import BaseHead
from task.base.util.head_util import RegLayer
from task.base.util.head_util import img_to_vcs
from util.transformer_util import xavier_init
from util.transformer_util import bias_init_with_prob
from util.transformer_util import _get_clones
from util.transformer_util import _get_activation_fn
from task.base.builder import HEAD
from torch.quantization import DeQuantStub
from horizon_plugin_pytorch.quantization import QuantStub
from horizon_plugin_pytorch.nn import MultiScaleDeformableAttention as MSDeformAttn
from model.msda.base_msda import HorizonMultiScaleDeformableAttention as HorizonMSDeformAttn


@HEAD.register()
class ObstacleHead(BaseHead):
    def __init__(self, vcs_range, attributes, config):
        super().__init__(vcs_range, attributes, config)

        self.vcs_range = vcs_range
        head_config = config['Task']['obstacle']['head']
        quant_input = head_config.get("quant_input", False)
        self.quantsub_input = QuantStub() if quant_input else None
        in_c = head_config['in_c']
        d_model = head_config['d_model']
        assert in_c == d_model
        nhead = head_config['nhead']
        dim_feedforward = head_config['dim_feedforward']
        dropout = head_config['dropout']
        dec_n_points = head_config['dec_n_points']
        activation = head_config['activation']
        num_decoder_layers = head_config['num_decoder_layers']
        num_queries = head_config['num_queries']
        self.stage = config['Global']['stage']
        grid_align_num = head_config['grid_align_num']
        feats_size = head_config.get('feats_size', [[280, 340], ])
        self.with_radar_prior = head_config['with_radar_prior']
        if self.with_radar_prior:
            self.radar_encoder = nn.Linear(4, d_model)
            self.quant_radar_input = QuantStub()
            self.weight_quant = QuantStub()

        num_feature_levels = 1
        decoder_layer = DeformableTransformerDecoderLayer(
            feats_size, d_model, dim_feedforward, dropout, activation,
            num_feature_levels, nhead, dec_n_points, self.stage,
            with_radar_prior=self.with_radar_prior,
            grid_align_num=grid_align_num)
        self.decoder = DeformableTransformerDecoder(decoder_layer, num_decoder_layers)

        self.reference_points = nn.Linear(d_model, 2)
        self.query_embed = nn.Embedding(num_queries, d_model * 2)
        self.analysis_calib = False

        num_fc = head_config['num_fc']
        output_channels = head_config['out_c']
        self.attributes = list(attributes.keys())
        attr_output_channels_dict = OrderedDict(zip(self.attributes[2:], output_channels[2:]))

        if 'ObstacleTrajectory' in self.attributes:
            num_trajectories = head_config['num_trajectories']
            attr_output_channels_dict['ObstacleTrajectory'] *= num_trajectories

        # init cls branches
        cls_branch = []
        for _ in range(num_fc):
            cls_branch.append(nn.Linear(d_model, d_model))
            cls_branch.append(nn.LayerNorm(d_model))
            cls_branch.append(nn.ReLU(inplace=True))
        cls_branch.append(nn.Linear(d_model, output_channels[0]))
        cls_branch = nn.Sequential(*cls_branch)
        self.cls_branches = nn.ModuleList(
            [copy.deepcopy(cls_branch) for _ in range(num_decoder_layers)])

        # init reg branches
        reg_branch = []
        for _ in range(num_fc):
            reg_branch.append(nn.Linear(d_model, d_model))
            reg_branch.append(nn.LayerNorm(d_model))
            reg_branch.append(nn.ReLU(inplace=True))
        reg_branch.append(nn.Linear(d_model, output_channels[1]))
        reg_branch = nn.Sequential(*reg_branch)
        self.reg_branches = nn.ModuleList(
            [copy.deepcopy(reg_branch) for _ in range(num_decoder_layers)])

        # init attr branches
        attr_branch = RegLayer(d_model, num_fc, attr_output_channels_dict)
        self.attr_branches = nn.ModuleList(
            [copy.deepcopy(attr_branch) for _ in range(num_decoder_layers)])

        self.init_weights()

        self.query_embeds_quant = QuantStub()
        self.quant = QuantStub()
        self.softmax = nn.Softmax(dim=-1)

        for i in range(num_decoder_layers):
            self.add_module(f"reference_out_dequant{i}", DeQuantStub())
            self.add_module(f"reg_out_dequant{i}", DeQuantStub())
            self.add_module(f"cls_out_dequant{i}", DeQuantStub())
            for attr_i in range(len(attr_output_channels_dict)):
                self.add_module(f"attr_out_dequant_{attr_i}_{i}", DeQuantStub())
            self.deploy = False

    def set_qat_output(self):
        self.add_module("reg_branches_output", copy.deepcopy(self.reg_branches))
        self.deploy = True

    def init_weights(self):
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
        # init last layer bias of cls branches
        bias_init = bias_init_with_prob(0.01)
        for m in self.cls_branches:
            nn.init.constant_(m[-1].bias, bias_init)

    def forward_transformer(self, data_dict, compile_model):
        x = data_dict['bev_feature']
        if self.quantsub_input is not None:
            x = self.quantsub_input(x)
        bs, c, h, w = x.shape
        spatial_shapes = [(h, w)]
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=x.device)
        memory = x.flatten(2).transpose(1, 2)  # b,c,h,w --> b,c,h*w --> b,h*w,c
        query_embed = self.query_embeds_quant(self.query_embed.weight)
        query_embed = query_embed.unsqueeze(0).expand(bs, -1, -1)  # bs,nq,256
        query_embed, tgt = torch.split(query_embed, c, dim=-1)
        reference_points_unnormalized = self.reference_points(query_embed)

        if self.with_radar_prior:
            if compile_model and 'radar_prior_mask' in data_dict:
                radar_prior = data_dict["radar"]
                radar_prior_mask = data_dict['radar_prior_mask']
                radar_prior_mask = data_dict['radar_prior_mask']
                weight = data_dict['obstacle_weight']
            else:
                radar_input = data_dict["radar"]
                radar_prior_mask = torch.all(radar_input[..., 2:] == -999, dim=-1)
                radar_prior = radar_input[..., :4]
                radar_prior[radar_prior_mask] = -1  # for quant friendly
                radar_prior_mask_per_frame = torch.all(radar_prior_mask, dim=-1)
                radar_prior_mask[radar_prior_mask_per_frame] = False
                if self.stage == "float":
                    weight = (~radar_prior_mask_per_frame).type(tgt.dtype)[:, None, None]
                else:
                    weight = (~radar_prior_mask_per_frame).type(torch.float32)[:, None, None]
            radar_prior = self.quant_radar_input(radar_prior)
            radar_prior_query = self.radar_encoder(radar_prior)
            weight = self.weight_quant(weight)
        else:
            radar_prior_mask = None
            radar_prior_query = None
            weight = None

        # when give reg_branch, the first 2 channels of reg_branch must be ObstacleCtr
        hs, inter_references_unnormalized = self.decoder(tgt, reference_points_unnormalized,
                                                         memory, spatial_shapes, query_embed,
                                                         key_padding_mask=None,
                                                         reg_branch=self.reg_branches,
                                                         radar_prior_query=radar_prior_query,
                                                         radar_prior_mask=radar_prior_mask,
                                                         weight=weight)
        return hs, reference_points_unnormalized, inter_references_unnormalized

    def forward_branch(self, hs, init_reference_unnormalized, inter_reference_unnormalized, compile_model):
        outputs = []
        for lvl in range(len(hs)):  # hs: 6,bs,nq,256
            if lvl == 0:
                reference_unnormalized = init_reference_unnormalized
            else:
                reference_unnormalized = inter_reference_unnormalized[lvl - 1]
            reference = getattr(self, "reference_out_dequant%d" % lvl)(reference_unnormalized)
            cls_out = self.cls_branches[lvl](hs[lvl])
            cls_out = getattr(self, "cls_out_dequant%d" % lvl)(cls_out)
            if self.deploy:
                reg_out = getattr(self, "reg_branches_output")[lvl](hs[lvl])
            else:
                reg_out = self.reg_branches[lvl](hs[lvl])

            reg_out = getattr(self, "reg_out_dequant%d" % lvl)(reg_out)
            attr_out = self.attr_branches[lvl](hs[lvl])
            attr_out_list = []
            for attr_i in range(len(attr_out)):
                attr_out_list.append(getattr(self, f"attr_out_dequant_{attr_i}_{lvl}")(attr_out[attr_i]))
            if compile_model:
                if self.analysis_calib:
                    reg_out += reference
                    reg_out = reg_out.sigmoid()
                    reg_out = img_to_vcs(reg_out, self.vcs_range)
                    analysis_calib_out_list = [reference, cls_out.sigmoid(), reg_out]
                    for attr_i in range(len(attr_out_list)):
                        attr_name = self.attributes[2:][attr_i]
                        cur_attr_out = attr_out_list[attr_i]
                        if attr_name == "ObstacleYaw":
                            local_yaw_0 = torch.arctan2(cur_attr_out[..., 8], cur_attr_out[..., 9])
                            local_yaw_1 = torch.arctan2(cur_attr_out[..., 10], cur_attr_out[..., 11]) + torch.pi / 2
                            local_yaw_2 = torch.arctan2(cur_attr_out[..., 12], cur_attr_out[..., 13]) + torch.pi
                            local_yaw_3 = torch.arctan2(cur_attr_out[..., 14], cur_attr_out[..., 15]) + torch.pi / 2 * 3
                            cur_attr_out = torch.cat([local_yaw_0, local_yaw_1, local_yaw_2, local_yaw_3])
                        elif attr_name in ["ObstacleOcclusion", "ObstacleStatic"]:
                            cur_attr_out = self.softmax(cur_attr_out)
                        analysis_calib_out_list.append(cur_attr_out)
                    outputs.append(analysis_calib_out_list)
                else:
                    out_list = [reference, cls_out, reg_out]
                    out_list.extend(attr_out_list)
                    outputs.append(out_list)
            else:
                reg_out = reg_out + reference
                reg_out = reg_out.sigmoid()
                reg_out = img_to_vcs(reg_out, self.vcs_range)
                attr_outs = torch.cat(attr_out_list, -1)
                y = torch.cat([cls_out, reg_out, attr_outs], dim=-1)  # bs,nq,n_attr
                outputs.append(y)
        return outputs

    def forward(self, data_dict, compile_model=False):
        hs, init_reference_unnormalized, inter_reference_unnormalized = self.forward_transformer(data_dict,
                                                                                                 compile_model)
        if compile_model:
            multi_layer_preds = self.forward_branch(hs, init_reference_unnormalized, inter_reference_unnormalized,
                                                    compile_model)
            if self.quantsub_input is not None:
                return multi_layer_preds[-1]
            preds_dict = self.multi_layer_list_to_dict(multi_layer_preds)
            return preds_dict
        else:
            multi_layer_preds = self.forward_branch(hs, init_reference_unnormalized, inter_reference_unnormalized,
                                                    compile_model)
            preds_dict = self.multi_layer_list_to_dict(multi_layer_preds)
            extra_dict = {}
            return hs, preds_dict, extra_dict


class DeformableTransformerDecoderLayer(nn.Module):
    def __init__(self, feats_size, d_model=256, d_ffn=1024,
                 dropout=0.1, activation="relu",
                 n_levels=4, n_heads=8, n_points=4,
                 stage='float',
                 with_radar_prior=False,
                 grid_align_num=8):
        super().__init__()
        self.with_radar_prior = with_radar_prior

        # self attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.self_attn_dropout = nn.Dropout(dropout)
        self.self_attn_norm = nn.LayerNorm(d_model)
        self.stage = stage

        # cross attention with radar prior
        if self.with_radar_prior:
            self.cross_attn_prior = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
            self.cross_attn_prior_dropout = nn.Dropout(dropout)
            self.cross_attn_prior_norm = nn.LayerNorm(d_model)

        # cross attention with bev feature
        if self.stage == 'float':
            self.cross_attn_bev = MSDeformAttn(
                d_model,
                num_heads=n_heads,
                num_levels=n_levels,
                num_points=n_points,
                batch_first=True
            )
        else:
            self.cross_attn_bev = HorizonMSDeformAttn(
                d_model,
                num_levels=n_levels,
                num_heads=n_heads,
                num_points=n_points,
                batch_first=True,
                grid_align_num=grid_align_num,
                feats_size=feats_size
            )
        self.cross_attn_bev_dropout = nn.Dropout(dropout)
        self.cross_attn_bev_norm = nn.LayerNorm(d_model)

        # ffn
        self.ffn_linear1 = nn.Linear(d_model, d_ffn)
        self.ffn_activation = _get_activation_fn(activation)
        self.ffn_dropout1 = nn.Dropout(dropout)
        self.ffn_linear2 = nn.Linear(d_ffn, d_model)
        self.ffn_dropout2 = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        tgt2 = self.ffn_linear2(self.ffn_dropout1(self.ffn_activation(self.ffn_linear1(tgt))))
        tgt = tgt + self.ffn_dropout2(tgt2)
        tgt = self.ffn_norm(tgt)
        return tgt

    def forward(self, tgt, query_pos, reference_points, src, src_spatial_shapes,
                key_padding_mask=None, radar_prior_query=None, radar_prior_mask=None, weight=None):
        # self attention
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt_self_attn = self.self_attn(q.transpose(0, 1), k.transpose(0, 1), tgt.transpose(0, 1),
                                       key_padding_mask=key_padding_mask)[0].transpose(0, 1)
        tgt = tgt + self.self_attn_dropout(tgt_self_attn)
        tgt = self.self_attn_norm(tgt)

        # cross attention with radar prior
        if self.with_radar_prior:
            q = self.with_pos_embed(tgt, query_pos)
            k = v = radar_prior_query
            cross_attn_prior_output = self.cross_attn_prior(
                q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
                key_padding_mask=radar_prior_mask
            )[0].transpose(0, 1)
            tgt_cross_attn_prior = cross_attn_prior_output * weight
            tgt = tgt + self.cross_attn_prior_dropout(tgt_cross_attn_prior)
            tgt = self.cross_attn_prior_norm(tgt)

        # cross attention with bev feature
        if self.stage != 'float':
            assert self.cross_attn_bev.feats_size == [[y, x] for x, y in src_spatial_shapes.tolist()]
        tgt_cross_attn_bev = self.cross_attn_bev(
            self.with_pos_embed(tgt, query_pos),
            value=src,
            reference_points=reference_points,
            spatial_shapes=src_spatial_shapes
        )
        tgt = tgt + self.cross_attn_bev_dropout(tgt_cross_attn_bev)
        tgt = self.cross_attn_bev_norm(tgt)

        # ffn
        tgt = self.forward_ffn(tgt)
        return tgt


class DeformableTransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.identity = nn.Identity()

    def forward(self, tgt, reference_points_unnormalized, src, src_spatial_shapes, query_pos,
                key_padding_mask=None, reg_branch=None,
                radar_prior_query=None, radar_prior_mask=None, weight=None):
        output = tgt
        intermediate = []
        intermediate_reference_points_unnormalized = []
        for lid, layer in enumerate(self.layers):
            reference_points = reference_points_unnormalized.sigmoid()
            reference_points_input = reference_points[:, :, None, :]  # bs,nq,2 --> bs,nq,1,2
            output = layer(output, query_pos, reference_points_input, src, src_spatial_shapes,
                           key_padding_mask=key_padding_mask,
                           radar_prior_query=radar_prior_query,
                           radar_prior_mask=radar_prior_mask,
                           weight=weight)
            if reg_branch is not None:  # refine
                reg_branch_output = reg_branch[lid](output)
                # identity: to prevent the fusion of the two layers in QAT
                reg_branch_output = self.identity(reg_branch_output)
                reference_points_unnormalized = self.identity(reference_points_unnormalized)
                new_reference_points_unnormalized = reg_branch_output + reference_points_unnormalized
                reference_points_unnormalized = new_reference_points_unnormalized.detach()
            else:
                raise ValueError('reg_branch==None is not supported')

            intermediate.append(output)
            intermediate_reference_points_unnormalized.append(reference_points_unnormalized)

        return intermediate, intermediate_reference_points_unnormalized
