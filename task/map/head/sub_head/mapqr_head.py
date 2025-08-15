from collections import OrderedDict
import torch
from torch import nn
import copy
from pytorch_lightning.utilities import rank_zero_info
from task.base.base_head import BaseHead
from task.base.util.head_util import RegLayer, img_to_vcs
from util.transformer_util import bias_init_with_prob, xavier_init
from util.transformer_util import _get_activation_fn
from util.transformer_util import _get_clones
from util.transformer_util import inverse_sigmoid
from task.map.head.builder import MAPHEAD
from torch.quantization import DeQuantStub
from horizon_plugin_pytorch.quantization import QuantStub
from horizon_plugin_pytorch.nn import MultiScaleDeformableAttention as MSDeformAttn
from model.msda.base_msda import HorizonMultiScaleDeformableAttention as HorizonMSDeformAttn


@MAPHEAD.register()
class MapQRHead(BaseHead):
    def __init__(self, vcs_range, attributes, config):
        super().__init__(vcs_range, attributes, config)

        self.vcs_range = vcs_range
        head_config = config['Task']['map']['head']
        quant_input = head_config.get('quant_input', False)
        self.quant = QuantStub() if quant_input else None
        in_c = head_config['in_c']
        self.d_model = head_config['d_model']
        assert in_c == self.d_model
        nhead = head_config['nhead']
        dim_feedforward = head_config['dim_feedforward']
        dropout = head_config['dropout']
        dec_n_points = head_config['dec_n_points']
        activation = head_config['activation']
        num_decoder_layers = head_config['num_decoder_layers']
        grid_align_num = head_config['grid_align_num']
        feats_size = head_config.get('feats_size', [[280, 340], ])
        self.stage = config['Global']['stage']

        self.num_polyline = head_config['num_polyline']
        self.num_polyline_prior = 0
        self.num_pts_per_polyline = head_config['num_pts_per_polyline']
        assert len(self.num_pts_per_polyline) == num_decoder_layers

        self.with_map_prior = head_config['with_map_prior']
        if self.with_map_prior:
            self.num_polyline_prior = head_config['num_prior_polyline']
            assert self.num_polyline_prior > 0
            map_prior_dim = head_config['map_prior_dim']
            self.map_prior_encoder = nn.Linear(map_prior_dim, self.d_model)
            self.quant_map_prior = QuantStub()
            self.weight_quant = QuantStub()

        num_feature_levels = 1
        decoder_layers = []
        for num_pts_per_polyline_layer in self.num_pts_per_polyline:
            decoder_layer = MapQRDecoderLayer(feats_size, self.d_model, dim_feedforward,
                                              dropout, activation,
                                              num_feature_levels, nhead,
                                              dec_n_points, num_pts_per_polyline_layer,
                                              self.stage, self.with_map_prior,
                                              grid_align_num=grid_align_num)
            decoder_layers.append(decoder_layer)
        decoder_layers = nn.ModuleList(decoder_layers)

        self.decoder = MapQRDecoder(decoder_layers, num_decoder_layers, self.num_pts_per_polyline)
        self.reference_points = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 2 * self.num_pts_per_polyline[0])
        )

        self.instance_embedding = nn.Embedding(self.num_polyline, self.d_model * 2)
        self.analysis_calib = False

        num_fc = head_config['num_fc']
        output_channels = head_config['out_c']

        # init cls branches
        cls_branch = []
        for _ in range(num_fc):
            cls_branch.append(nn.Linear(self.d_model, self.d_model))
            cls_branch.append(nn.LayerNorm(self.d_model))
            cls_branch.append(nn.ReLU(inplace=True))
        cls_branch.append(nn.Linear(self.d_model, output_channels[0]))
        cls_branch = nn.Sequential(*cls_branch)
        self.cls_branches = nn.ModuleList(
            [copy.deepcopy(cls_branch) for _ in range(num_decoder_layers)])

        # init pts and attr branches
        self.attributes = list(attributes.keys())
        attr_output_channels_dict = OrderedDict(zip(self.attributes[2:], output_channels[2:]))
        self.pts_branches = []
        self.attr_branches = []
        for lid in range(num_decoder_layers):
            pts_branch = []
            for _ in range(num_fc):
                pts_branch.append(nn.Linear(self.d_model, self.d_model))
                pts_branch.append(nn.LayerNorm(self.d_model))
                pts_branch.append(nn.ReLU(inplace=True))
            pts_branch.append(nn.Linear(self.d_model, output_channels[1] * self.num_pts_per_polyline[lid]))
            pts_branch = nn.Sequential(*pts_branch)
            self.pts_branches.append(pts_branch)

            # init attr branches
            attr_branch = RegLayer(self.d_model, num_fc, attr_output_channels_dict,
                                   num_reg=self.num_pts_per_polyline[lid])
            self.attr_branches.append(attr_branch)

        self.pts_branches = nn.ModuleList(self.pts_branches)
        self.attr_branches = nn.ModuleList(self.attr_branches)

        self.pos_constraint = 'pos_constraint_param' in config['Task']['map']['attribute']['MapPts']
        if self.pos_constraint:
            self.lin_feat_to_pos = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.d_model),
            )

        self.init_weights()
        self.instance_embed_quant = QuantStub()
        self.deploy = False
        for i in range(num_decoder_layers):
            self.add_module(f"reference_out_dequant{i}", DeQuantStub())
            self.add_module(f"pts_out_dequant{i}", DeQuantStub())
            self.add_module(f"cls_out_dequant{i}", DeQuantStub())
            for attr_i in range(len(attr_output_channels_dict)):
                self.add_module(f"attr_out_dequant_{attr_i}_{i}", DeQuantStub())
            self.add_module(f"hs_dequant{i}", DeQuantStub())
        self.softmax = nn.Softmax(dim=-1)

    def set_qat_output(self):
        self.add_module(
            "pts_branches_output", copy.deepcopy(self.pts_branches)
        )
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

        # init last layer bias of cls branches
        bias_init = bias_init_with_prob(0.01)
        for m in self.cls_branches:
            nn.init.constant_(m[-1].bias, bias_init)

        xavier_init(self.reference_points[-1], distribution='uniform', bias=0.)
        self.decoder.init_weights()

    def forward_transformer(self, data_dict, compile_model):
        x = data_dict['bev_feature']
        if self.quant is not None:
            x = self.quant(x)
        bs, c, h, w = x.shape
        spatial_shapes = [(h, w)]
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=x.device)
        memory = x.flatten(2).transpose(1, 2)  # b,c,h,w --> b,c,h*w --> b,h*w,c
        instance_embed = self.instance_embedding.weight.unsqueeze(0).expand(bs, -1, -1)  # bs,n,512
        instance_embed = self.instance_embed_quant(instance_embed)
        query_embed, tgt = torch.split(instance_embed, self.d_model, dim=2)  # bs,n,256
        reference_points_unnormalized = self.reference_points(query_embed)  # bs,n,pts*2

        if self.with_map_prior:
            if compile_model and 'map_prior_mask' in data_dict:
                map_prior = data_dict['map_prior']
                map_prior_mask = data_dict['map_prior_mask']
                map_prior_pts = data_dict['map_prior_pts']
            else:
                map_prior = data_dict['map_prior']
                map_prior_pts = data_dict['map_prior_pts']

                map_prior_mask = torch.all(map_prior == -999, dim=-1)
                map_prior[map_prior_mask] = -1  # for quant friendly
            # inverse sigmoid
            map_prior_pts = inverse_sigmoid(map_prior_pts)
            map_prior = self.quant_map_prior(map_prior)
            map_prior_query = self.map_prior_encoder(map_prior)

            bs, nq, _ = tgt.shape
            reference_points_unnormalized = torch.cat([reference_points_unnormalized, map_prior_pts], dim=1)
            tgt = torch.cat([tgt, map_prior_query], dim=1)
            map_prior_mask = torch.cat(
                [torch.zeros([bs, nq], dtype=torch.bool, device=map_prior_mask.device), map_prior_mask], dim=1)
        else:
            map_prior_mask = None

        # when give reg_branch, the first 2 channels of reg_branch must be MapPts
        hs, inter_references_unnormalized = self.decoder(tgt, reference_points_unnormalized,
                                                         memory, spatial_shapes,
                                                         key_padding_mask=map_prior_mask,
                                                         reg_branch=self.pts_branches)
        return hs, reference_points_unnormalized.view(bs, -1, 2), inter_references_unnormalized

    def forward_branch(self, hs, init_reference_unnomalized, inter_reference_unnormalized, compile_model):
        outputs = []
        for lvl in range(len(hs)):  # hs: 6,bs,nq,256
            if lvl == 0:
                reference_unnomalized = init_reference_unnomalized
            else:
                reference_unnomalized = inter_reference_unnormalized[lvl - 1]
            reference = getattr(self, f"reference_out_dequant{lvl}")(reference_unnomalized)

            bs = hs[lvl].shape[0]
            # cls
            cls_out = self.cls_branches[lvl](hs[lvl])
            cls_out = getattr(self, f"cls_out_dequant{lvl}")(cls_out)
            # pts
            if self.deploy:
                pts_out = getattr(self, "pts_branches_output")[lvl](hs[lvl])
            else:
                pts_out = self.pts_branches[lvl](hs[lvl])
            pts_out = getattr(self, f"pts_out_dequant{lvl}")(pts_out)

            if not (compile_model and not self.analysis_calib):
                pts_out = pts_out.view(bs, -1, 2)
            # attr
            attr_out = self.attr_branches[lvl](hs[lvl])
            attr_out_list = []
            for attr_i in range(len(attr_out)):
                attr_out_list.append(getattr(self, f"attr_out_dequant_{attr_i}_{lvl}")(attr_out[attr_i]))
            num_reg = self.num_pts_per_polyline[lvl]
            if num_reg > 1 and not compile_model:
                attr_out_list = [cur_attr_out.view(cur_attr_out.shape[0], cur_attr_out.shape[1], num_reg, -1) for
                                 cur_attr_out in attr_out_list]
            if compile_model:
                if self.analysis_calib:
                    reference = reference.view(bs, -1, 2)
                    pts_out += reference
                    pts_out = pts_out.sigmoid()
                    pts_out = pts_out.view(bs, self.num_polyline, num_reg, -1)
                    pts_out = img_to_vcs(pts_out, self.vcs_range)
                    analysis_calib_out_list = [reference, cls_out.sigmoid(), pts_out]
                    for attr_i in range(len(attr_out_list)):
                        attr_name = self.attributes[2:][attr_i]
                        cur_attr_out = attr_out_list[attr_i].view(bs, self.num_polyline, num_reg, -1)
                        if attr_name in ['MapExtraArrowYaw', 'MapExtraSlotYaw']:
                            analysis_calib_out_list.append(torch.arctan2(cur_attr_out[..., 0], cur_attr_out[..., 1]))
                        elif attr_name in ['MapExtraCrosswalkWide', 'MapExtraSlotLockPt']:
                            analysis_calib_out_list.append(torch.mean(cur_attr_out[..., 0]))
                        elif attr_name == 'MapExtraVisibility':
                            analysis_calib_out_list.append(cur_attr_out.squeeze(-1).sigmoid())
                        else:
                            analysis_calib_out_list.append(self.softmax(cur_attr_out))
                    outputs.append(analysis_calib_out_list)
                else:
                    out_list = [reference, cls_out, pts_out]
                    out_list.extend(attr_out_list)
                    outputs.append(out_list)
            else:
                reference = reference.view(bs, -1, 2)
                pts_out += reference
                pts_out = pts_out.sigmoid()
                pts_out = pts_out.view(bs, self.num_polyline + self.num_polyline_prior, self.num_pts_per_polyline[lvl],
                                       -1)
                fake_cls_out = torch.zeros(
                    size=(bs, self.num_polyline + self.num_polyline_prior, self.num_pts_per_polyline[lvl] - 1,
                          cls_out.shape[-1]),
                    device=cls_out.device
                )
                cls_out = torch.cat([cls_out[:, :, None, :], fake_cls_out], dim=2)
                attr_outs = torch.cat(attr_out_list, -1)
                y = torch.cat([cls_out, pts_out, attr_outs], dim=-1)  # bs,num_polyline,num_pts,n_attr
                outputs.append(y)
        return outputs

    def forward(self, data_dict, compile_model):
        hs, init_reference_unnormalized, inter_reference_unnormalized = self.forward_transformer(data_dict,
                                                                                                 compile_model)
        if compile_model:
            y = self.forward_branch(hs, init_reference_unnormalized, inter_reference_unnormalized, compile_model)
            return hs, y
        else:
            y = self.forward_branch(hs, init_reference_unnormalized, inter_reference_unnormalized, compile_model)
            extra_dict = {}
            if self.pos_constraint:
                for i in range(len(hs)):
                    hs[i] = getattr(self, f"hs_dequant{i}")(self.lin_feat_to_pos(hs[i]))
                extra_dict = {'query_feat': hs}
            return hs, y, extra_dict


class MapQRDecoderLayer(nn.Module):
    def __init__(self, feats_size, d_model=256, d_ffn=1024,
                 dropout=0.1, activation="relu",
                 n_levels=4, n_heads=8, n_points=4,
                 num_pts_per_polyline=20, stage='float',
                 with_map_prior=False,
                 grid_align_num=8):
        super().__init__()
        self.num_pts_per_polyline = num_pts_per_polyline
        self.with_map_prior = with_map_prior

        # self attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.self_attn_dropout = nn.Dropout(dropout)
        self.self_attn_norm = nn.LayerNorm(d_model)
        self.stage = stage

        # # instance inner attention
        self.inner_self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.inner_self_attn_dropout = nn.Dropout(dropout)
        self.inner_self_attn_norm = nn.LayerNorm(d_model)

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

        # point feature fusion
        self.output_proj = nn.Sequential(
            nn.Linear(d_model * num_pts_per_polyline, d_model * num_pts_per_polyline // 2),
            nn.ReLU(),
            nn.Linear(d_model * num_pts_per_polyline // 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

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
                key_padding_mask=None):
        bs, n_queries, d_model = tgt.shape

        # instance self attention
        q = k = tgt  # mapqr does not use query_pos in self_attn
        tgt_self_attn = self.self_attn(q.transpose(0, 1), k.transpose(0, 1), tgt.transpose(0, 1),
                                       key_padding_mask=key_padding_mask)[0].transpose(0, 1)
        tgt = tgt + self.self_attn_dropout(tgt_self_attn)
        tgt = self.self_attn_norm(tgt)

        if self.stage != 'float':
            self.cross_attn_bev.feats_size = [[y, x] for x, y in src_spatial_shapes.tolist()]

        # instance inner self attention
        assert query_pos is not None
        tgt1 = self.with_pos_embed(tgt.unsqueeze(2), query_pos).flatten(0, 1)
        q = k = tgt1
        tgt_inner_self_attn = self.inner_self_attn(q.transpose(0, 1), k.transpose(0, 1), tgt1.transpose(0, 1),
                                                    key_padding_mask=None)[0].transpose(0, 1)
        tgt1 = tgt1 + self.inner_self_attn_dropout(tgt_inner_self_attn)
        tgt1 = self.inner_self_attn_norm(tgt1)

        # cross attention with bev feature
        tgt2 = self.cross_attn_bev(tgt1.reshape(bs, -1, d_model), value=src,
                                   reference_points=reference_points,
                                   spatial_shapes=src_spatial_shapes)
        tgt2 = tgt2.view(bs, n_queries, -1)
        tgt2 = self.output_proj(tgt2)
        tgt = tgt + self.cross_attn_bev_dropout(tgt2)
        tgt = self.cross_attn_bev_norm(tgt)

        # ffn
        tgt = self.forward_ffn(tgt)
        return tgt


class MapQRDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, num_pts_per_layer):
        super().__init__()
        self.layers = decoder_layer
        self.num_layers = num_layers
        self.num_pts_per_layer = num_pts_per_layer
        anchor_pos_query_proj = nn.Linear(2, 256)
        self.anchor_pos_query_projs = _get_clones(anchor_pos_query_proj, num_layers)
        self.identity = nn.Identity()
        self.quant_linear2_weight = QuantStub()
        self.quant_linear2_bias = QuantStub()

    def init_weights(self):
        for m in self.anchor_pos_query_projs:
            xavier_init(m, distribution='uniform', bias=0.)

    def forward(self, tgt, reference_points_unnormalized, src, src_spatial_shapes,
                key_padding_mask=None, reg_branch=None):
        output = tgt
        intermediate = []
        intermediate_reference_points_unnormalized = []
        bs = reference_points_unnormalized.shape[0]
        for lid, layer in enumerate(self.layers):
            reference_points = reference_points_unnormalized.sigmoid()
            reference_points_reshape = reference_points.view(bs, -1, 2)
            point_query_pos = self.anchor_pos_query_projs[lid](reference_points_reshape).view(
                bs, -1, self.num_pts_per_layer[lid], 256)
            reference_points_input = reference_points_reshape.unsqueeze(2)
            output = layer(output, point_query_pos, reference_points_input, src, src_spatial_shapes,
                           key_padding_mask=key_padding_mask)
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
            intermediate_reference_points_unnormalized.append(reference_points_unnormalized.view(bs, -1, 2))
        return intermediate, intermediate_reference_points_unnormalized
