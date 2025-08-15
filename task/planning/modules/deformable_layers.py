import copy
from torch import nn
from horizon_plugin_pytorch.nn import MultiScaleDeformableAttention as MSDeformAttn
from model.msda.base_msda import (
    HorizonMultiScaleDeformableAttention as HorizonMSDeformAttn,
)
from util.transformer_util import _get_activation_fn, _get_clones


class DeformableTransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        feats_size,
        d_model=256,
        d_ffn=1024,
        dropout=0.1,
        activation="relu",
        n_levels=4,
        n_heads=8,
        n_points=4,
        num_pts_per_query=60,
        stage="float",
        grid_align_num=60,
    ):
        super().__init__()
        self.stage = stage
        self.output_proj_down = True
        # self attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # cross attention
        if self.stage == "float":
            self.cross_attn = MSDeformAttn(
                d_model, n_heads, n_levels, n_points, batch_first=True
            )
        else:
            self.cross_attn = HorizonMSDeformAttn(
                d_model,
                num_levels=n_levels,
                num_heads=n_heads,
                num_points=n_points,
                batch_first=True,
                grid_align_num=grid_align_num,
                feats_size=feats_size,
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
                nn.Linear(
                    d_model * num_pts_per_query, d_model * num_pts_per_query // 2
                ),
                nn.ReLU(),
                nn.Linear(d_model * num_pts_per_query // 2, d_model),
                nn.ReLU(),
                nn.Linear(d_model, d_model),
            )

        # AdaLN
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(d_model, 6 * d_model, bias=True)
        )

        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model)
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

    def forward(
        self,
        tgt,
        query_pos,
        reference_points,
        src,
        cond,
        src_spatial_shapes,
        level_start_index,
        key_padding_mask,
    ):
        bs, n_queries, d_model = tgt.shape  # bs,n,256

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(cond).chunk(6, dim=-1)
        )
        if not self.deploy:
            tgt2 = modulate(self.norm1(tgt), shift_msa, scale_msa)
        else:
            tgt2 = modulate(self.norm11(tgt), shift_msa, scale_msa)

        # self attention
        q = k = tgt2
        tgt2 = (
            self.self_attn(
                q.transpose(0, 1),
                k.transpose(0, 1),
                tgt.transpose(0, 1),
                key_padding_mask=key_padding_mask,
            )[0].transpose(0, 1)
            * gate_msa
        )
        tgt = tgt + self.dropout1(tgt2)

        if not self.deploy:
            tgt = self.norm1(tgt)
        else:
            tgt = self.norm12(tgt)

        # cross attention
        if self.stage != "float":
            assert self.cross_attn.feats_size == [
                [y, x] for x, y in src_spatial_shapes.tolist()
            ]

        tgt2 = self.cross_attn(
            self.with_pos_embed(tgt.unsqueeze(2), query_pos).flatten(1, 2),
            reference_points=reference_points,
            value=src,
            spatial_shapes=src_spatial_shapes,
        )
        tgt2 = tgt2.view(bs, n_queries, -1)  # bs, n, d_model*m
        tgt2 = self.output_proj(tgt2)
        tgt2 = tgt2 + gate_msa * tgt2

        tgt = tgt + self.dropout2(tgt2)
        if not self.deploy:
            tgt = self.norm2(tgt)
            tgt = tgt + gate_mlp * self.mlp(
                modulate(self.norm2(tgt), shift_mlp, scale_mlp)
            )
        else:
            tgt = self.norm21(tgt)
            tgt = tgt + gate_mlp * self.mlp(
                modulate(self.norm22(tgt), shift_mlp, scale_mlp)
            )

        # ffn
        tgt = self.forward_ffn(tgt)
        return tgt


class DeformableTransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.return_intermediate = return_intermediate

    def forward(
        self,
        tgt,
        reference_points_unnormalized,
        src,
        cond,
        src_spatial_shapes,
        src_level_start_index,
        query_pos,
        key_padding_mask=None,
    ):
        output = tgt
        intermediate = []
        intermediate_reference_points = []
        bs = reference_points_unnormalized.shape[0]
        for lid, layer in enumerate(self.layers):
            reference_points = reference_points_unnormalized.sigmoid()
            ref_shape = reference_points.shape  # bs,n,m,2
            assert ref_shape[-1] == 2
            reference_points_reshape = reference_points.view(bs, -1, 2)  # bs,n*m,2
            reference_points_input = reference_points_reshape.unsqueeze(2)
            output = layer(
                output,
                query_pos,
                reference_points_input,
                src,
                cond,
                src_spatial_shapes,
                src_level_start_index,
                key_padding_mask=key_padding_mask,
            )

            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)
        if self.return_intermediate:
            return intermediate, intermediate_reference_points
        else:
            return [output], [reference_points]


def modulate(x, shift, scale):
    return x * (1 + scale) + shift
