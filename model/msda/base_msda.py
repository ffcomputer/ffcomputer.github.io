import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from util.transformer_util import xavier_init, constant_init
from horizon_plugin_pytorch.quantization import QuantStub
from horizon_plugin_pytorch.nn.quantized import FloatFunctional as FF


class MultiScaleDeformableAttentionBase(nn.Module):
    """The basic class for MultiScaleDeformableAttention.

    Args:
        embed_dims: The embedding dimension of Attention.
        num_heads: Parallel attention heads.
        num_levels: The num of featuremap.
        num_points: The num points for each head sample.
        grid_align_num: The align num for grid, align the grid shape of \
            gridsample operator to \
            [bs * numhead, -1, grid_align_num * numpoints, 2].
        feats_size: The Size of featmaps.
    """

    def __init__(self, embed_dims, num_heads, num_levels, num_points, grid_align_num, feats_size, num_views):
        super().__init__()

        if embed_dims % num_heads != 0:
            raise ValueError(
                f"embed_dims must be divisible by num_heads, "
                f"but got {embed_dims} and {num_heads}"
            )

        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_points = num_points

        self.sampling_offsets = nn.Linear(
            embed_dims, num_heads * num_levels * num_points * 2
        )
        self.attention_weights = nn.Linear(
            embed_dims, num_heads * num_levels * num_points
        )
        self.softmax = torch.nn.Softmax(dim=-1)

        self.quant_shape = QuantStub()
        self.norm_offset = FF()
        self.add_offset = FF()
        self.add1 = FF()
        self.mul1 = FF()
        self.stack_sampling = FF()
        self.num_views = num_views
        if self.num_levels == 1:
            self.mul_attention = FF()
        else:
            for i in range(self.num_levels):
                self.add_module(f"mul_attention{i}", FF())

        self.grid_align_num = grid_align_num
        self.reduce_sum = nn.Linear(
            self.grid_align_num * self.num_points * self.num_levels,
            self.grid_align_num,
            bias=False
        )
        self.deploy = False
        self.feats_size = feats_size

    def init_weights(self):
        constant_init(self.sampling_offsets, 0.0)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (
                2.0 * math.pi / self.num_heads
        )
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (
            (grid_init / grid_init.abs().max(-1, keepdim=True)[0])
            .view(self.num_heads, 1, 1, 2)
            .repeat(1, self.num_levels, self.num_points, 1)
        )
        for i in range(self.num_points):
            grid_init[:, :, i, :] *= i + 1

        self.sampling_offsets.bias.data = grid_init.view(-1)
        constant_init(self.attention_weights, val=0.0, bias=0.0)

        # init reduce_sum weight
        reduce_sum_weight = torch.zeros(
            self.reduce_sum.weight.size(), dtype=self.reduce_sum.weight.dtype
        )
        for i in range(self.grid_align_num):
            for j in range(self.num_levels):
                for k in range(self.num_points):
                    index = (
                            j * self.grid_align_num * self.num_points
                            + i * self.num_points
                            + k
                    )
                    reduce_sum_weight[i, index] = 1

        self.reduce_sum.weight = torch.nn.Parameter(
            reduce_sum_weight, requires_grad=False
        )

    def get_sampling_locations(self, reference_points, spatial_shapes, sampling_offsets):
        bs, num = reference_points.shape[:2]
        if not self.deploy:
            reference_points = reference_points.repeat(
                1, 1, self.num_heads, self.num_points
            ).reshape(
                bs, num, self.num_heads, self.num_levels * self.num_points * 2
            )
            offset_normalizer = self.quant_shape(
                (1 / spatial_shapes).repeat(1, self.num_points)
            ).flatten()
            sampling_offsets_tmp = self.norm_offset.mul(
                sampling_offsets, offset_normalizer[None, None, None, :]
            )
            sampling_locations = self.add_offset.add(
                reference_points, sampling_offsets_tmp
            )
            sampling_locations = self.add1.add_scalar(
                self.mul1.mul_scalar(sampling_locations, 2), -1
            )
        else:
            reference_points = self.add1.add_scalar(
                self.mul1.mul_scalar(reference_points, 2), -1
            )
            reference_points = reference_points.repeat(
                1, 1, self.num_heads, self.num_points
            ).reshape(
                bs, num, self.num_heads, self.num_levels * self.num_points * 2
            )
            sampling_locations = self.add_offset.add(
                reference_points, sampling_offsets
            )
        return sampling_locations

    def get_sampling_offsets(self, query):
        bs, num_query = query.shape[:2]
        sampling_offsets = self.sampling_offsets(query).view(
            bs,
            num_query,
            self.num_heads,
            self.num_levels * self.num_points * 2
        )
        return sampling_offsets

    def get_attention_weights(self, query):
        bs, num_query = query.shape[:2]
        attention_weights = self.attention_weights(query).view(
            bs, num_query, self.num_heads, self.num_points * self.num_levels
        )
        attention_weights = self.softmax(attention_weights)
        attention_weights = (
            attention_weights.view(
                bs,
                -1,
                self.grid_align_num,
                self.num_heads,
                self.num_levels,
                self.num_points
            )
            .permute(0, 3, 1, 4, 2, 5)
            .flatten(-3)
            .flatten(0, 1)
            .unsqueeze(1)
        )
        return attention_weights

    def multi_scale_deformable_attn_pytorch(self, value, value_spatial_shapes,
                                            sampling_locations, attention_weights):
        bs, _, num_heads, embed_dims = value.shape
        _, num_queries, num_heads, _ = sampling_locations.shape

        value_list = value.split(
            [int(H_ * W_) for W_, H_ in value_spatial_shapes], dim=1
        )
        sampling_grids = torch.split(
            sampling_locations, self.num_points * 2, dim=-1
        )
        view_num = len(value_list)
        if self.num_levels > 1:
            height_num = len(sampling_grids) // view_num
            sampling_value_list = [0] * len(sampling_grids)
            for level, (W_, H_) in enumerate(value_spatial_shapes):
                value_l_ = (
                    value_list[level]
                    .flatten(2)
                    .transpose(1, 2)
                    .reshape(
                        bs * num_heads, embed_dims, int(H_.item()), int(W_.item())
                    )
                )
                for height_idx in range(height_num):
                    sampling_grid_l_ = (
                        sampling_grids[height_idx * view_num + level].transpose(1, 2).flatten(0, 1)
                    )
                    sampling_grid_l_ = sampling_grid_l_.reshape(
                        bs * self.num_heads,
                        -1,
                        self.grid_align_num * self.num_points,
                        2
                    )
                    sampling_value_l_ = F.grid_sample(
                        value_l_,
                        sampling_grid_l_,
                        mode="bilinear",
                        padding_mode="zeros",
                        align_corners=False
                    )
                    sampling_value_list[height_idx * view_num + level] = sampling_value_l_
            num_dim = sampling_value_list[0].shape[-1]
            attention_weights_list = torch.split(attention_weights, num_dim, dim=-1)
            output = self.mul_attention0.mul(
                sampling_value_list[0], attention_weights_list[0]
            )
            for idx, one_sampling_value in enumerate(sampling_value_list[1:]):
                one_attention_weights = attention_weights_list[idx+1]
                output += getattr(self, f"mul_attention{idx+1}").mul(
                    one_sampling_value, one_attention_weights
                )
        else:
            sampling_value_list = []
            for level, (W_, H_) in enumerate(value_spatial_shapes):
                value_l_ = (
                    value_list[level]
                    .flatten(2)
                    .transpose(1, 2)
                    .reshape(
                        bs * num_heads, embed_dims, int(H_.item()), int(W_.item())
                    )
                )
                sampling_grid_l_ = (
                    sampling_grids[level].transpose(1, 2).flatten(0, 1)
                )
                sampling_grid_l_ = sampling_grid_l_.reshape(
                    bs * self.num_heads,
                    -1,
                    self.grid_align_num * self.num_points,
                    2
                )
                sampling_value_l_ = F.grid_sample(
                    value_l_,
                    sampling_grid_l_,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False
                )
                sampling_value_list.append(sampling_value_l_)

            sampling_value_list_outs = self.stack_sampling.cat(
                sampling_value_list, dim=-1
            )

            sampling_value_list_outs = self.mul_attention.mul(
                sampling_value_list_outs, attention_weights
            )

            output = self.reduce_sum(sampling_value_list_outs)
        output = output.view(bs, num_heads * embed_dims, num_queries)
        return output

    def forward(self, query, value, reference_points, spatial_shapes, **kwargs):
        sampling_offsets = self.get_sampling_offsets(query)
        sampling_locations = self.get_sampling_locations(
            reference_points, spatial_shapes, sampling_offsets
        )
        attention_weights = self.get_attention_weights(query)
        output = self.multi_scale_deformable_attn_pytorch(
            value, spatial_shapes[:self.num_views, :], sampling_locations, attention_weights
        )
        return output

    def fix_weight_qscale(self):
        self.reduce_sum.weight_fake_quant.disable_observer()
        weight_scale_reduce_sum = torch.ones(
            self.reduce_sum.weight.shape[0],
            device=self.reduce_sum.weight.device,
        )
        weight_scale_reduce_sum[...] = 1.0 / 128.0
        self.reduce_sum.weight_fake_quant.set_qparams(weight_scale_reduce_sum)

    def switch_to_deploy(self):
        old_offset_weight = self.sampling_offsets.weight.data.clone()
        old_offset_bias = self.sampling_offsets.bias.data.clone()

        old_offset_weight = old_offset_weight.reshape(
            self.num_heads, self.num_levels, self.num_points, 2, -1
        )
        old_offset_bias = old_offset_bias.reshape(
            self.num_heads, self.num_levels, self.num_points, 2
        )
        for idx, feat_size in enumerate(self.feats_size):
            w, h = feat_size
            old_offset_weight[:, idx, :, 0, :] = (
                    old_offset_weight[:, idx, :, 0, :] * 2 / w
            )
            old_offset_weight[:, idx, :, 1, :] = (
                    old_offset_weight[:, idx, :, 1, :] * 2 / h
            )
            old_offset_bias[:, idx, :, 0] = (
                    old_offset_bias[:, idx, :, 0] * 2 / w
            )
            old_offset_bias[:, idx, :, 1] = (
                    old_offset_bias[:, idx, :, 1] * 2 / h
            )
        new_offset_weight = old_offset_weight.flatten(0, -2)
        new_offset_bias = old_offset_bias
        self.sampling_offsets.weight.data = new_offset_weight
        self.sampling_offsets.bias.data = new_offset_bias.flatten()
        self.deploy = True


class HorizonMultiScaleDeformableAttention(MultiScaleDeformableAttentionBase):
    """The basic structure of HorizonMultiScaleDeformableAttention.

    Args:
        embed_dims: The embedding dimension of Attention.
        num_heads: Parallel attention heads.
        num_levels: The num of featuremap.
        num_points: The num points for each head sample.
        dropout: Probability of an element to be zeroed.
        batch_first: Wheather the first dim is batch.
        grid_align_num: The align num for grid, align the grid shape of \
            gridsample operator to \
            [bs * numhead, -1, grid_align_num * numpoints, 2].
        feats_size: The Size of featmaps.
    """

    def __init__(self, embed_dims, num_heads, num_levels, num_points,
                 batch_first, grid_align_num, feats_size=((128, 128),), num_views=1):
        super().__init__(
            embed_dims=embed_dims,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=num_points,
            grid_align_num=grid_align_num,
            feats_size=feats_size,
            num_views=num_views
        )
        self.batch_first = batch_first
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.add_pos = FF()
        self.add_res = FF()
        self.init_weights()

    def init_weights(self):
        super().init_weights()
        xavier_init(self.value_proj, distribution="uniform", bias=0.0)
        xavier_init(self.output_proj, distribution="uniform", bias=0.0)

    def forward(self, query, value, reference_points, spatial_shapes,
                query_pos=None, **kwargs):
        spatial_shapes = copy.deepcopy(spatial_shapes)
        spatial_shapes[:, [0, 1]] = spatial_shapes[:, [1, 0]]
        if query_pos is not None:
            query = self.add_pos.add(query, query_pos)

        if not self.batch_first:
            # change to (bs, num_query, embed_dims)
            query = query.permute(1, 0, 2)
            value = value.permute(1, 0, 2)

        bs, num_value, _ = value.shape
        value = self.value_proj(value)
        value = value.reshape(bs, num_value, self.num_heads, -1)

        output = (
            super()
            .forward(query, value, reference_points, spatial_shapes, **kwargs)
            .transpose(1, 2)
            .contiguous()
        )
        output = self.output_proj(output)
        if not self.batch_first:
            output = output.permute(1, 0, 2)
        return output
