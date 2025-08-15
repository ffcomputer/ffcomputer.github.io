import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu/glu, not {activation}.")


def position_embedding(x, temperature=10000, normalize=True):
    scale = 2 * math.pi
    b, c, h, w = x.shape
    num_pos_feats = c // 2
    ones = torch.ones(size=(b, h, w), device=x.device)
    y_embed = ones.cumsum(1, dtype=torch.float32)
    x_embed = ones.cumsum(2, dtype=torch.float32)

    if normalize:
        eps = 1e-6
        y_embed = y_embed / (y_embed[:, -1:, :] + eps) * scale
        x_embed = x_embed / (x_embed[:, :, -1:] + eps) * scale

    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=x.device)
    dim_t = temperature ** (2 * (dim_t // 2) / num_pos_feats)  # length=num_pos_feats

    pos_x = x_embed[:, :, :, None] / dim_t  # b,h,w,num_pos_feats
    pos_y = y_embed[:, :, :, None] / dim_t  # b,h,w,num_pos_feats

    pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
    pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
    pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
    return pos


def xavier_init(module, gain=1.0, bias=0.0, distribution='normal'):
    assert distribution in ['uniform', 'normal']
    if hasattr(module, 'weight') and module.weight is not None:
        if distribution == 'uniform':
            nn.init.xavier_uniform_(module.weight, gain=gain)
        else:
            nn.init.xavier_normal_(module.weight, gain=gain)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def bias_init_with_prob(prior_prob: float) -> float:
    """initialize conv/fc bias value according to a given probability value."""
    bias_init = float(-np.log((1 - prior_prob) / prior_prob))
    return bias_init


def bilinear_kernel(n_channels, kernel_size):
    """
    Create a bilinear kernel for use in a ConvTranspose2d layer for upsampling.
    This is used to initialize the weights.
    """
    # Create a 2D bilinear kernel
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    grid = torch.meshgrid(torch.arange(kernel_size), torch.arange(kernel_size))
    filter = (1 - abs(grid[0] - center) / factor) * \
             (1 - abs(grid[1] - center) / factor)

    weight = torch.zeros((n_channels, n_channels, kernel_size, kernel_size))
    for i in range(n_channels):
        weight[i, i] = filter

    return weight


def initialize_conv_transpose2d_with_bilinear(module):
    """
    Initialize the given ConvTranspose2d layer with bilinear interpolation weights.
    """
    # Calculating the kernel size depending on the layer's properties
    kernel_size = module.kernel_size[0]
    in_channels = module.in_channels
    out_channels = module.out_channels
    if in_channels == out_channels:
        # Create the bilinear kernel
        weight = bilinear_kernel(in_channels, kernel_size)
        # Manually set the ConvTranspose2d layer's weight
        module.weight.data.copy_(weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)


def constant_init(module, val, bias=0):
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, bias)
