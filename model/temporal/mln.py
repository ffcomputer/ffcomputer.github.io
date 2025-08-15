import torch
from torch import nn
from horizon_plugin_pytorch.quantization import QuantStub


class MLN(nn.Module):
    """
    Args:
        c_dim (int): dimension of latent code c
        f_dim (int): feature dimension
        size (list(int)): feature size
    """

    def __init__(self, c_dim, f_dim, size, encode_func):
        super().__init__()
        self.c_dim = c_dim
        self.f_dim = f_dim
        self.encode_func = encode_func

        self.proj = nn.Conv2d(
            in_channels=f_dim,
            out_channels=f_dim,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True
        )
        self.reduce = nn.Sequential(
            nn.Linear(c_dim, f_dim),
            nn.ReLU(),
        )
        self.ln = nn.LayerNorm([f_dim, size[0], size[1]], elementwise_affine=False)
        self.gamma = nn.Linear(f_dim, f_dim)
        self.beta = nn.Linear(f_dim, f_dim)
        self.init_weights()
        self.quant = QuantStub()

    def init_weights(self):
        nn.init.kaiming_normal_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.constant_(self.proj.bias, 0)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)
        nn.init.ones_(self.gamma.bias)
        nn.init.zeros_(self.beta.bias)

    def forward(self, x, ego0_to_world, ego1_to_world):
        x = self.proj(x)
        world_to_ego1 = torch.inverse(ego1_to_world)
        ego0_to_ego1 = world_to_ego1 @ ego0_to_world
        ego0_to_ego1 = ego0_to_ego1[:, :3, :].flatten(1)
        ego0_to_ego1 = self.quant(ego0_to_ego1)
        if self.encode_func is not None:
            ego0_to_ego1 = self.encode_func(ego0_to_ego1)
        ego0_to_ego1 = self.reduce(ego0_to_ego1)
        gamma = self.gamma(ego0_to_ego1)
        beta = self.beta(ego0_to_ego1)
        x = self.ln(x)
        out = gamma[..., None, None] * x + beta[..., None, None]
        return out

    def onnx_export(self, x, ego0_to_world=None, world_to_ego1=None, ego0_to_ego1=None):
        x = self.proj(x)
        if ego0_to_ego1 is None:
            assert ego0_to_world is None
            assert world_to_ego1 is None
            ego0_to_ego1 = world_to_ego1 @ ego0_to_world
            ego0_to_ego1 = ego0_to_ego1[:3, :].reshape(-1, 12)
        ego0_to_ego1 = self.quant(ego0_to_ego1)
        if self.encode_func is not None:
            ego0_to_ego1 = self.encode_func(ego0_to_ego1)
        ego0_to_ego1 = self.reduce(ego0_to_ego1)
        gamma = self.gamma(ego0_to_ego1)
        beta = self.beta(ego0_to_ego1)
        x = self.ln(x)
        out = gamma[..., None, None] * x + beta[..., None, None]
        return out
