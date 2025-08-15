import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from horizon_plugin_pytorch.quantization import QuantStub


class MotionAlignment(nn.Module):
    def __init__(self, grid_conf, mode='bilinear'):
        super().__init__()

        self.mode = mode
        ego_to_image = gen_ego_to_image(grid_conf['xbound'], grid_conf['ybound'], grid_conf['zbound'])
        image_to_ego = torch.inverse(ego_to_image)
        self.grid_quant = QuantStub()
        self.register_buffer("ego_to_image", ego_to_image)
        self.register_buffer("image_to_ego", image_to_ego)
        self.quant_W = QuantStub()
        self.quant_H = QuantStub()

    def forward(self, x, ego0_to_world, ego1_to_world, offset=None):
        world_to_ego0 = torch.inverse(ego0_to_world)
        ego1_to_ego0 = world_to_ego0 @ ego1_to_world

        ego1_to_ego0 = ego1_to_ego0[:, [0, 1, 3], :][:, :, [0, 1, 3]]
        trans_matrix = self.ego_to_image @ ego1_to_ego0 @ self.image_to_ego
        trans_matrix = trans_matrix[:, :2, :]
        grid = F.affine_grid(trans_matrix, size=x.shape, align_corners=False)
        grid = self.grid_quant(grid.float())
        if offset is not None:
            _, _, H, W = offset.shape
            norm_offset = torch.stack([
                            offset[:, 0] / self.quant_W(torch.tensor([W], dtype=torch.float32, device=offset.device)),
                            offset[:, 1] / self.quant_H(torch.tensor([H], dtype=torch.float32, device=offset.device))
                            ], dim=-1)
            grid = grid + norm_offset
        warped_x = F.grid_sample(x, grid, mode=self.mode, padding_mode='zeros',
                                 align_corners=False)
        return warped_x

    def onnx_export(self, x, world_to_ego0=None, ego1_to_world=None, grid=None, offset=None):
        if grid is None:
            ego1_to_ego0 = world_to_ego0 @ ego1_to_world
            trans_matrix = self.ego_to_image @ ego1_to_ego0 @ self.image_to_ego
            trans_matrix = trans_matrix[:2, :]
            size = x.shape
            grid_x, grid_y = torch.meshgrid(torch.linspace(-1 + 1.0 / size[2], 1 - 1.0 / size[2], size[2]),
                                            torch.linspace(-1 + 1.0 / size[3], 1 - 1.0 / size[3], size[3]))
            grid = torch.stack((grid_y, grid_x, torch.ones_like(grid_x)), dim=-1).unsqueeze(0)
            grid = torch.matmul(grid, trans_matrix.T)
            if offset is not None:
                _, _, H, W = offset.shape
                norm_offset = torch.stack([
                                offset[:, 0] / self.quant_W(torch.tensor(W, dtype=torch.float32).to(offset.device)),
                                offset[:, 1] / self.quant_H(torch.tensor(H, dtype=torch.float32).to(offset.device))
                            ], dim=-1) 
                grid = grid + norm_offset
            warped_x = F.grid_sample(x, grid.float(), mode=self.mode, padding_mode='zeros',
                                     align_corners=False)
        else:
            grid = self.grid_quant(grid.float())
            if offset is not None:
                _, _, H, W = offset.shape
                norm_offset = torch.stack([
                                offset[:, 0] / self.quant_W(torch.tensor(W, dtype=torch.float32).to(offset.device)),
                                offset[:, 1] / self.quant_H(torch.tensor(H, dtype=torch.float32).to(offset.device))
                            ], dim=-1) 
                grid = grid + norm_offset
            warped_x = F.grid_sample(x, grid, mode=self.mode, padding_mode='zeros',
                                     align_corners=False)
        return warped_x


def gen_ego_to_image(xbound, ybound, zbound, reverse=True):
    dx = torch.Tensor([row[2] for row in [xbound, ybound, zbound]])
    bx = torch.Tensor([row[0] + row[2] / 2.0 for row in [xbound, ybound, zbound]])
    nx = torch.Tensor([(row[1] - row[0]) / row[2] for row in [xbound, ybound, zbound]])
    dx, bx, nx = dx.numpy(), bx.numpy(), nx.numpy()

    if reverse:
        ego_to_index = np.array(
            [[0.0, -1.0 / dx[1], nx[1] - 1 + bx[1] / dx[1]],
             [-1.0 / dx[0], 0.0, nx[0] - 1 + bx[0] / dx[0]],
             [0.0, 0.0, 1.0]]
        )
    else:
        ego_to_index = np.array(
            [[0.0, 1.0 / dx[1], -bx[1] / dx[1]],
             [1.0 / dx[0], 0.0, -bx[0] / dx[0]],
             [0.0, 0.0, 1.0]]
        )

    index_to_image = np.array(
        [[2.0 / nx[1], 0.0, 1.0 / nx[1] - 1],
         [0.0, 2.0 / nx[0], 1.0 / nx[0] - 1],
         [0.0, 0.0, 1.0]]
    )
    ego_to_image = index_to_image @ ego_to_index
    ego_to_image = ego_to_image.astype(np.float32)
    return torch.from_numpy(ego_to_image)
