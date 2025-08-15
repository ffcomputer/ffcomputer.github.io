import torch
import torch.nn.functional as F
import numpy as np
from task.base.util.head_util import vcs_to_img
from task.base.util.head_util import img_to_vcs


class BevRotation:
    def __init__(self,
                 vcs_range,
                 bev_rotation_aug,
                 rotate_prob=0.25,
                 rotate_range=(15, 45)):
        self.vcs_range = vcs_range
        self.bev_rotation_aug = bev_rotation_aug
        self.rotate_prob = rotate_prob
        self.rotate_range = rotate_range

        self.apply_bev_rotation_aug = False
        self.theta = None

    @staticmethod
    def _do_rotation_feature(x, theta):
        # clockwise for positive theta
        N, C, H, W = x.shape
        trans_matrix = torch.tensor([[torch.cos(theta), torch.sin(theta) * H / W, 0],
                                     [-torch.sin(theta) * W / H, torch.cos(theta), 0]],
                                    dtype=torch.float32)
        trans_matrix = trans_matrix.unsqueeze(0).repeat(N, 1, 1).to(x.device)
        grid = F.affine_grid(trans_matrix, size=x.shape, align_corners=False)
        y = F.grid_sample(x, grid.float(), mode='bilinear', padding_mode='zeros',
                          align_corners=False)
        return y

    @staticmethod
    def _do_rotation_pts(x, theta, vcs_range):
        # counterclockwise for positive theta
        center_x = (vcs_range[1] + vcs_range[3]) / 2
        center_y = (vcs_range[0] + vcs_range[2]) / 2
        translation = torch.tensor([center_x, center_y])
        assert x.dim() == 4 and x.shape[3] == 2, "inputs expected has shape of (bs, N, num_pts, 2)"
        bs, N, num_pts, _ = x.shape
        ones = torch.ones(bs, N, num_pts, 1).to(x.device)
        x = torch.concat([x, ones], dim=3)

        translation2center = torch.tensor([[1, 0, -translation[0]],
                                           [0, 1, -translation[1]],
                                           [0, 0, 1]])
        rotation_matrix = torch.tensor([[torch.cos(theta), torch.sin(theta), 0],
                                        [-torch.sin(theta), torch.cos(theta), 0],
                                        [0, 0, 1]], dtype=torch.float32)
        translation2vcs = torch.tensor([[1, 0, translation[0]],
                                        [0, 1, translation[1]],
                                        [0, 0, 1]])
        trans_matrix = translation2center.T @ rotation_matrix @ translation2vcs.T
        x = torch.matmul(x.view(-1, 3), trans_matrix.to(x.device))
        x = x[:, :2].view(bs, N, num_pts, 2)
        return x

    def rotate_bev(self, bev):
        if self.bev_rotation_aug and np.random.random() < self.rotate_prob:
            self.apply_bev_rotation_aug = True
            self.theta = torch.tensor(np.random.uniform(*self.rotate_range) / 180 * np.pi)
            if np.random.random() < 0.5:
                self.theta = -1 * self.theta
            bev = self._do_rotation_feature(bev, self.theta)
        else:
            self.apply_bev_rotation_aug = False
        return bev

    def rotate_pts_out(self, x):
        if self.apply_bev_rotation_aug:
            x = img_to_vcs(x, self.vcs_range)
            self._do_rotation_pts(x, self.theta, self.vcs_range)
            x = vcs_to_img(x, self.vcs_range)
        return x

    def rotate_map_prior(self, x, map_prior_attr_c):
        if self.apply_bev_rotation_aug:
            bs, N, _ = x.shape
            pts = x[:, :, map_prior_attr_c:]  # bs,N,6
            pts = pts.view(bs, N, -1, 2)  # bs,N,3,2
            pts = self._do_rotation_pts(pts, -self.theta, self.vcs_range)
            pts = pts.reshape(bs, N, -1)  # bs,N,6
            x[:, :, map_prior_attr_c:] = pts
        return x
