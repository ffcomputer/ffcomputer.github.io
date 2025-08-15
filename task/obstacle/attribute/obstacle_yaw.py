import torch
import torch.nn.functional as F
import numpy as np
from task.base.base_attribute import BaseAttribute
from task.base.builder import ATTRIBUTE


@ATTRIBUTE.register()
class ObstacleYawAttribute(BaseAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)

        assert self.hm_number in [2, 8, 16]
        self.cls_weight = attr_config['cls_weight']
        self.reg_weight = attr_config['reg_weight']
        self.loss_names = ['obstacle_yaw_loss']

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        yaw = label['yaw']
        vector[obj_idx, self.hm_range] = encode_multibin(yaw, hm_number=self.hm_number)
        if label['valid_yaw']:
            mask[obj_idx, self.hm_range] = 1.0
        else:
            mask[obj_idx, self.hm_range] = 0.0

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        rot = vector[self.hm_range]
        local_yaw = decode_multibin(rot, self.hm_number)
        output['yaw'] = float(local_yaw)

    def loss(self, preds, trues, masks, indices, num_boxes, extra_args: dict):
        src_permutation_idx = extra_args['src_permutation_idx']
        src_yaw = preds[..., self.hm_range][src_permutation_idx]  # N:C
        target_yaw = torch.cat(
            [t[i][:, self.hm_range] for t, (_, i) in zip(trues, indices)], dim=0
        )  # N:C
        masks_yaw = torch.cat(
            [t[i][:, self.hm_range] for t, (_, i) in zip(masks, indices)], dim=0
        )  # N
        num_boxes_yaw = masks_yaw[:, 0].sum()
        if num_boxes_yaw == 0:
            loss_dict = {self.loss_names[0]: 0}
            return loss_dict
        if self.hm_number == 2:
            yaw_loss = F.l1_loss(src_yaw, target_yaw, reduction="none") * masks_yaw
            yaw_loss = yaw_loss.sum() / num_boxes_yaw
            loss_dict = {self.loss_names[0]: self.loss_weight * yaw_loss}
            return loss_dict
        # 1. classification loss
        cls_pred = src_yaw[:, :self.hm_number // 2]
        cls_gt = target_yaw[:, :self.hm_number // 2]

        cls_loss = 0
        for i in range(self.hm_number // 4):
            cls_loss += F.cross_entropy(
                cls_pred[:, 2 * i:2 * (i + 1)],
                cls_gt[:, 2 * i + 1].long(),
                reduction="none"
            )
        cls_loss = (cls_loss * masks_yaw[:, 0]).sum() / num_boxes_yaw

        # 2. regression loss
        reg_gt = target_yaw[:, self.hm_number // 2:]
        reg_pred = src_yaw[:, self.hm_number // 2:]
        reg_loss = 0
        for i in range(self.hm_number // 4):
            if len(reg_gt[:, 2 * i + 1].nonzero(as_tuple=False)) > 0:
                reg_gt_idx = reg_gt[:, 2 * i + 1] > 0
                cur_mask_yaw = masks_yaw[:, 0][reg_gt_idx]
                if cur_mask_yaw.sum() == 0:
                    continue
                reg_loss_sin = F.smooth_l1_loss(
                    reg_pred[reg_gt_idx, 2 * i],
                    reg_gt[reg_gt_idx, 2 * i].float(),
                    reduction="none",
                    beta=0.1
                )
                reg_loss_cos = F.smooth_l1_loss(
                    reg_pred[reg_gt_idx, 2 * i + 1],
                    reg_gt[reg_gt_idx, 2 * i + 1].float(),
                    reduction="none",
                    beta=0.1
                )
                reg_loss_sin = reg_loss_sin * cur_mask_yaw
                reg_loss_cos = reg_loss_cos * cur_mask_yaw
                reg_loss_sin = reg_loss_sin.sum() / cur_mask_yaw.sum()
                reg_loss_cos = reg_loss_cos.sum() / cur_mask_yaw.sum()
                reg_loss += (reg_loss_sin + reg_loss_cos)

        yaw_loss = cls_loss * self.cls_weight + reg_loss * self.reg_weight
        loss_dict = {self.loss_names[0]: self.loss_weight * yaw_loss}
        return loss_dict


def decode_multibin(rot, hm_number):
    if hm_number == 8:
        bin_idx = 0 if rot[1] > rot[3] else 1
        if bin_idx == 0:
            local_yaw = np.arctan2(rot[4], rot[5])
        else:
            local_yaw = np.arctan2(rot[6], rot[7]) + np.pi
    elif hm_number == 2:
        local_yaw = np.arctan2(rot[0], rot[1])
    elif hm_number == 16:
        bin_idx = np.argmax(rot[[1, 3, 5, 7]])
        if bin_idx == 0:
            local_yaw = np.arctan2(rot[8], rot[9])
        elif bin_idx == 1:
            local_yaw = np.arctan2(rot[10], rot[11]) + np.pi / 2
        elif bin_idx == 2:
            local_yaw = np.arctan2(rot[12], rot[13]) + np.pi
        elif bin_idx == 3:
            local_yaw = np.arctan2(rot[14], rot[15]) + np.pi / 2 * 3
        else:
            assert False
    else:
        raise NotImplementedError(f" {hm_number} multi bin for yaw should be in [8, 16]")

    local_yaw = np.remainder(local_yaw, np.pi * 2)
    return local_yaw


def encode_multibin(alpha, hm_number):
    if hm_number == 16:
        v = np.zeros(16)
        alpha = np.remainder(alpha, np.pi * 2)
        if alpha <= np.pi / 3 or alpha >= np.pi * 2 - np.pi / 3:
            if alpha < np.pi / 3:
                alpha = alpha
            else:
                alpha = alpha - np.pi * 2
            v[1] = 1
            v[8] = np.sin(alpha)
            v[9] = np.cos(alpha)
        if np.pi / 2 - np.pi / 3.0 < alpha < np.pi / 2 + np.pi / 3:
            alpha = alpha - np.pi / 2
            v[3] = 1
            v[10] = np.sin(alpha)
            v[11] = np.cos(alpha)
        if np.pi - np.pi / 3.0 < alpha < np.pi + np.pi / 3:
            alpha = alpha - np.pi
            v[5] = 1
            v[12] = np.sin(alpha)
            v[13] = np.cos(alpha)
        if np.pi / 2 * 3 - np.pi / 3.0 < alpha < np.pi / 2 * 3 + np.pi / 3:
            alpha = alpha - np.pi / 2 * 3
            v[7] = 1
            v[14] = np.sin(alpha)
            v[15] = np.cos(alpha)
    elif hm_number == 2:
        v = np.zeros(2)
        v[0] = np.sin(alpha)
        v[1] = np.cos(alpha)
    elif hm_number == 8:
        v = np.zeros(8)
        alpha = np.remainder(alpha, np.pi * 2)
        if alpha < np.pi / 2 + np.pi / 6.0 or alpha > np.pi / 2 * 3 - np.pi / 6:
            if alpha < np.pi / 2 + np.pi / 6:
                alpha = alpha
            else:
                alpha = alpha - np.pi * 2
            v[1] = 1
            v[4] = np.sin(alpha)
            v[5] = np.cos(alpha)
        if np.pi / 2 - np.pi / 6.0 < alpha < np.pi / 2 * 3 + np.pi / 6:
            alpha = alpha - np.pi
            v[3] = 1
            v[6] = np.sin(alpha)
            v[7] = np.cos(alpha)
    else:
        raise NotImplementedError(f" {hm_number} multi bin for yaw should be in [8, 16]")
    return v


def decode_multibin_torch(rot, hm_number=16):
    if hm_number == 8:
        local_yaw = rot.new_zeros(rot.shape[:-1])
        bin_idx = 0 if rot[..., 1] > rot[..., 3] else 1
        for idx in range(2):
            pos_idx = torch.where(bin_idx == idx)
            if idx == 0:
                local_yaw[pos_idx[0], pos_idx[1]] = torch.arctan2(rot[pos_idx[0], pos_idx[1], 4],
                                                                  rot[pos_idx[0], pos_idx[1], 5])
            else:
                local_yaw[pos_idx[0], pos_idx[1]] = torch.arctan2(rot[pos_idx[0], pos_idx[1], 6],
                                                                  rot[pos_idx[0], pos_idx[1], 7]) + torch.pi

    elif hm_number == 2:
        local_yaw = torch.arctan2(rot[..., 0], rot[..., 1])
    elif hm_number == 16:
        bin_idx = torch.argmax(rot[..., [1, 3, 5, 7]], dim=-1)
        local_yaw = rot.new_zeros(rot.shape[:-1])
        for idx in range(4):
            pos_idx = torch.where(bin_idx == idx)
            if len(local_yaw.shape) > 1:
                if idx == 0:
                    local_yaw[pos_idx[0], pos_idx[1]] = torch.arctan2(rot[pos_idx[0], pos_idx[1], 8],
                                                                      rot[pos_idx[0], pos_idx[1], 9])
                elif idx == 1:
                    local_yaw[pos_idx[0], pos_idx[1]] = torch.arctan2(rot[pos_idx[0], pos_idx[1], 10],
                                                                      rot[pos_idx[0], pos_idx[1], 11]) + torch.pi / 2
                elif idx == 2:
                    local_yaw[pos_idx[0], pos_idx[1]] = torch.arctan2(rot[pos_idx[0], pos_idx[1], 12],
                                                                      rot[pos_idx[0], pos_idx[1], 13]) + torch.pi
                elif idx == 3:
                    local_yaw[pos_idx[0], pos_idx[1]] = torch.arctan2(rot[pos_idx[0], pos_idx[1], 14], rot[
                        pos_idx[0], pos_idx[1], 15]) + torch.pi / 2 * 3
            elif len(local_yaw.shape) == 1:
                if idx == 0:
                    local_yaw[pos_idx[0]] = torch.arctan2(rot[pos_idx[0], 8], rot[pos_idx[0], 9])
                elif idx == 1:
                    local_yaw[pos_idx[0]] = torch.arctan2(rot[pos_idx[0], 10], rot[pos_idx[0], 11]) + torch.pi / 2
                elif idx == 2:
                    local_yaw[pos_idx[0]] = torch.arctan2(rot[pos_idx[0], 12], rot[pos_idx[0], 13]) + torch.pi
                elif idx == 3:
                    local_yaw[pos_idx[0]] = torch.arctan2(rot[pos_idx[0], 14], rot[pos_idx[0], 15]) + torch.pi / 2 * 3

    else:
        raise NotImplementedError(f" {hm_number} multi bin for yaw should be in [8, 16]")

    local_yaw = torch.remainder(local_yaw, torch.pi * 2)
    return local_yaw


def encode_multibin_torch(alpha, hm_number=16):
    batch_size, num_query = alpha.shape
    if hm_number == 16:
        v = torch.zeros((batch_size, num_query, 16), dtype=torch.float32, device=alpha.device)
        alpha = torch.remainder(alpha, torch.pi * 2)

        mask1 = ((alpha <= torch.pi / 3) | (alpha >= torch.pi * 2 - torch.pi / 3))
        v[:, :, 1].masked_fill_(mask1, 1)
        mask1_tmp = alpha >= torch.pi * 2 - torch.pi / 3
        alpha[mask1_tmp] = alpha[mask1_tmp] - np.pi * 2
        v[:, :, 8][mask1] = torch.sin(alpha[mask1])
        v[:, :, 9][mask1] = torch.cos(alpha[mask1])

        mask2 = ((torch.pi / 2 - torch.pi / 3.0 < alpha) & (alpha < torch.pi / 2 + torch.pi / 3))
        v[:, :, 3].masked_fill_(mask2, 1)
        alpha[mask2] -= torch.pi / 2
        v[:, :, 10][mask2] = torch.sin(alpha[mask2])
        v[:, :, 11][mask2] = torch.cos(alpha[mask2])

        mask3 = (torch.pi - torch.pi / 3.0 < alpha) & (alpha < torch.pi + torch.pi / 3)
        v[:, :, 5].masked_fill_(mask3, 1)
        alpha[mask3] -= torch.pi
        v[:, :, 12][mask3] = torch.sin(alpha[mask3])
        v[:, :, 13][mask3] = torch.cos(alpha[mask3])

        mask4 = ((torch.pi / 2 * 3 - torch.pi / 3.0 < alpha) & (alpha < torch.pi / 2 * 3 + torch.pi / 3))
        v[:, :, 7].masked_fill_(mask4, 1)
        alpha[mask4] -= torch.pi * 3 / 2
        v[:, :, 14][mask4] = torch.sin(alpha[mask4])
        v[:, :, 15][mask4] = torch.cos(alpha[mask4])

    elif hm_number == 2:
        v = torch.zeros((batch_size, num_query, 2), dtype=torch.float32, device=alpha.device)
        alpha = torch.remainder(alpha, torch.pi * 2)
        v[:, :, 0] = torch.sin(alpha)
        v[:, :, 1] = torch.cos(alpha)
    elif hm_number == 8:
        v = torch.zeros((batch_size, num_query, 8), dtype=torch.float32, device=alpha.device)
        alpha = torch.remainder(alpha, torch.pi * 2)

        mask1 = ((alpha < torch.pi / 2 + torch.pi / 6.0) | (alpha > torch.pi / 2 * 3 - torch.pi / 6))
        mask2 = ((torch.pi / 2 - torch.pi / 6.0 < alpha) & (alpha < torch.pi / 2 * 3 + torch.pi / 6))

        v[:, :, 1].masked_fill_(mask1, 1)
        v[:, :, 3].masked_fill_(mask2, 1)

        v[:, :, 4][mask1] = torch.sin(alpha[mask1])
        v[:, :, 5][mask1] = torch.cos(alpha[mask1])

        v[:, :, 6][mask2] = torch.sin(alpha[mask2] - torch.pi)
        v[:, :, 7][mask2] = torch.cos(alpha[mask2] - torch.pi)


    else:
        raise NotImplementedError(f"{hm_number} multi bin for yaw should be in [8, 16]")
    return v
