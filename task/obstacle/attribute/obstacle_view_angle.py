import torch
import torch.nn.functional as F
import numpy as np
from task.base.base_attribute import BaseAttribute
from task.obstacle.attribute.obstacle_yaw import encode_multibin, decode_multibin
from task.base.builder import ATTRIBUTE


@ATTRIBUTE.register()
class ObstacleViewAngleAttribute(BaseAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)

        assert self.hm_number in [2]
        self.yaw_key = attr_config['yaw_key']
        self.ctr_key = attr_config['ctr_key']
        self.loss_names = ['obstacle_view_angle_loss', 'obstacle_view_cal_angle_loss']

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        view_angle = label['view_angle']
        vector[obj_idx, self.hm_range] = encode_multibin(view_angle, hm_number=self.hm_number)
        mask[obj_idx, self.hm_range] = 1.0

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        rot = vector[self.hm_range]
        local_yaw = decode_multibin(rot, self.hm_number)
        output['view_angle'] = float(local_yaw)

    def loss(self, preds, trues, masks, indices, num_boxes, extra_args: dict):
        src_permutation_idx = extra_args['src_permutation_idx']
        src_view_angle = preds[..., self.hm_range][src_permutation_idx]  # N:C
        hm_range_dict = extra_args['hm_range_dict']
        src_yaw = preds[..., hm_range_dict[self.yaw_key]][src_permutation_idx]  # N:C
        src_yaw_sin = src_yaw[..., 0]
        src_yaw_cos = src_yaw[..., 1]

        src_ctr = preds[..., hm_range_dict[self.ctr_key]][src_permutation_idx]
        src_azimuth = torch.atan2(src_ctr[..., 1], src_ctr[..., 0])
        src_azimuth_sin = torch.sin(src_azimuth)
        src_azimuth_cos = torch.cos(src_azimuth)

        # sin(A-B)=sinAcosB-cosAsinB cos(a-b)=cosacosb+sinasinb
        src_cal_view_angle_sin = src_yaw_sin * src_azimuth_cos - src_yaw_cos * src_azimuth_sin
        src_cal_view_angle_cos = src_yaw_cos * src_azimuth_cos + src_yaw_sin * src_azimuth_sin

        src_cal_view_angle = torch.stack([src_cal_view_angle_sin, src_cal_view_angle_cos], dim=-1)

        target_view_angle = torch.cat(
            [t[i][:, self.hm_range] for t, (_, i) in zip(trues, indices)], dim=0
        )  # N:C
        if self.hm_number == 2:
            yaw_loss = F.l1_loss(src_view_angle, target_view_angle, reduction="none")
            yaw_loss = yaw_loss.sum() / num_boxes
            loss_dict = {self.loss_names[0]: self.loss_weight * yaw_loss}

            cal_angle_loss = F.l1_loss(src_cal_view_angle, target_view_angle, reduction="none")
            cal_angle_loss = cal_angle_loss.sum() / num_boxes
            loss_dict = {self.loss_names[1]: self.loss_weight * cal_angle_loss}
            return loss_dict
