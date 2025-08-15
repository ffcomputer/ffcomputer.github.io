import torch
import torch.nn.functional as F
from task.base.base_attribute import BaseAttribute
from task.base.builder import ATTRIBUTE


@ATTRIBUTE.register()
class ObstacleVelocityAttribute(BaseAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)

        self.loss_names = ['obstacle_velocity_loss']

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        vx, vy = label['velocity']
        vector[obj_idx, self.hm_range] = vx, vy
        mask[obj_idx, self.hm_range] = 1.0

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        vx, vy = vector[self.hm_range]
        output['vx'], output['vy'] = float(vx), float(vy)

    def loss(self, preds, trues, masks, indices, num_boxes, extra_args: dict):
        src_permutation_idx = extra_args['src_permutation_idx']
        src_vel = preds[..., self.hm_range][src_permutation_idx]
        target_vel = torch.cat([t[i][:, self.hm_range] for t, (_, i) in zip(trues, indices)], dim=0)
        vel_loss = F.l1_loss(src_vel, target_vel, reduction='none')
        loss_dict = {self.loss_names[0]: self.loss_weight * vel_loss.sum() / num_boxes}
        return loss_dict
