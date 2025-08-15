import torch
import torch.nn.functional as F
from task.base.base_attribute import BaseAttribute
from task.base.builder import ATTRIBUTE


@ATTRIBUTE.register()
class ObstacleCtrAttribute(BaseAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)

        self.loss_names = ['obstacle_ctr_loss']

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        vector[obj_idx, self.hm_range] = label['location'][:len(self.hm_range)]
        mask[obj_idx, self.hm_range] = 1.0

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        output['location'] = vector[self.hm_range]

    def loss(self, preds, trues, masks, indices, num_boxes, extra_args: dict):
        src_permutation_idx = extra_args['src_permutation_idx']
        src_ctr = preds[..., self.hm_range][src_permutation_idx]
        target_ctr = torch.cat([t[i][:, self.hm_range] for t, (_, i) in zip(trues, indices)], dim=0)
        ctr_loss = F.l1_loss(src_ctr, target_ctr, reduction='none')
        loss_dict = {self.loss_names[0]: self.loss_weight * ctr_loss.sum() / num_boxes}
        return loss_dict
