import torch
import torch.nn.functional as F
from task.base.base_attribute import BaseAttribute
from task.base.builder import ATTRIBUTE


@ATTRIBUTE.register()
class ObstacleSizeAttribute(BaseAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)

        self.loss_names = ['obstacle_size_loss']
        self.dim_order = attr_config.get('dim_order', 'HWL')
        # dense:HWL sparse:LWH
        assert self.dim_order in ["HWL", "LWH"]

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        H, W, L = label['dimension']
        dim_map = {"L": L, "W": W, "H": H}
        dims_in_order = [dim_map[ch] for ch in self.dim_order]
        vector[obj_idx, self.hm_range] = dims_in_order
        mask[obj_idx, self.hm_range] = 1.0

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        dims = vector[self.hm_range]
        dim_map = {self.dim_order[i]: float(dims[i]) for i in range(3)}
        output['H'], output['W'], output['L'] = float(dim_map['H']), float(dim_map['W']), float(dim_map['L'])

    def loss(self, preds, trues, masks, indices, num_boxes, extra_args: dict):
        src_permutation_idx = extra_args['src_permutation_idx']
        src_lwh = preds[..., self.hm_range][src_permutation_idx]
        target_lwh = torch.cat([t[i][:, self.hm_range] for t, (_, i) in zip(trues, indices)], dim=0)
        lwh_loss = F.l1_loss(src_lwh, target_lwh, reduction='none')
        loss_dict = {self.loss_names[0]: self.loss_weight * lwh_loss.sum() / num_boxes}
        return loss_dict
