import torch
import numpy as np
from task.base.base_attribute import BaseAttribute
from task.base.builder import ATTRIBUTE
from task.base.util.loss_util import sigmoid_focal_loss


@ATTRIBUTE.register()
class MapCategoryAttribute(BaseAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)

        self.task_config = config['Task']['map']
        self.n_class = len(self.task_config['category_dict'])
        assert self.n_class == self.hm_number
        self.num_pts_per_polyline = self.task_config['head']['num_pts_per_polyline']
        category_weight_scale = self.n_class / sum(attr_config['category_weight'])
        self.category_weight = np.array(attr_config['category_weight']) * category_weight_scale
        self.loss_names = ['map_category_loss']

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        for key, value in self.task_config['category_dict'].items():
            if label['category'] in value:
                category_conf = np.zeros(self.n_class)
                category_conf[key] = 1.0
                for i in range(self.num_pts_per_polyline[-1]):  # repeat
                    vector[obj_idx, i, self.hm_range] = category_conf
                    mask[obj_idx, i, self.hm_range] = 1.0
                break

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        pass

    def loss(self, preds, trues, masks, indices, num_polys, extra_args: dict):
        src_permutation_idx = extra_args['src_permutation_idx']
        keeps = extra_args['keeps']
        src_logits = preds[:, :, 0, self.hm_range]
        target_class_ids = torch.cat([torch.argmax(t[i][:, 0, self.hm_range], dim=1)
                                      for t, (_, i) in zip(trues, indices)], dim=0)
        # init as fake class id
        target_classes = torch.full(src_logits.shape[:2], self.n_class,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[src_permutation_idx] = target_class_ids

        # gt onehot
        target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2] + 1],
                                            dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
        target_classes_onehot = target_classes_onehot[:, :, :-1]  # remove fake class id because we use sigmoid

        loss = sigmoid_focal_loss(src_logits, target_classes_onehot, self.category_weight, mask=keeps.unsqueeze(-1).type(src_logits.dtype))
        loss_dict = {self.loss_names[0]: self.loss_weight * loss / num_polys}
        return loss_dict
