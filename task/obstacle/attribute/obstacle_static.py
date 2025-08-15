import torch
import numpy as np
from util.misc import sigmoid
from task.base.base_attribute import BaseAttribute
from task.map.attribute.base_map_extra import softmax
from task.base.builder import ATTRIBUTE
import torch.nn.functional as F


@ATTRIBUTE.register()
class ObstacleStaticAttribute(BaseAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)

        self.loss_names = ['obstacle_static_loss']
        self.loss_type = 'focal_loss'
        self.attr_category_dict = attr_config['attr_category_dict']
        self.n_class = len(self.attr_category_dict)
        category_weight_scale = self.n_class / sum(attr_config['category_weight'])
        self.category_weight = np.array(attr_config['category_weight']) * category_weight_scale

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        if label['static'] == -1:
            return
        category_conf = np.zeros(self.n_class)
        category_conf[label['static']] = 1.0
        vector[obj_idx, self.hm_range] = category_conf
        mask[obj_idx, self.hm_range] = 1.0

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        extra_attr_output = vector[self.hm_range]  # 20,c
        if not is_gt:
            probability = softmax(extra_attr_output)
            max_probability = np.argmax(probability)  # shape=20
        else:
            if np.all(extra_attr_output == -1):
                max_probability = -999
            else:
                max_probability = np.argmax(extra_attr_output)
        output["static"] = [max_probability]

    def loss(self, preds, trues, masks, indices, num_boxes, extra_args: dict):
        src_permutation_idx = extra_args['src_permutation_idx']
        src_logits = preds[..., self.hm_range]
        target_class_ids = torch.cat([torch.argmax(t[i][:, self.hm_range], dim=1)
                                      for t, (_, i) in zip(trues, indices)], dim=0)
        # init as fake class id
        target_classes = torch.full(src_logits.shape[:2], -1,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[src_permutation_idx] = target_class_ids

        if self.loss_type == 'cross_entropy':
            weight = torch.tensor(self.category_weight).to(src_logits.device, dtype=torch.float32)
            extra_attr_loss = F.cross_entropy(src_logits.flatten(0, 1), target_classes.flatten(0, 1), weight=weight,
                                              ignore_index=-1, reduction="none")  # N*20
            extra_attr_loss = extra_attr_loss * torch.all(masks[..., self.hm_range], dim=-1).flatten(0, 1)

        elif self.loss_type == 'focal_loss':
            weight = torch.tensor(self.category_weight).to(src_logits.device)
            extra_attr_loss = focal_loss_multiclass(src_logits.flatten(0, 1), target_classes.flatten(0, 1), gamma=2.0,
                                                    alpha=weight)
            extra_attr_loss = extra_attr_loss * masks[..., self.hm_range].flatten(0, 1)

        loss_dict = {self.loss_names[0]: self.loss_weight * extra_attr_loss.sum() / num_boxes}
        return loss_dict


def focal_loss_multiclass(probs, targets, gamma=2.0, alpha=[1, 1], reduction='none', ignore_index=-1):
    probs = F.softmax(probs, dim=-1)
    log_probs = torch.log(probs + 1e-6)

    # Create a mask to ignore specified index
    valid_mask = (targets != ignore_index)
    valid_mask = valid_mask.unsqueeze(1)

    # Convert targets to one-hot encoding
    targets_one_hot = F.one_hot(targets.clamp(0), num_classes=2).float()

    # Apply valid mask
    targets_one_hot = targets_one_hot * valid_mask
    probs = probs * valid_mask
    log_probs = log_probs * valid_mask

    # Compute focal loss
    weight = (1 - probs).pow(gamma)  # (1 - p_t)^γ
    loss = -weight * log_probs * targets_one_hot

    # Apply class weights (alpha), if provided
    if alpha is not None:
        alpha_factor = torch.tensor(alpha, device=probs.device).view(1, -1)
        loss *= alpha_factor

    # Reduce loss
    if reduction == 'mean':
        loss = loss.sum() / valid_mask.sum()
    elif reduction == 'sum':
        loss = loss.sum()
    elif reduction == 'none':
        loss = loss
    return loss
