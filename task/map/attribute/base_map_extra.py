import torch.nn.functional as F
import numpy as np
from task.base.base_attribute import BaseAttribute


class BaseMapExtraAttribute(BaseAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)

        self.task_config = config['Task']['map']
        self.for_category_id = attr_config['for_category_id']
        self.extra_label_key = attr_config['extra_label_key']
        self.extra_attr_name = attr_config['extra_attr_name']
        if 'extra_attr_category_dict' in attr_config:
            self.extra_attr_category_dict = attr_config['extra_attr_category_dict']
            assert len(self.extra_attr_category_dict) == self.hm_number
        else:
            self.extra_attr_category_dict = None
        self.num_pts_per_polyline = self.task_config['head']['num_pts_per_polyline']
        self.loss_names = ['map_' + self.extra_attr_name + '_loss']
        self.loss_type = 'cross_entropy'

    def category_to_id(self, category):
        for key, value in self.extra_attr_category_dict.items():
            if category in value:
                return key
        return -1

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        cur_category_id = -1
        for key, value in self.task_config['category_dict'].items():
            if label['category'] in value:
                cur_category_id = key
                break
        if cur_category_id != self.for_category_id:
            return

        extra_category_conf = np.zeros(shape=(self.num_pts_per_polyline[-1], self.hm_number))
        extra_category_ids = np.vectorize(self.category_to_id)(label[self.extra_label_key])
        for i, extra_category_id in enumerate(extra_category_ids):
            if extra_category_id != -1:
                extra_category_conf[i, extra_category_id] = 1.0
                mask[obj_idx, i, self.hm_range] = 1.0

        # in this case, numpy will transpose the vector when select by self.hm_range
        vector[obj_idx, :, self.hm_range] = np.transpose(extra_category_conf)

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        extra_attr_output = vector[:, self.hm_range]  # 20,c
        if not is_gt:
            probability = softmax(extra_attr_output)
            max_probability = np.argmax(probability, axis=1)  # shape=20
            max_probability = max_probability.tolist()
        else:
            N = extra_attr_output.shape[0]
            max_probability = []
            for i in range(N):
                if np.all(extra_attr_output[i, :] == -1):
                    max_probability.append(-999)
                else:
                    max_probability.append(np.argmax(extra_attr_output[i, :]))
        output[self.extra_attr_name] = max_probability

    def loss(self, preds, trues, masks, indices, num_polys, extra_args: dict):
        layer_idx = extra_args['layer_idx']
        src_permutation_idx = extra_args['src_permutation_idx']
        src_extra_attr = preds[:, :, :, self.hm_range][src_permutation_idx]  # N,20,c

        selected_target = extra_args['selected_target']
        selected_masks = extra_args['selected_masks']
        target_extra_attr = selected_target[:, :, self.hm_range]
        selected_masks = selected_masks[:, :, self.hm_range]  # N,20,c
        selected_masks = selected_masks[:, :, 0]  # shape=[N,20], all channels share the same mask

        # calculate loss
        src_extra_attr = src_extra_attr.flatten(0, 1)  # N*20,c
        target_extra_attr = target_extra_attr.flatten(0, 1)  # N*20,c
        selected_masks = selected_masks.flatten(0, 1)  # N*20

        if self.loss_type == 'cross_entropy':
            extra_attr_loss = F.cross_entropy(src_extra_attr, target_extra_attr, reduction="none")  # N*20
            extra_attr_loss = extra_attr_loss * selected_masks  # N*20
        elif self.loss_type == 'bce':
            extra_attr_loss = F.binary_cross_entropy_with_logits(src_extra_attr, target_extra_attr,
                                                                 reduction="none")  # N*20
            extra_attr_loss = extra_attr_loss * selected_masks[:, None]  # N*20
        elif self.loss_type == 'l1':
            extra_attr_loss = F.l1_loss(src_extra_attr, target_extra_attr, reduction="none")  # N*20, 2
            extra_attr_loss = extra_attr_loss * selected_masks[:, None]  # N*20
        else:
            raise ValueError(f'{self.loss_type} is not supported')

        extra_attr_loss = extra_attr_loss.sum() / (self.num_pts_per_polyline[layer_idx] * num_polys)
        loss_dict = {self.loss_names[0]: extra_attr_loss}
        return loss_dict


def softmax(x):
    if x.ndim == 1:
        x = x - np.max(x)
        x = np.exp(x)
        x = x / np.sum(x)
    elif x.ndim == 2:
        x = x - np.max(x, axis=1, keepdims=True)
        x = np.exp(x)
        x = x / np.sum(x, axis=1, keepdims=True)
    else:
        assert False
    return x
