import torch.nn.functional as F
import numpy as np
from task.base.util.head_util import img_to_vcs
from task.map.attribute.base_map_extra import BaseMapExtraAttribute
from task.base.builder import ATTRIBUTE


@ATTRIBUTE.register()
class MapExtraSlotRodPtAttribute(BaseMapExtraAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)

        self.task_config = config['Task']['map']
        self.loss_type = 'l1'
        self.pt_hm_range = self.task_config['attribute']['MapPts']['hm_range']

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        cur_category_id = -1
        for key, value in self.task_config['category_dict'].items():
            if label['category'] in value:
                cur_category_id = key
                break
        if cur_category_id != self.for_category_id:
            return

        pts = label[self.extra_label_key]
        if not np.all(pts == np.inf):
            for i in range(self.num_pts_per_polyline[-1]):
                vector[obj_idx, i, self.hm_range] = (pts[i] - vector[obj_idx, i, self.pt_hm_range]).reshape(-1)
                mask[obj_idx, i, self.hm_range] = 1.0

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        extra_attr_output = vector[:, self.hm_range]  # 20,c
        pts = vector[:, self.pt_hm_range]  # 20,2
        c = extra_attr_output.shape[1] // pts.shape[1]
        if not is_gt:
            pts = img_to_vcs(pts, self.vcs_range)
        output[self.extra_attr_name] = np.mean(extra_attr_output + np.tile(pts, (1, c)), axis=0)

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

        extra_attr_loss = F.l1_loss(src_extra_attr, target_extra_attr, reduction="none")
        extra_attr_loss = extra_attr_loss * selected_masks[:, None]  # N*20

        extra_attr_loss = extra_attr_loss.sum() / (self.num_pts_per_polyline[layer_idx] * num_polys)
        loss_dict = {self.loss_names[0]: extra_attr_loss}
        return loss_dict
