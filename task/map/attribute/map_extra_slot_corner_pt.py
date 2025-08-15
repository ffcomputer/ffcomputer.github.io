from collections import Counter
import torch
import torch.nn.functional as F
import numpy as np
from task.base.util.head_util import img_to_vcs
from task.map.attribute.base_map_extra import BaseMapExtraAttribute
from task.base.builder import ATTRIBUTE
from task.base.util.loss_util import sigmoid_focal_loss
from util.misc import sigmoid


def generate_circular_shifts(num_points=4):
    base_indices = torch.arange(num_points)
    all_shifts = []

    for i in range(num_points):
        shifted = torch.roll(base_indices, -i)
        all_shifts.append(shifted)
    return all_shifts


@ATTRIBUTE.register()
class MapExtraSlotCornerPtAttribute(BaseMapExtraAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)

        self.task_config = config['Task']['map']
        self.loss_type = 'l1'
        self.pt_hm_range = self.task_config['attribute']['MapPts']['hm_range']

        assert len(self.hm_range) == 16
        self.cls_hm_range = self.hm_range[8:12]
        self.vis_hm_range = self.hm_range[12:]
        self.hm_range = self.hm_range[:8]
        self.cls_loss_weight = attr_config['cls_loss_weight']
        self.vis_loss_weight = attr_config['vis_loss_weight']
        self.num_corner = 4

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        cur_category_id = -1
        for key, value in self.task_config['category_dict'].items():
            if label['category'] in value:
                cur_category_id = key
                break
        if cur_category_id != self.for_category_id:
            return

        pts = label[self.extra_label_key]
        slot_corner_visibility = label['slot_corner_visibility']
        valid_visibility = (slot_corner_visibility != -1).astype(float)
        if not np.all(pts == np.inf):
            for i in range(self.num_pts_per_polyline[-1]):
                vector[obj_idx, i, self.hm_range] = (pts[i] - vector[obj_idx, i, self.pt_hm_range]).reshape(-1)
                mask[obj_idx, i, self.hm_range] = 1.0
                # visibility
                vector[obj_idx, i, self.vis_hm_range] = slot_corner_visibility
                mask[obj_idx, i, self.vis_hm_range] = valid_visibility

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        extra_attr_output = vector[:, self.hm_range]  # 20,c
        pts = vector[:, self.pt_hm_range]  # 20,2
        c = extra_attr_output.shape[1] // pts.shape[1]
        if not is_gt:
            pts = img_to_vcs(pts, self.vcs_range)
        output[self.extra_attr_name] = np.mean(extra_attr_output + np.tile(pts, (1, c)), axis=0)
        if not is_gt:
            cls_out = vector[:, self.cls_hm_range]
            cls_id_list = np.argmax(cls_out, axis=1).tolist()
            counter = Counter(cls_id_list)
            most_common = counter.most_common(1)  # top 1
            cls_id = most_common[0][0]
            recover_indcies = torch.argsort(generate_circular_shifts(self.num_corner)[cls_id])
            corner_points = output[self.extra_attr_name].reshape(self.num_corner, 2)
            output[self.extra_attr_name] = corner_points[recover_indcies]

        # slot corner visibility
        if is_gt:
            assert np.all(np.equal(vector[:, self.vis_hm_range], vector[:, self.vis_hm_range][0]))
            slot_corner_visibility = vector[0, self.vis_hm_range]
            slot_corner_visibility[slot_corner_visibility == -1] = -999
            output['slot_corner_visibility'] = slot_corner_visibility
        else:
            visibility_attr_output = vector[:, self.vis_hm_range]
            assert visibility_attr_output.shape[-1] == self.num_corner
            probability = sigmoid(visibility_attr_output)
            binary_result = np.where(probability >= 0.5, 1, 0)
            mean_result = binary_result.mean(axis=0)
            slot_corner_visibility = np.where(mean_result >= 0.5, 1, 0)
            output['slot_corner_visibility'] = slot_corner_visibility[recover_indcies]

    def loss(self, preds, trues, masks, indices, num_polys, extra_args: dict):
        layer_idx = extra_args['layer_idx']
        src_permutation_idx = extra_args['src_permutation_idx']
        src_extra_attr = preds[:, :, :, self.hm_range][src_permutation_idx]  # N,20,c
        selected_target = extra_args['selected_target']
        selected_masks = extra_args['selected_masks']
        target_extra_attr = selected_target[:, :, self.hm_range]
        selected_masks = selected_masks[:, :, self.hm_range]  # N,20,c
        selected_masks = selected_masks[:, :, 0]  # shape=[N,20], all channels share the same mask

        # gen permuted target
        permuted_target = self.generate_permuted_target(target_extra_attr)
        l1_cost = (src_extra_attr[:, None] - permuted_target).abs().sum(dim=(-1, -2))  # N, num_permuted
        permute_order = l1_cost.argmin(dim=1)  # N
        selected_indices = (torch.arange(permute_order.shape[0]), permute_order)
        target_extra_attr = permuted_target[selected_indices]  # N, 20, 8

        # calculate reg loss
        src_extra_attr = src_extra_attr.flatten(0, 1)  # N*20,c
        target_extra_attr = target_extra_attr.flatten(0, 1)  # N*20,c
        selected_masks = selected_masks.flatten(0, 1)  # N*20

        extra_attr_loss = F.l1_loss(src_extra_attr, target_extra_attr, reduction="none")
        extra_attr_loss = extra_attr_loss * selected_masks[:, None]  # N*20

        extra_attr_loss = extra_attr_loss.sum() / (self.num_pts_per_polyline[layer_idx] * num_polys)

        # calculate cls loss
        src_extra_attr_cls = preds[:, :, :, self.cls_hm_range][src_permutation_idx]  # N,20,c
        cls_target_one_hot = F.one_hot(permute_order, num_classes=4).float()
        cls_target_one_hot = cls_target_one_hot.unsqueeze(1).expand(-1, self.num_pts_per_polyline[layer_idx],
                                                                    -1)  # N,20,4
        category_weight = [self.cls_loss_weight] * self.num_corner
        cls_mask = extra_args['selected_masks'][:, :, self.hm_range]
        cls_mask = cls_mask[:, :, [0]]  # shape=[N, 20, 1], all channels share the same mask
        extra_cls_loss = sigmoid_focal_loss(src_extra_attr_cls, cls_target_one_hot, category_weight=category_weight,
                                            mask=cls_mask)
        extra_cls_loss = extra_cls_loss.sum() / (self.num_pts_per_polyline[layer_idx] * num_polys)
        extra_attr_loss = extra_attr_loss + extra_cls_loss

        # calculate visibility loss
        src_extra_visibility = preds[:, :, :, self.vis_hm_range][src_permutation_idx]
        visibility_gt = extra_args['selected_target'][:, :, self.vis_hm_range]
        visibility_gt = visibility_gt[:, 0, :]  # shape=[N, 4], all points share the same gt
        device = visibility_gt.device
        corner_indices = (torch.arange(self.num_corner, device=device).unsqueeze(0) + permute_order.unsqueeze(
            1)) % self.num_corner
        sample_indices = torch.arange(visibility_gt.shape[0], device=device).unsqueeze(1).expand(-1, self.num_corner)
        visibility_gt = visibility_gt[sample_indices, corner_indices]
        visibility_gt = visibility_gt.unsqueeze(1).expand(-1, self.num_pts_per_polyline[layer_idx], -1)  # N,20,4
        visibility_mask = extra_args['selected_masks'][:, :, self.vis_hm_range]
        visibility_mask = visibility_mask[:, 0, :]
        visibility_mask = visibility_mask[sample_indices, corner_indices]
        visibility_mask = visibility_mask.unsqueeze(1).expand(-1, self.num_pts_per_polyline[layer_idx], -1)  # N,20,4

        src_extra_visibility = src_extra_visibility.flatten(0, 1)  # N*20,4
        visibility_gt = visibility_gt.flatten(0, 1)
        visibility_mask = visibility_mask.flatten(0, 1)
        extra_visibility_loss = F.binary_cross_entropy_with_logits(src_extra_visibility, visibility_gt,
                                                                   reduction="none")  # N*20, 4
        extra_visibility_loss = extra_visibility_loss * visibility_mask
        extra_visibility_loss = extra_visibility_loss.sum() / (self.num_pts_per_polyline[layer_idx] * num_polys)
        extra_attr_loss = extra_attr_loss + extra_visibility_loss * self.vis_loss_weight

        extra_attr_loss = self.loss_weight * extra_attr_loss

        loss_dict = {self.loss_names[0]: extra_attr_loss}
        return loss_dict

    def generate_permuted_target(self, target):
        num_obj, num_pts = target.shape[:-1]
        reshape_target = target.reshape(num_obj, num_pts, self.num_corner, 2)
        all_shifts = generate_circular_shifts(self.num_corner)
        assert len(all_shifts) == self.num_corner
        permuted_target_list = []
        for shift in all_shifts:
            permuted_target_list.append(
                reshape_target[:, :, shift]
            )
        permuted_target = torch.stack(permuted_target_list, dim=1)  # N, 4(num_permuted), 20, 4, 2
        permuted_target = permuted_target.flatten(-2, -1)
        return permuted_target
