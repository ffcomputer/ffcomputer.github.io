from task.base.base_loss import BaseLoss
import torch
import torch.nn as nn
from task.base.builder import LOSS
from task.freespace.preprocessor.freespace_preprocess_utils import get_boundary_mask, dilate_mask


@LOSS.register()
class FreespaceLoss(BaseLoss):
    def __init__(self, attributes, config):
        super().__init__(attributes, config)

        self.task_config = config['Task']['freespace']
        self.boundary_winsize_half = 3
        self.category_name_to_id = {}
        for key, value in self.task_config['general_category_dict'].items():
            self.category_name_to_id[value] = key
        self.multity_category_name_to_id = {}
        for key, value in self.task_config['category_dict'].items():
            self.multity_category_name_to_id[value] = key
        self.attributes_category_config = self.task_config['attribute']['FreespaceCategory']
        self.use_boundary_loss = self.attributes_category_config['use_boundary_loss']
        self.extra_obstacle_gt_name = self.attributes_category_config['extra_obstacle_gt_name']
        self.extra_smallobj_gt_name = self.attributes_category_config['extra_smallobj_gt_name']
        self.cls_loss_ignore_index = self.attributes_category_config['ignore_index']

    def loss(self, preds_dict, gt_dict, valid_dict, mask_dict, extra_args):
        losses = {}
        for _, attr_obj in self.attributes.items():
            pre_out_layer = list(preds_dict['preds'].keys())[-1]
            preds = preds_dict['preds'][pre_out_layer]

            gt_bev_freespace = gt_dict['label'].clone()
            gt_lidardet_veh_mask = mask_dict['mask']
            gt_bev_extra_obstacle = (
                gt_dict['gt_extra_obstacle'] if 'gt_extra_obstacle' in gt_dict
                else None)
            gt_bev_smallobj_mask = (
                gt_dict['gt_small_obj_mask'] if 'gt_small_obj_mask' in gt_dict
                else None)
            gt_bev_vismask = (
                gt_dict['gt_bev_vismask'] if 'gt_bev_vismask' in gt_dict
                else None)
            gt_bev_height = (
                gt_dict['gt_bev_height'] if 'gt_bev_height' in gt_dict
                else None)
            if 'gt_extra_obstacle' in gt_dict:
                gt_dict.pop('gt_extra_obstacle')
            if 'gt_small_obj_mask' in gt_dict:
                gt_dict.pop('gt_small_obj_mask')

            if self.use_boundary_loss:
                freespace_no_bdry_mask = get_boundary_mask(
                    gt_bev_freespace.clone(), padding=self.boundary_winsize_half,
                    boundary_type="freespace_no", category_name_to_id=self.category_name_to_id,
                    extra_obstacle=gt_bev_extra_obstacle)
                
                freespace_no_bdry_mask[freespace_no_bdry_mask == self.category_name_to_id['freespace_no']
                                       ] = gt_bev_freespace[freespace_no_bdry_mask == self.category_name_to_id['freespace_no']]
                freespace_no_bdry_mask[freespace_no_bdry_mask == self.cls_loss_ignore_index] = self.category_name_to_id['freespace_yes']

                freespace_no_bdry_offset_mask = get_boundary_mask(
                    gt_bev_freespace.clone(), padding=self.boundary_winsize_half // 2,
                    boundary_type="freespace_no", category_name_to_id=self.category_name_to_id,
                    extra_obstacle=gt_bev_extra_obstacle)
                
                freespace_no_bdry_offset_mask[freespace_no_bdry_offset_mask == self.category_name_to_id['freespace_no']
                                              ] = gt_bev_freespace[freespace_no_bdry_offset_mask == self.category_name_to_id['freespace_no']]
                freespace_no_bdry_offset_mask[freespace_no_bdry_offset_mask == self.cls_loss_ignore_index] = self.category_name_to_id['freespace_yes']

                freespace_yes_bdry_mask = get_boundary_mask(
                    gt_bev_freespace.clone(), padding=self.boundary_winsize_half // 2,
                    boundary_type="freespace_yes", category_name_to_id=self.category_name_to_id)
                
                gt_bev_freespace_dilated = dilate_mask(gt_bev_freespace, self.multity_category_name_to_id)
                freespace_yes_bdry_mask[freespace_yes_bdry_mask == self.category_name_to_id['freespace_no']
                                        ] = gt_bev_freespace_dilated[freespace_yes_bdry_mask == self.category_name_to_id['freespace_no']]
                freespace_yes_bdry_mask[freespace_yes_bdry_mask == self.cls_loss_ignore_index] = self.category_name_to_id['freespace_yes']

                if gt_lidardet_veh_mask is not None:
                    freespace_veh_bdry_mask = get_boundary_mask(
                        gt_lidardet_veh_mask, padding=self.boundary_winsize_half // 2,
                        boundary_type="freespace_no", category_name_to_id=self.category_name_to_id)
                else:
                    freespace_veh_bdry_mask = torch.zeros_like(
                        freespace_yes_bdry_mask)

                target_bdry_mask = torch.maximum(
                    torch.maximum(freespace_no_bdry_mask, freespace_yes_bdry_mask),
                    freespace_veh_bdry_mask, ).to(torch.int)
                target_fsno_mask = freespace_no_bdry_offset_mask
                ####### if gt_bev_freespace is all ignore #########
                mask = (gt_bev_freespace == self.cls_loss_ignore_index).all(dim=1).all(dim=1)
                target_fsno_mask[mask] = self.cls_loss_ignore_index
            else:
                target_bdry_mask = torch.ones_like(torch.tensor(gt_bev_freespace))
                target_fsno_mask = torch.ones_like(torch.tensor(gt_bev_freespace))

            attr_loss = attr_obj.loss(preds, gt_bev_freespace, target_bdry_mask,
                                      gt_bev_smallobj_mask, target_fsno_mask,
                                      gt_bev_vismask, gt_bev_height, extra_dict=None)
            losses.update(attr_loss)
        return losses

    def forward(self, preds_dict, gt_dict, valid_dict, mask_dict, extra_args):
        return self.loss(preds_dict, gt_dict, valid_dict, mask_dict, extra_args)
