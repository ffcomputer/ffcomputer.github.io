import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from task.base.base_attribute import BaseAttribute
from task.base.builder import ATTRIBUTE
from task.freespace.loss.loss_utils import FocalLossV2, lovasz_softmax, CrossEntropyLoss, Smooth_l1
from torchvision.transforms.functional import InterpolationMode, resize
from task.freespace.preprocessor.freespace_preprocess_utils import get_boundary_mask


@ATTRIBUTE.register()
class FreespaceCategoryAttribute(BaseAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)

        self.task_config = config['Task']['freespace']
        self.n_class = len(self.task_config['category_dict'])
        assert self.n_class == self.hm_number

        self.loss_names = attr_config['loss_names']
        self.cls_loss_ignore_index = attr_config['ignore_index']

        self.loss_weight = attr_config['loss_weight']
        self.category_weight = np.array(attr_config['category_weight']) * 1
        self.boundary_loss_weight = attr_config['boundary_loss_weight']
        self.loss_smallobj_pixel_weight = attr_config['loss_smallobj_pixel_weight']
        self.head_output_vismask = self.task_config['head']['head_output_vismask']
        self.head_output_height = self.task_config['head']['head_output_height']
        self.fs_out_channel = self.task_config['head']['out_c'][0]
        if self.head_output_vismask:
            self.vismask_loss_weight = attr_config['vismask_loss_weight']
            self.vismask_out_channel = self.task_config['head']['vismask_out_c'][0]
            self.vismask_category_weight = attr_config['vismask_category_weight']
        if self.head_output_height:
            self.height_out_channel = 0
            for i in range(len(self.task_config['head']['height_out_c'])):
                self.height_out_channel += self.task_config['head']['height_out_c'][i]
            self.height_loss_weight = attr_config['height_loss_weight']
            self.height_category_weight = attr_config['height_category_weight']
            self.height_out_thre = self.task_config['head']['height_out_thre']
            self.height_out_with_reg = self.task_config['head']['height_out_with_reg']
            self.height_ignore_index = 255
        self.use_pixelwise_weight = attr_config['use_pixelwise_weight']
        self.bev_weight_map = self.use_pixelwise_weight
        if self.use_pixelwise_weight:
            self.pixelwise_weight_size = 17
            self.pad_op = nn.ReflectionPad2d(
                padding=[self.pixelwise_weight_size // 2] * 4)
            self.unfold_op = nn.Unfold(kernel_size=self.pixelwise_weight_size)

        self.category_name_to_id = {}
        for key, value in self.task_config['general_category_dict'].items():
            self.category_name_to_id[value] = key

        ## for adaptive loss weight
        self.low_conf_thre = 0.1  # distance to 0.5
        self.low_loss_weight = 1.0
        self.high_loss_weight = 1.5

    def loss(self, preds, trues, boundary_masks, freespace_smallobj_mask, target_fsno_mask,
             gt_bev_vismask, gt_bev_height, extra_dict=None):
        loss_dict = {}

        fs_c = self.fs_out_channel
        height_c = self.height_out_channel if self.head_output_height else 0
        vismask_c = self.vismask_out_channel if self.head_output_vismask else 0

        freespace_pred = preds[:, :fs_c, :, :]
        height_pred = preds[:, fs_c :fs_c + height_c, :, :]
        vismask_pred = preds[:, fs_c + height_c:fs_c + height_c + vismask_c, :, :]

        if self.use_pixelwise_weight:
            pixelwise_weight_down_stride = 2
            pixelwise_weight = self.generate_pixelwise_weight(
                trues, pixelwise_weight_down_stride)
        else:
            if freespace_smallobj_mask is not None:
                pixelwise_weight = freespace_smallobj_mask * self.loss_smallobj_pixel_weight
                pixelwise_weight[pixelwise_weight == 0] = 1
                pixelwise_weight = pixelwise_weight.unsqueeze(1)
            else:
                pixelwise_weight = torch.ones_like(torch.tensor(trues))
                pixelwise_weight = pixelwise_weight.unsqueeze(1)

        class_weight_map = torch.ones_like(torch.tensor(trues))
        for class_idx, weight in enumerate(self.category_weight):
            class_weight_map[trues == class_idx] *= weight
        class_weight_map = class_weight_map.unsqueeze(1)

        bev_weight_map = (
            trues["bev_weight_map"].unsqueeze(axis=1)
            if self.bev_weight_map
            else torch.ones_like(torch.tensor(pixelwise_weight))
        )

        assert pixelwise_weight.shape == bev_weight_map.shape == class_weight_map.shape

        class_loss = self.classification_loss(freespace_pred, trues, weight=torch.max(torch.mul(
            bev_weight_map, class_weight_map),
            pixelwise_weight), use_adapt_weight=True, boundary_masks=boundary_masks)  # 1:6:6

        lovase_loss = lovasz_softmax(freespace_pred, trues, classes='present', per_image=False,
                                     ignore=self.cls_loss_ignore_index)
        cls_loss = class_loss + lovase_loss

        if boundary_masks is not None:
            boundary_cls_loss = self.classification_loss(freespace_pred, trues,
                                                         weight=bev_weight_map, mask=boundary_masks)

            if target_fsno_mask is not None:
                boundary_l1_loss = self.boundary_offset_loss(freespace_pred, target_fsno_mask)
            else:
                boundary_l1_loss = 0.0

            boundary_loss = boundary_cls_loss + boundary_l1_loss
            loss_dict.update({f'{self.loss_names[1]}_{0}': self.loss_weight *
                                                           self.boundary_loss_weight * boundary_loss})

        if self.head_output_vismask and gt_bev_vismask is not None:
            pred_vismask = vismask_pred.clone()
            target_vismask = gt_bev_vismask.clone()
            vismask_loss = CrossEntropyLoss(pred_vismask, target_vismask, loss_weight=self.loss_weight,
                                            class_weight=self.vismask_category_weight, ignore_index=255,
                                            avg_factor=None, reduction="mean", use_sigmoid=False)

            loss_dict.update({f'{self.loss_names[2]}_{0}': self.vismask_loss_weight * vismask_loss})

        if self.head_output_height and gt_bev_height is not None:
            if self.height_out_with_reg:
                height_pred_cls = height_pred[:, :-1, ...]
                height_pred_reg = height_pred[:, -1, ...]
                gt_bev_height_reg = gt_bev_height.clone()
            else:
                height_pred_cls = height_pred
            ############ convert height_gt to 4 class #############
            gt_bev_height_cls = torch.zeros_like(gt_bev_height, dtype=torch.uint8)
            gt_bev_height_cls[gt_bev_height == self.height_ignore_index] = self.height_ignore_index
            for i in range(len(self.height_out_thre)):
                if len(self.height_out_thre[i]) == 2:
                    gt_bev_height_cls[(gt_bev_height > self.height_out_thre[i][0]) &
                                      (gt_bev_height <= self.height_out_thre[i][1])] = i
                elif len(self.height_out_thre[i]) == 1:
                    gt_bev_height_cls[(gt_bev_height > self.height_out_thre[i][0]) &
                                      (gt_bev_height != self.height_ignore_index)] = i

            height_loss_cls = CrossEntropyLoss(height_pred_cls, gt_bev_height_cls, loss_weight=self.loss_weight,
                                               class_weight=self.height_category_weight, ignore_index=255,
                                               avg_factor=None, reduction="mean", use_sigmoid=False)

            loss_dict.update({f'{self.loss_names[3]}_{0}': self.height_loss_weight * height_loss_cls})

            if self.height_out_with_reg:
                height_loss_reg = Smooth_l1(height_pred_reg, gt_bev_height_reg, ignore_index=self.height_ignore_index)
                loss_dict.update({f'{self.loss_names[4]}_{0}': self.height_loss_weight * height_loss_reg})

        loss_dict.update({f'{self.loss_names[0]}_{0}': self.loss_weight * cls_loss})

        return loss_dict

    def classification_loss(self, pred, gt, weight=None, mask=None, use_adapt_weight=False, boundary_masks=None):
        num_classes = pred.shape[1]
        target = gt.type(torch.int64)

        ignore_mask = target == self.cls_loss_ignore_index
        if mask is not None:
            ignore_mask = torch.logical_or(ignore_mask, (1 - mask) > 0, )

        target[ignore_mask] = 0
        ignore_mask = ignore_mask.unsqueeze(1)
        target = F.one_hot(target, num_classes=num_classes).permute(
            0, 3, 1, 2)

        avg_factor = ((1 - ignore_mask.float()) * torch.ones_like(target)).sum()
        avg_factor = torch.maximum(avg_factor, torch.ones_like(avg_factor))

        if weight is not None:
            if use_adapt_weight:
                uncertainty_weight = self.adaptive_weight_mask(pred.clone(), boundary=boundary_masks).unsqueeze(1)
                weight = torch.mul(weight, uncertainty_weight)
            weight = weight * (1 - ignore_mask.float())
        else:
            weight = 1 - ignore_mask.float()

        cls_loss = FocalLossV2(pred, target, weight=weight, avg_factor=avg_factor, reduction="mean")
        return cls_loss

    def generate_pixelwise_weight(self, target, downsample_stride=2):
        resized_target = target
        if downsample_stride > 1:
            h_ori, w_ori = target.shape[-2:]
            assert (
                    h_ori % downsample_stride == 0
                    and w_ori % downsample_stride == 0)
            size = (h_ori // downsample_stride, w_ori // downsample_stride)
            resized_target = resize(
                target, size, interpolation=InterpolationMode.NEAREST)
        b, h, w = resized_target.shape
        resized_target = torch.reshape(resized_target, (b, 1, h, w))
        padded_target = self.pad_op(resized_target.float())
        data = self.unfold_op(padded_target)
        data = torch.reshape(data, (b, -1, h, w))
        weight = torch.sum(
            1 - (data == resized_target).float(), dim=1, keepdim=True)  # (b, 1, h, w)
        normed_weight = torch.log2(weight + 2)  # greater than 1
        if downsample_stride > 1:
            normed_weight = resize(
                normed_weight, (h_ori, w_ori),
                interpolation=InterpolationMode.NEAREST)
        return normed_weight

    def boundary_offset_loss(self, pred, target_bdy):
        pred_argmax = torch.argmax(pred, dim=1)
        pred_argmax[pred_argmax != self.category_name_to_id['freespace_yes']] = self.category_name_to_id['freespace_no']
        pred_bdy_mask = get_boundary_mask(pred_argmax, padding=1, boundary_type="freespace_no",
                                          category_name_to_id=self.category_name_to_id)

        ignore_mask = target_bdy != self.cls_loss_ignore_index
        if ignore_mask.sum() > 0:
            filtered_pred_bdy_mask = pred_bdy_mask[ignore_mask]
            filtered_target_bdy = target_bdy[ignore_mask]

            boundary_offset_loss = F.l1_loss(filtered_pred_bdy_mask, filtered_target_bdy)
        else:
            boundary_offset_loss = torch.tensor(0.0, requires_grad=True)
        return boundary_offset_loss

    def adaptive_weight_mask(self, predictions, boundary=None):
        """
        Dynamically adjust the loss weight mask based on the model's prediction uncertainty.
        :param predictions: [batch, num_classes, H, W]
        :return: [batch, H, W]
        """
        probs = torch.softmax(predictions, dim=1)  # calculate pixel class probability

        uncertainty_mask = torch.min(torch.abs(probs - 0.5),
                                     dim=1).values  # calculate each pixel's probability distance to 0.5.
        weight_mask = torch.full_like(uncertainty_mask, self.low_loss_weight)
        # Assign high weight to positions where the boundary mask is 0 and the probability is close to 0.5
        if boundary is not None:
            weight_mask[(uncertainty_mask < self.low_conf_thre) & (boundary == 0)] = self.high_loss_weight
        else:
            weight_mask[uncertainty_mask < self.low_conf_thre] = self.high_loss_weight

        return weight_mask
