import torch
import torch.nn.functional as F
import numpy as np
from task.base.base_evaluator import BaseEvaluator
from task.base.builder import EVALUATOR
from util.misc import as_list
from util.misc import decimal_div, decimal_minus
from task.freespace.preprocessor.freespace_preprocess_utils import get_area_threshod_mask


@EVALUATOR.register()
class FreespaceEvaluator(BaseEvaluator):
    def __init__(self, config, task_name):
        super().__init__(config, task_name)

        evaluator_config = self.task_config['evaluator']
        self.category_dict = self.task_config['general_category_dict']

        self.bev_size = self.global_config['bev_size']
        grid_conf = self.global_config['grid_conf']
        self.vcs_range = [grid_conf['xbound'][0], grid_conf['ybound'][0],
                          grid_conf['xbound'][1], grid_conf['ybound'][1]]

        self.eval_vcs_range = evaluator_config['eval_vcs_range']
        if self.eval_vcs_range != 'None':
            self.ipm_range = self.init_eval_ipm_range()
        self.num_classes = len(self.task_config['general_category_dict'])
        self.ignore_index = self.task_config['attribute']['FreespaceCategory']['ignore_index']
        self.head_output_vismask = self.task_config['head']['head_output_vismask']
        self.vismask_num_classes = self.task_config['head']['vismask_out_c'][0]
        self.head_output_height = self.task_config['head']['head_output_height']
        self.height_out_with_reg = self.task_config['head']['height_out_with_reg']
        self.height_out_thre = self.task_config['head']['height_out_thre']
        self.vismask_category_dict = self.task_config['vismask_category_dict']
        self.height_category_dict = self.task_config['height_category_dict']
        self.height_num_classes = len(self.height_category_dict.keys())
        self.post_output_multitype = self.task_config['head']['post_output_multitype']
        self.multi_category_dict = self.task_config['category_dict']
        self.multitype_num_classes = len(self.multi_category_dict.keys())
        self.fs_output_probability = self.task_config['head']['fs_output_probability']

        self.small_obj_area_thresh = {}
        all_upsample = self.global_config['bev_upsample']
        self.small_obj_split_criteria = evaluator_config['small_obj_split_criteria']

        for key, value in self.small_obj_split_criteria.items():
            value_adapt_lower = value[0] / ((self.global_config['bev_grid_resolution'][0] * 10 / all_upsample) ** 2)
            value_adapt_upper = value[1] / ((self.global_config['bev_grid_resolution'][0] * 10 / all_upsample) ** 2)
            self.small_obj_area_thresh[key] = [value_adapt_lower, value_adapt_upper]

        self.global_ignore_index = self.task_config['attribute']['FreespaceCategory']['ignore_index']

        self.category_name_to_id = {}
        for key, value in self.task_config['general_category_dict'].items():
            self.category_name_to_id[value] = key

        if len(self.small_obj_area_thresh) > 0:
            self.small_obj_render_label = self.category_name_to_id['freespace_no']
            self.small_obj_global_save_index_list = [
                index
                for index in range(self.num_classes)
                if (
                        index not in as_list(self.global_ignore_index)
                        and index == self.small_obj_render_label)]

        self.global_metric = {'intersect': 0.0, 'union': 0.0, 'pred_label': 0.0, 'label': 0.0}
        self.small_obj_metric = {}
        for key, value in self.small_obj_split_criteria.items():
            self.small_obj_metric['intersect_' + key] = 0.0
            self.small_obj_metric['union_' + key] = 0.0
            self.small_obj_metric['pred_label_' + key] = 0.0
            self.small_obj_metric['label_' + key] = 0.0
        if self.head_output_vismask:
            self.vismask_metric = {'vismask_intersect': 0.0, 'vismask_union': 0.0,
                                   'vismask_pred_label': 0.0, 'vismask_label': 0.0}
        if self.head_output_height:
            self.height_metric = {'height_intersect': 0.0, 'height_union': 0.0,
                                  'height_pred_label': 0.0, 'height_label': 0.0}
        if self.post_output_multitype:
            self.multitype_metric = {'multitype_intersect': 0.0, 'multitype_union': 0.0,
                                     'multitype_pred_label': 0.0, 'multitype_label': 0.0}

        self.global_save_index_list = [
            index
            for index in range(self.num_classes)
            if index not in as_list(self.global_ignore_index)
        ]

    def generate_kpi(self, metric_instance=None):
        """Get evaluation metrics."""
        # ---Reset global variables-------
        for key, value in self.global_metric.items():
            self.global_metric[key] = 0.0
        for key, value in self.small_obj_metric.items():
            self.small_obj_metric[key] = 0.0
        if self.head_output_vismask:
            for key, value in self.vismask_metric.items():
                self.vismask_metric[key] = 0.0
        if self.head_output_height:
            for key, value in self.height_metric.items():
                self.height_metric[key] = 0.0
        if self.post_output_multitype:
            for key, value in self.multitype_metric.items():
                self.multitype_metric[key] = 0.0

        for metric_data in metric_instance:
            self.global_metric['intersect'] += metric_data['intersect']
            self.global_metric['union'] += metric_data['union']
            self.global_metric['pred_label'] += metric_data['pred_label']
            self.global_metric['label'] += metric_data['gt_label']
            for eval_name, _ in self.small_obj_area_thresh.items():
                self.small_obj_metric['intersect_' + eval_name] += metric_data['intersect_' + eval_name]
                self.small_obj_metric['union_' + eval_name] += metric_data['union_' + eval_name]
                self.small_obj_metric['pred_label_' + eval_name] += metric_data['pred_label_' + eval_name]
                self.small_obj_metric['label_' + eval_name] += metric_data['gt_label_' + eval_name]
            if self.head_output_vismask:
                self.vismask_metric['vismask_intersect'] += metric_data['vismask_intersect']
                self.vismask_metric['vismask_union'] += metric_data['vismask_union']
                self.vismask_metric['vismask_pred_label'] += metric_data['vismask_pred_label']
                self.vismask_metric['vismask_label'] += metric_data['vismask_label']
            if self.head_output_height:
                self.height_metric['height_intersect'] += metric_data['height_intersect']
                self.height_metric['height_union'] += metric_data['height_union']
                self.height_metric['height_pred_label'] += metric_data['height_pred_label']
                self.height_metric['height_label'] += metric_data['height_label']
            if self.post_output_multitype:
                self.multitype_metric['multitype_intersect'] += metric_data['multitype_intersect']
                self.multitype_metric['multitype_union'] += metric_data['multitype_union']
                self.multitype_metric['multitype_pred_label'] += metric_data['multitype_pred_label']
                self.multitype_metric['multitype_label'] += metric_data['multitype_label']

        output, res_dict = self.calculate_iou_metrics(self.global_metric['intersect'],
                                                      self.global_metric['union'],
                                                      self.global_metric['label'],
                                                      self.global_save_index_list,
                                                      class_ids=range(self.num_classes),
                                                      is_overall=True)
        if len(self.small_obj_area_thresh) > 0:
            for eval_name, eval_value in self.small_obj_area_thresh.items():
                (small_obj_output, small_obj_res_dict,) = self.calculate_iou_metrics(
                    self.small_obj_metric['intersect_' + eval_name],
                    self.small_obj_metric['union_' + eval_name],
                    self.small_obj_metric['label_' + eval_name],
                    self.small_obj_global_save_index_list,
                    class_ids=as_list(self.small_obj_render_label),
                    is_overall=False)

                res_dict['by_smallobj_area'].update({"small_object_" + eval_name: small_obj_res_dict["1"]})

        if self.head_output_vismask:
            vismask_output, vismask_res_dict = self.calculate_iou_metrics(self.vismask_metric['vismask_intersect'],
                                                                          self.vismask_metric['vismask_union'],
                                                                          self.vismask_metric['vismask_label'],
                                                                          self.global_save_index_list,
                                                                          class_ids=range(self.vismask_num_classes),
                                                                          is_overall=False,
                                                                          is_vismask=True)
            for key in vismask_res_dict.keys():
                res_dict['by_vismask'].update({key: vismask_res_dict[key]})

        if self.head_output_height:
            height_output, height_res_dict = self.calculate_iou_metrics(self.height_metric['height_intersect'],
                                                                        self.height_metric['height_union'],
                                                                        self.height_metric['height_label'],
                                                                        self.global_save_index_list,
                                                                        class_ids=range(self.height_num_classes),
                                                                        is_overall=False,
                                                                        is_height=True)
            for key in height_res_dict.keys():
                res_dict['by_height'].update({key: height_res_dict[key]})

        if self.post_output_multitype:
            multitype_output, multitype_res_dict = self.calculate_iou_metrics(
                self.multitype_metric['multitype_intersect'],
                self.multitype_metric['multitype_union'],
                self.multitype_metric['multitype_label'],
                self.global_save_index_list,
                class_ids=range(self.multitype_num_classes),
                is_overall=False,
                is_multitype=True)
            for key in multitype_res_dict.keys():
                res_dict['by_multitype'].update({key: multitype_res_dict[key]})

        res_dict['conf_thres'] = []
        return res_dict, None

    def compute_single_frame(self, pred, gt):
        #################  process gt  ##############
        assert 'label' in gt
        fs_gt = gt['label'].copy()
        fs_gt = np.where((fs_gt != self.category_name_to_id['freespace_yes']) & (fs_gt != self.ignore_index), 
                             self.category_name_to_id['freespace_no'], fs_gt)

        gt_freespace_multitype = gt['gt_bev_freespace_multitype'] if 'gt_bev_freespace_multitype' in gt else gt['label']
        gt_height = gt['gt_bev_height'] if 'gt_bev_height' in gt else None
        gt_vismask = gt['gt_bev_vismask'] if 'gt_bev_vismask' in gt else None
        #################  process pred  ##############
        pred_freespace = pred['freespace']
        assert fs_gt[0].shape[-2:] == pred_freespace[0].shape[-2:]
        pred_freespace_multitype = pred['freespace_multitype'] if 'freespace_multitype' in pred else None
        pred_height = pred['freespace_height_cls'] if 'freespace_height_cls' in pred else None
        pred_vismask = pred['freespace_vismask'] if 'freespace_vismask' in pred else None

        single_frame_result = {}
        if self.eval_vcs_range != 'None':
            pred_freespace = self.crop_roi(pred_freespace)
            fs_gt = self.crop_roi(fs_gt)

        (area_intersect, area_union, area_pred_label, area_label) = self.calculate_iou(self.num_classes, fs_gt,
                                                                                       pred_freespace)
        single_frame_result['intersect'] = area_intersect
        single_frame_result['union'] = area_union
        single_frame_result['pred_label'] = area_pred_label
        single_frame_result['gt_label'] = area_label

        if len(self.small_obj_area_thresh) > 0:
            for eval_name, eval_value in self.small_obj_area_thresh.items():
                area_thresh_mask = self.get_small_obj_mask(fs_gt, eval_value[0], eval_value[1])
                (small_area_intersect, small_area_union, small_area_pred_label,
                 small_area_label) = self.calculate_iou(self.num_classes, fs_gt, pred_freespace, area_thresh_mask)
                single_frame_result['intersect_' + eval_name] = small_area_intersect
                single_frame_result['union_' + eval_name] = small_area_union
                single_frame_result['pred_label_' + eval_name] = small_area_pred_label
                single_frame_result['gt_label_' + eval_name] = small_area_label

        if self.head_output_vismask and gt_vismask is not None:
            (vismask_area_intersect, vismask_area_union,
             vismask_area_pred_label, vismask_area_label) = self.calculate_iou(self.vismask_num_classes, gt_vismask,
                                                                               pred_vismask)
            single_frame_result['vismask_intersect'] = vismask_area_intersect
            single_frame_result['vismask_union'] = vismask_area_union
            single_frame_result['vismask_pred_label'] = vismask_area_pred_label
            single_frame_result['vismask_label'] = vismask_area_label

        if self.head_output_height and gt_height is not None:
            ############ convert height_gt to 4 class #############
            gt_height_cls = np.zeros_like(gt_height, dtype=np.uint8)
            gt_height_cls[gt_height == self.ignore_index] = self.ignore_index
            for i in range(len(self.height_out_thre)):
                if len(self.height_out_thre[i]) == 2:
                    gt_height_cls[(gt_height > self.height_out_thre[i][0]) &
                                  (gt_height <= self.height_out_thre[i][1])] = i
                elif len(self.height_out_thre[i]) == 1:
                    gt_height_cls[(gt_height > self.height_out_thre[i][0]) &
                                  (gt_height != self.ignore_index)] = i

            (height_area_intersect, height_area_union,
             height_area_pred_label, height_area_label) = self.calculate_iou(self.height_num_classes, gt_height_cls,
                                                                             pred_height)
            single_frame_result['height_intersect'] = height_area_intersect
            single_frame_result['height_union'] = height_area_union
            single_frame_result['height_pred_label'] = height_area_pred_label
            single_frame_result['height_label'] = height_area_label

        if self.post_output_multitype and pred_freespace_multitype is not None:
            (multitype_area_intersect, multitype_area_union,
                multitype_area_pred_label, multitype_area_label) = self.calculate_iou(self.multitype_num_classes,
                                                                                    gt_freespace_multitype,
                                                                                    pred_freespace_multitype)
            single_frame_result['multitype_intersect'] = multitype_area_intersect
            single_frame_result['multitype_union'] = multitype_area_union
            single_frame_result['multitype_pred_label'] = multitype_area_pred_label
            single_frame_result['multitype_label'] = multitype_area_label

        return single_frame_result

    def init_eval_ipm_range(self):
        h, w = self.bev_size
        spatial_ratio = [
            decimal_div(abs(decimal_minus(self.vcs_range[2], self.vcs_range[0])), h),
            decimal_div(abs(decimal_minus(self.vcs_range[3], self.vcs_range[1])), w)]

        top = int(decimal_div(decimal_minus(self.vcs_range[2], self.eval_vcs_range[2]), spatial_ratio[0]))
        bottom = int(decimal_div(decimal_minus(self.vcs_range[2], self.eval_vcs_range[0]), spatial_ratio[0]))
        left = int(decimal_div(decimal_minus(self.vcs_range[3], self.eval_vcs_range[3]), spatial_ratio[1]))
        right = int(decimal_div(decimal_minus(self.vcs_range[3], self.eval_vcs_range[1]), spatial_ratio[1]))

        top = np.clip(top, 0, h)
        bottom = np.clip(bottom, 0, h)
        left = np.clip(left, 0, w)
        right = np.clip(right, 0, w)

        return bottom, right, top, left

    def crop_roi(self, img):
        (bottom, right, top, left) = self.ipm_range
        return img[top:bottom, left:right]

    def calculate_iou(self, num_classes, label, pred, mask=None):
        # only one pred and one gt used in MeanIOU calculation.
        pred_label = pred.copy()
        if mask is not None:
            mask = torch.logical_and(torch.tensor(label) != self.ignore_index, torch.tensor(mask))
        else:
            mask = label != self.ignore_index
        pred_label = pred_label[mask].astype(float)
        label = label[mask].astype(float)

        intersect = pred_label[pred_label == label]

        area_intersect = torch.histc(
            torch.tensor(intersect), bins=num_classes, max=num_classes - 1)
        area_pred_label = torch.histc(
            torch.tensor(pred_label), bins=num_classes, max=num_classes - 1)
        area_label = torch.histc(torch.tensor(label), bins=num_classes, max=num_classes - 1)
        area_union = area_pred_label + area_label - area_intersect

        return area_intersect, area_union, area_pred_label, area_label

    def calculate_iou_top1(self, num_classes, label, pred, mask=None):
        """
        IoU calculation function in multi-label scenarios
        Args:
            num_classes (int): 
            label (Tensor): (C, H, W)
            pred (Tensor): (H, W), [0, C-1]
            mask (Tensor, optional):(H, W)
        """
        pred_label = pred.copy()
        gt_label = label.copy()
        pred_label = torch.as_tensor(pred_label, dtype=torch.long)
        gt_label = torch.as_tensor(gt_label, dtype=torch.long)

        H, W = pred.shape
        if mask is not None:
            mask = torch.ones((H, W), dtype=torch.bool, device=pred_label.device)
        else:
            mask = (gt_label != self.ignore_index).all(dim=0)

        mask_flat = mask.reshape(-1)  # (H*W,)
        pred_flat = pred_label.reshape(-1)[mask_flat]  # (n_valid,)
        label_flat = gt_label.reshape(num_classes, -1)[:, mask_flat].to(torch.bool)  # (C, n_valid)

        if pred_flat.numel() == 0:
            zeros = torch.zeros(num_classes, dtype=torch.float32, device=pred_label.device)
            return zeros, zeros, zeros, zeros

        pred_one_hot = F.one_hot(pred_flat, num_classes=num_classes).T.to(torch.bool)  # (C, n_valid)

        area_intersect = (pred_one_hot & label_flat).sum(dim=1).float()
        area_pred = pred_one_hot.sum(dim=1).float()
        area_label = label_flat.sum(dim=1).float()
        area_union = area_pred + area_label - area_intersect

        return area_intersect, area_union, area_pred, area_label

    def get_small_obj_mask(self, label, lower_area_thresh=-1, upper_area_thresh=1200):
        img = label.astype(np.uint8)
        smallobj_mask = get_area_threshod_mask(img, upper_area_thresh=upper_area_thresh,
                                               lower_area_thresh=lower_area_thresh, ignore_index=self.ignore_index,
                                               mask_render_label=self.small_obj_render_label)
        return smallobj_mask == self.small_obj_render_label

    def _save_tensor_ele(self, x, save_index_list):
        _save_tensor = [x[index: index + 1] for index in save_index_list]
        return torch.cat(_save_tensor, dim=0)

    def _tensor_nan_mean(self, x):
        """Compute the mean value, ignoring NaNs."""
        tmp_value = x.cpu().numpy()
        _mean_iou = np.nanmean(tmp_value)
        mean_iou = x.new_tensor(_mean_iou)
        return mean_iou

    def calculate_iou_metrics(self, intersect, union, label, global_save_index_list,
                              class_ids, is_overall=True, is_vismask=False, is_height=False,
                              is_multitype=False):
        res_dict = {}
        for i in range(len(label)):
            if label[i] == 0: label[i] = torch.tensor(1).type(torch.float64)
            if union[i] == 0: union[i] = torch.tensor(1).type(torch.float64)
        acc = np.array(intersect) / np.array(label)
        iou = np.array(intersect) / np.array(union)

        miou = self._tensor_nan_mean(self._save_tensor_ele(torch.tensor(iou), torch.tensor(global_save_index_list)))
        macc = self._tensor_nan_mean(self._save_tensor_ele(torch.tensor(acc), torch.tensor(global_save_index_list)))
        iou_str = "{:.4f}".format(miou.item())
        acc_str = "{:.4f}".format(macc.item())

        if is_overall:
            res_dict["overall"] = {f"mIOU": float(iou_str), f"mAcc": float(acc_str)}
            res_dict['by_category'] = {}
            res_dict['by_smallobj_area'] = {}
            if self.head_output_vismask:
                res_dict['by_vismask'] = {}
            if self.head_output_height:
                res_dict['by_height'] = {}
            if self.post_output_multitype:
                res_dict['by_multitype'] = {}

        for i in class_ids:
            iou_str = "{:.4f}".format(iou[i].item())
            acc_str = "{:.4f}".format(acc[i].item())
            gt_str = "{:.4f}".format(label[i].item())

            if is_overall:
                res_dict['by_category'][f"{self.category_dict[i]}"] = {"IOU": float(iou_str), "Acc": float(acc_str),
                                                                       "gt_total": float(gt_str)}
            else:
                if is_vismask:
                    res_dict[f"{self.vismask_category_dict[i]}"] = {"IOU": float(iou_str), "Acc": float(acc_str),
                                                                    "gt_total": float(gt_str)}
                elif is_height:
                    res_dict[f"{self.height_category_dict[i]}"] = {"IOU": float(iou_str), "Acc": float(acc_str),
                                                                   "gt_total": float(gt_str)}
                elif is_multitype:
                    res_dict[f"{self.multi_category_dict[i]}"] = {"IOU": float(iou_str), "Acc": float(acc_str),
                                                                  "gt_total": float(gt_str)}
                else:
                    res_dict[f"{i}"] = {"IOU": float(iou_str), "Acc": float(acc_str),
                                        "gt_total": float(gt_str)}
        return miou, res_dict  # , eval_result

    ###################################################
    ################## kpi formatter ##################
    ###################################################

    def format_kpi_per_line(self, kpi_dict):
        new_kpi_dict = {
            'IOU': '%.2f' % (kpi_dict['IOU'] * 100) if 'IOU' in kpi_dict else
            '%.2f' % (kpi_dict['mIOU'] * 100),
            'Acc': '%.2f' % (kpi_dict['Acc'] * 100) if 'Acc' in kpi_dict else
            '%.2f' % (kpi_dict['mAcc'] * 100),
            'GT_Total': '%.4f' % (kpi_dict['gt_total'] * 100) if 'gt_total' in kpi_dict else
            '---',
        }
        return new_kpi_dict

    def format_custom_kpi(self, kpi_dict):
        index_name = ['-']
        row_data = [{}]
        # prepare by_smallobj_area
        for key in kpi_dict['by_smallobj_area']:
            index_name.append(key)
            row_data.append(self.format_kpi_per_line(kpi_dict['by_smallobj_area'][key]))
        if self.head_output_vismask:
            # add an empty line for seperator
            index_name.append('-')
            row_data.append({})
            # prepare by_vismask
            for key in kpi_dict['by_vismask']:
                index_name.append(key)
                row_data.append(self.format_kpi_per_line(kpi_dict['by_vismask'][key]))
        if self.head_output_height:
            # add an empty line for seperator
            index_name.append('-')
            row_data.append({})
            # prepare by_vismask
            for key in kpi_dict['by_height']:
                index_name.append(key)
                row_data.append(self.format_kpi_per_line(kpi_dict['by_height'][key]))
        if self.post_output_multitype:
            # add an empty line for seperator
            index_name.append('-')
            row_data.append({})
            # prepare by_vismask
            for key in kpi_dict['by_multitype']:
                index_name.append(key)
                row_data.append(self.format_kpi_per_line(kpi_dict['by_multitype'][key]))
        return index_name, row_data
