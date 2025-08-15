import numpy as np
from util.nms_util import calculate_center_line
from util.visualize_util import interpolate_pts
from task.base.util.eval_util import polygone_iou
from task.base.base_evaluator import BaseEvaluator
from task.base.builder import EVALUATOR
from task.base.util.eval_util import select_dataframe
from task.base.util.eval_util import chamfer_distance
from task.base.util.eval_util import cal_extra_attr_property_point_level
from task.base.util.eval_util import cal_extra_attr_property_instance_level
from task.base.util.eval_util import cal_extra_attr_property_instance_level_special_class
from task.base.util.eval_util import compute_tp_fp_fn
from task.base.util.eval_util import compute_f1
from task.base.util.eval_util import compute_error
from task.base.util.eval_util import compute_yaw_error
from task.base.util.eval_util import cal_yaw_error
from task.base.util.eval_util import cal_specific_class_error
from task.base.util.eval_util import compute_extra_attr_acc_point_level
from task.base.util.eval_util import compute_extra_attr_acc_instance_level
from task.base.util.eval_util import ordered_angle_distance


@EVALUATOR.register()
class MapEvaluator(BaseEvaluator):
    def __init__(self, config, task_name):
        super().__init__(config, task_name)

        self.roadedge_class_id = self.evaluator_config['roadedge_class_id']
        self.lane_class_id = self.evaluator_config['lane_class_id']
        self.arrow_class_id = self.evaluator_config['arrow_class_id']
        self.slot_class_id = self.evaluator_config.get('slot_class_id')
        self.rod_class_ids = self.evaluator_config.get('rod_class_ids')
        self.lock_class_ids = self.evaluator_config.get('lock_class_ids')
        self.match_method = self.task_config['postprocessor']['map_nms_param']
        self.angle_dist_param = self.task_config['postprocessor'].get('angle_dist_param')
        self.with_roadedge_type = 'MapExtraRoadedgeType' in self.task_config['attribute']
        self.with_laneline_type = 'MapExtraLanelineType' in self.task_config['attribute']
        self.with_laneline_func = 'MapExtraLanelineFunc' in self.task_config['attribute']
        self.with_laneline_color = 'MapExtraLanelineColor' in self.task_config['attribute']
        self.with_laneline_wide = 'MapExtraLanelineWide' in self.task_config['attribute']
        self.with_laneline_flag = 'MapExtraLanelineFlag' in self.task_config['attribute']
        self.with_arrow_type = 'MapExtraArrowType' in self.task_config['attribute']
        self.with_arrow_yaw = 'MapExtraArrowYaw' in self.task_config['attribute']
        self.with_slot_type = 'MapExtraSlotType' in self.task_config['attribute']
        self.with_slot_occ = 'MapExtraSlotOcc' in self.task_config['attribute']
        self.with_slot_enable = 'MapExtraSlotEnable' in self.task_config['attribute']
        self.with_slot_yaw = 'MapExtraSlotYaw' in self.task_config['attribute']
        self.with_slot_rod = 'MapExtraSlotRod' in self.task_config['attribute']
        self.with_slot_rod_pt = 'MapExtraSlotRodPt' in self.task_config['attribute']
        self.with_slot_lock = 'MapExtraSlotLock' in self.task_config['attribute']
        self.with_slot_lock_open = 'MapExtraSlotLockOpen' in self.task_config['attribute']
        self.with_slot_lock_pt = 'MapExtraSlotLockPt' in self.task_config['attribute']
        self.with_visibility = 'MapExtraVisibility' in self.task_config['attribute']

    def generate_custom_kpi(self, pred_df, gt_df, result):
        pass

    def compute_metrics(self, filtered_pred_df, filtered_gt_df):
        pred_tp, pred_fp, gt_tp, gt_fn = compute_tp_fp_fn(filtered_pred_df, filtered_gt_df, False)
        precision, recall, f1 = compute_f1(pred_tp, pred_fp, gt_tp, gt_fn)

        total_gt = len(filtered_gt_df) if not filtered_gt_df.empty else 0
        filtered_gt_df = select_dataframe(filtered_gt_df, 'property', 'TP')
        ordered_angle_dist_mean, _, _ = compute_error(filtered_gt_df, 'ordered_angle_distance')

        result = {
            'total_pred': len(filtered_pred_df) if not filtered_pred_df.empty else 0,
            'total_gt': total_gt,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'ordered_angle_dist': ordered_angle_dist_mean
        }

        if self.with_roadedge_type:
            roadedge_filtered_gt_df = select_dataframe(filtered_gt_df, "category", self.roadedge_class_id)
            roadedge_type_acc = compute_extra_attr_acc_point_level(roadedge_filtered_gt_df, 'roadedge_type_property')
            result['roadedge_type_acc'] = roadedge_type_acc

        if self.with_laneline_type or self.with_laneline_func or self.with_laneline_color or self.with_laneline_wide or self.with_laneline_flag:
            laneline_filtered_gt_df = select_dataframe(filtered_gt_df, "category", self.lane_class_id)
            if self.with_laneline_type:
                laneline_type_acc = compute_extra_attr_acc_point_level(laneline_filtered_gt_df,
                                                                       'laneline_type_property')
                result['laneline_type_acc'] = laneline_type_acc
            if self.with_laneline_func:
                laneline_func_acc = compute_extra_attr_acc_point_level(laneline_filtered_gt_df,
                                                                       'laneline_func_property')
                result['laneline_func_acc'] = laneline_func_acc
            if self.with_laneline_color:
                laneline_color_acc = compute_extra_attr_acc_point_level(laneline_filtered_gt_df,
                                                                        'laneline_color_property')
                result['laneline_color_acc'] = laneline_color_acc
            if self.with_laneline_wide:
                laneline_wide_acc = compute_extra_attr_acc_point_level(laneline_filtered_gt_df,
                                                                       'laneline_wide_property')
                result['laneline_wide_acc'] = laneline_wide_acc
            if self.with_laneline_flag:
                laneline_flag_acc = compute_extra_attr_acc_instance_level(laneline_filtered_gt_df,
                                                                          'laneline_flag_property')
                result['laneline_flag_acc'] = laneline_flag_acc

        if self.with_arrow_type or self.with_arrow_yaw:
            arrow_filtered_gt_df = select_dataframe(filtered_gt_df, "category", self.arrow_class_id)
            if self.with_arrow_type:
                arrow_type_acc = compute_extra_attr_acc_instance_level(arrow_filtered_gt_df,
                                                                       'arrow_type_property')
                result['arrow_type_acc'] = arrow_type_acc
            if self.with_arrow_yaw:
                arrow_yaw_err_mean, _, _ = compute_yaw_error(arrow_filtered_gt_df, "arrow_yaw_error")
                result['arrow_yaw_err'] = arrow_yaw_err_mean

        if self.with_slot_type or self.with_slot_occ or self.with_slot_enable or self.with_slot_yaw or \
                self.with_slot_rod or self.with_slot_rod_pt or self.with_slot_lock or \
                self.with_slot_lock_open or self.with_slot_lock_pt:
            slot_filtered_gt_df = select_dataframe(filtered_gt_df, "category", self.slot_class_id)
            if self.with_slot_type:
                slot_type_acc = compute_extra_attr_acc_instance_level(slot_filtered_gt_df,
                                                                      'slot_type_property')
                result['slot_type_acc'] = slot_type_acc
            if self.with_slot_occ:
                slot_occ_acc = compute_extra_attr_acc_instance_level(slot_filtered_gt_df,
                                                                     'slot_occ_property')
                result['slot_occ_acc'] = slot_occ_acc
            if self.with_slot_enable:
                slot_enable_acc = compute_extra_attr_acc_instance_level(slot_filtered_gt_df,
                                                                        'slot_enable_property')
                result['slot_enable_acc'] = slot_enable_acc
            if self.with_slot_yaw:
                slot_yaw_err_mean, _, _ = compute_yaw_error(slot_filtered_gt_df, "slot_yaw_error")
                result['slot_yaw_err'] = slot_yaw_err_mean
            if self.with_slot_rod:
                slot_rod_acc = compute_extra_attr_acc_instance_level(slot_filtered_gt_df,
                                                                     'slot_rod_property')
                result['slot_rod_acc'] = slot_rod_acc
            if self.with_slot_rod_pt:
                slot_rod_pt_err_mean, _, _ = compute_error(slot_filtered_gt_df,
                                                           'slot_rod_pt_error')
                result['slot_rod_pt_err'] = slot_rod_pt_err_mean
            if self.with_slot_lock:
                slot_lock_acc = compute_extra_attr_acc_instance_level(slot_filtered_gt_df,
                                                                      'slot_lock_property')
                result['slot_lock_acc'] = slot_lock_acc
            if self.with_slot_lock_open:
                slot_lock_open_acc = compute_extra_attr_acc_instance_level(slot_filtered_gt_df,
                                                                           'slot_lock_open_property')
                result['slot_lock_open_acc'] = slot_lock_open_acc
            if self.with_slot_lock_pt:
                slot_lock_pt_err_mean, _, _ = compute_error(slot_filtered_gt_df,
                                                            'slot_lock_pt_error')
                result['slot_lock_pt_err'] = slot_lock_pt_err_mean

        if self.with_visibility:
            visibility_acc = compute_extra_attr_acc_point_level(filtered_gt_df, "visibility_property")
            result['visibility_acc'] = visibility_acc

        return result

    def match_instance(self, pred_polylines, gt_polylines):
        match_dist_thres = 1.0
        match_iou_thres = 0.5
        gt_covered = [False] * len(gt_polylines)
        pred_polylines_list = [pred_polyline.to_dict(i) for i, pred_polyline in enumerate(pred_polylines)]
        gt_polylines_list = [gt_polyline.to_dict(i) for i, gt_polyline in enumerate(gt_polylines)]

        for pred_i, pred_polyline in enumerate(pred_polylines):
            matched = False
            matched_dist = 999
            matched_iou = -999
            matched_gt_polyline_idx = -1
            matched_gt_polyline = None
            pred_polyline_pts = np.array(pred_polyline.pts)
            for gt_i, gt_polyline in enumerate(gt_polylines):
                if pred_polyline.category == gt_polyline.category:
                    if self.match_method[gt_polyline.category]['method'] == 'dis':
                        dist = chamfer_distance(np.array(gt_polyline.pts), pred_polyline_pts, 'mean')
                        if (
                                dist < match_dist_thres
                                and not gt_covered[gt_i]
                                and dist < matched_dist
                        ):
                            matched_gt_polyline_idx = gt_i
                            matched_gt_polyline = gt_polyline
                            matched = True
                            matched_dist = dist
                    elif self.match_method[gt_polyline.category]['method'] == 'iou':
                        iou = polygone_iou(np.array(gt_polyline.pts), pred_polyline_pts)
                        if (
                                iou > match_iou_thres
                                and not gt_covered[gt_i]
                                and iou > matched_iou
                        ):
                            matched_gt_polyline_idx = gt_i
                            matched_gt_polyline = gt_polyline
                            matched = True
                            matched_iou = iou
                    else:
                        assert False

            if not matched:
                continue

            gt_pts = np.array(matched_gt_polyline.pts)
            pred_pts = pred_polyline_pts
            if self.angle_dist_param is not None and matched_gt_polyline.category in self.angle_dist_param:
                angle_dist_param = self.angle_dist_param[matched_gt_polyline.category]
                if angle_dist_param['method'] == 'center_line':
                    num_pt = angle_dist_param['num_pt']
                    gt_pts = calculate_center_line(gt_pts)
                    pred_pts = calculate_center_line(pred_pts)
                    gt_pts = interpolate_pts(gt_pts, num_pt)
                    pred_pts = interpolate_pts(pred_pts, num_pt)

            angle_dist = ordered_angle_distance(gt_pts, pred_pts)
            metric_dict = {'ordered_angle_distance': angle_dist}

            if self.with_roadedge_type:
                roadedge_type_property = cal_extra_attr_property_point_level(pred_polyline.roadedge_type,
                                                                             matched_gt_polyline.roadedge_type)
                metric_dict['roadedge_type_property'] = roadedge_type_property
            if self.with_laneline_type:
                laneline_type_property = cal_extra_attr_property_point_level(pred_polyline.laneline_type,
                                                                             matched_gt_polyline.laneline_type)
                metric_dict['laneline_type_property'] = laneline_type_property
            if self.with_laneline_func:
                laneline_func_property = cal_extra_attr_property_point_level(pred_polyline.laneline_func,
                                                                             matched_gt_polyline.laneline_func)
                metric_dict['laneline_func_property'] = laneline_func_property
            if self.with_laneline_color:
                laneline_color_property = cal_extra_attr_property_point_level(pred_polyline.laneline_color,
                                                                              matched_gt_polyline.laneline_color)
                metric_dict['laneline_color_property'] = laneline_color_property
            if self.with_laneline_wide:
                laneline_wide_property = cal_extra_attr_property_point_level(pred_polyline.laneline_wide,
                                                                             matched_gt_polyline.laneline_wide)
                metric_dict['laneline_wide_property'] = laneline_wide_property
            if self.with_laneline_flag:
                laneline_flag_property = cal_extra_attr_property_instance_level(pred_polyline.laneline_flag,
                                                                                matched_gt_polyline.laneline_flag)
                metric_dict['laneline_flag_property'] = laneline_flag_property
            if self.with_arrow_type:
                arrow_type_property = cal_extra_attr_property_instance_level(pred_polyline.arrow_type,
                                                                             matched_gt_polyline.arrow_type)
                metric_dict['arrow_type_property'] = arrow_type_property
            if self.with_arrow_yaw:
                arrow_yaw_error = cal_yaw_error(pred_polyline.arrow_yaw,
                                                matched_gt_polyline.arrow_yaw)
                metric_dict['arrow_yaw_error'] = arrow_yaw_error
            if self.with_slot_type:
                slot_type_property = cal_extra_attr_property_instance_level(pred_polyline.slot_type,
                                                                            matched_gt_polyline.slot_type)
                metric_dict['slot_type_property'] = slot_type_property
            if self.with_slot_occ:
                slot_occ_property = cal_extra_attr_property_instance_level(pred_polyline.slot_occ,
                                                                           matched_gt_polyline.slot_occ)
                metric_dict['slot_occ_property'] = slot_occ_property
            if self.with_slot_enable:
                slot_enable_property = cal_extra_attr_property_instance_level(pred_polyline.slot_enable,
                                                                              matched_gt_polyline.slot_enable)
                metric_dict['slot_enable_property'] = slot_enable_property
            if self.with_slot_yaw:
                slot_yaw_error = cal_yaw_error(pred_polyline.slot_yaw,
                                               matched_gt_polyline.slot_yaw)
                metric_dict['slot_yaw_error'] = slot_yaw_error
            if self.with_slot_rod:
                slot_rod_property = cal_extra_attr_property_instance_level(pred_polyline.slot_rod,
                                                                           matched_gt_polyline.slot_rod)
                metric_dict['slot_rod_property'] = slot_rod_property
            if self.with_slot_rod_pt:
                slot_rod_pt_error = cal_specific_class_error(pred_polyline.slot_rod, pred_polyline.slot_rod_pt,
                                                             matched_gt_polyline.slot_rod,
                                                             matched_gt_polyline.slot_rod_pt, self.rod_class_ids)
                metric_dict['slot_rod_pt_error'] = slot_rod_pt_error
            if self.with_slot_lock:
                slot_lock_property = cal_extra_attr_property_instance_level(pred_polyline.slot_lock,
                                                                            matched_gt_polyline.slot_lock)
                metric_dict['slot_lock_property'] = slot_lock_property
            if self.with_slot_lock_open:
                slot_lock_open_property = cal_extra_attr_property_instance_level_special_class(
                    pred_polyline.slot_lock, pred_polyline.slot_lock_open, matched_gt_polyline.slot_lock,
                    matched_gt_polyline.slot_lock_open, self.lock_class_ids)
                metric_dict['slot_lock_open_property'] = slot_lock_open_property
            if self.with_slot_lock_pt:
                slot_lock_pt_error = cal_specific_class_error(pred_polyline.slot_lock, pred_polyline.slot_lock_pt,
                                                              matched_gt_polyline.slot_lock,
                                                              matched_gt_polyline.slot_lock_pt, self.lock_class_ids)
                metric_dict['slot_lock_pt_error'] = slot_lock_pt_error
            if self.with_visibility:
                visibility_property = cal_extra_attr_property_point_level(pred_polyline.visibility,
                                                                          matched_gt_polyline.visibility)
                metric_dict['visibility_property'] = visibility_property

            pred_polylines_list[pred_i] = self.update_matched_instance(
                pred_polylines_list[pred_i],
                gt_polylines_list[matched_gt_polyline_idx],
                metric_dict
            )
            gt_polylines_list[matched_gt_polyline_idx] = self.update_matched_instance(
                gt_polylines_list[matched_gt_polyline_idx],
                pred_polylines_list[pred_i],
                metric_dict
            )
            gt_covered[matched_gt_polyline_idx] = True

        return pred_polylines_list, gt_polylines_list

    ###################################################
    ################## kpi formatter ##################
    ###################################################

    def format_kpi_per_line(self, kpi_dict):
        new_kpi_dict = {
            'f1': '%.2f' % (kpi_dict['f1'] * 100),
            'recall': '%.2f' % (kpi_dict['recall'] * 100),
            'precision': '%.2f' % (kpi_dict['precision'] * 100),
            'angle_dist': '%.2f' % kpi_dict['ordered_angle_dist']
        }
        if self.with_roadedge_type:
            new_kpi_dict['roadedge_type'] = '%.2f' % (kpi_dict['roadedge_type_acc'] * 100)
        if self.with_laneline_type:
            new_kpi_dict['lane_type'] = '%.2f' % (kpi_dict['laneline_type_acc'] * 100)
        if self.with_laneline_func:
            new_kpi_dict['lane_func'] = '%.2f' % (kpi_dict['laneline_func_acc'] * 100)
        if self.with_laneline_color:
            new_kpi_dict['lane_color'] = '%.2f' % (kpi_dict['laneline_color_acc'] * 100)
        if self.with_laneline_wide:
            new_kpi_dict['lane_wide'] = '%.2f' % (kpi_dict['laneline_wide_acc'] * 100)
        if self.with_laneline_flag:
            new_kpi_dict['lane_flag'] = '%.2f' % (kpi_dict['laneline_flag_acc'] * 100)
        if self.with_arrow_type:
            new_kpi_dict['arrow_type'] = '%.2f' % (kpi_dict['arrow_type_acc'] * 100)
        if self.with_arrow_yaw:
            new_kpi_dict['arrow_yaw'] = '%.2f' % kpi_dict['arrow_yaw_err']
        if self.with_slot_type:
            new_kpi_dict['slot_type'] = '%.2f' % (kpi_dict['slot_type_acc'] * 100)
        if self.with_slot_occ:
            new_kpi_dict['slot_occ'] = '%.2f' % (kpi_dict['slot_occ_acc'] * 100)
        if self.with_slot_enable:
            new_kpi_dict['slot_enable'] = '%.2f' % (kpi_dict['slot_enable_acc'] * 100)
        if self.with_slot_yaw:
            new_kpi_dict['slot_yaw'] = '%.2f' % kpi_dict['slot_yaw_err']
        if self.with_slot_rod:
            new_kpi_dict['slot_rod'] = '%.2f' % (kpi_dict['slot_rod_acc'] * 100)
        if self.with_slot_rod_pt:
            new_kpi_dict['slot_rod_pt'] = '%.2f' % kpi_dict['slot_rod_pt_err']
        if self.with_slot_lock:
            new_kpi_dict['slot_lock'] = '%.2f' % (kpi_dict['slot_lock_acc'] * 100)
        if self.with_slot_lock_open:
            new_kpi_dict['slot_lock_open'] = '%.2f' % (kpi_dict['slot_lock_open_acc'] * 100)
        if self.with_slot_lock_pt:
            new_kpi_dict['slot_lock_pt'] = '%.2f' % kpi_dict['slot_lock_pt_err']
        if self.with_visibility:
            new_kpi_dict['vis_acc'] = '%.2f' % (kpi_dict['visibility_acc'] * 100)

        new_kpi_dict['total_gt'] = str(int(kpi_dict['total_gt']))
        new_kpi_dict['total_pred'] = str(int(kpi_dict['total_pred']))
        return new_kpi_dict

    def format_custom_kpi(self, kpi_dict):
        return [], []
