import numpy as np
import pandas as pd
import ast
from collections import defaultdict
from task.base.base_evaluator import BaseEvaluator
from task.base.builder import EVALUATOR
from task.base.util.eval_util import select_dataframe
from task.base.util.eval_util import cal_relative_size_error
from task.base.util.eval_util import cal_yaw_error
from task.base.util.eval_util import cal_relative_dist_error
from task.base.util.eval_util import cal_prediction_ADE_FDE
from task.base.util.eval_util import compute_tp_fp_fn
from task.base.util.eval_util import compute_f1
from task.base.util.eval_util import compute_error
from task.base.util.eval_util import filter_low_conf
from task.base.util.eval_util import select_dataframe_by_distance
from task.base.util.eval_util import select_dataframe_by_yaw
from task.base.util.eval_util import compute_extra_attr_acc_point_level
from task.base.util.eval_util import cal_extra_attr_property_point_level


@EVALUATOR.register()
class ObstacleEvaluator(BaseEvaluator):
    def __init__(self, config, task_name):
        super().__init__(config, task_name)

        self.vehicle_class_id = self.evaluator_config['vehicle_class_id']
        self.vru_class_id = self.evaluator_config['vru_class_id']
        self.cone_class_id = self.evaluator_config.get('cone_class_id')
        if self.cone_class_id:
            self.cone_class_id_tuple = ast.literal_eval(self.cone_class_id)
        else:
            self.cone_class_id_tuple = ()
        self.column_class_id = self.evaluator_config.get('column_class_id')
        if self.column_class_id:
            self.column_class_id_tuple = ast.literal_eval(self.column_class_id)
        else:
            self.column_class_id_tuple = ()
        self.with_velocity = 'ObstacleVelocity' in self.task_config['attribute']
        self.with_occlusion = 'ObstacleOcclusion' in self.task_config['attribute']
        self.with_trajectory = 'ObstacleTrajectory' in self.task_config['attribute']
        self.with_static = 'ObstacleStatic' in self.task_config['attribute']
        if self.cone_class_id or self.column_class_id:
            self.category_id_to_name = {}
            self.category_extra_id_to_name = {}
            for key, value in self.task_config['category_dict'].items():
                extra_tuple = self.cone_class_id_tuple + self.column_class_id_tuple
                if key not in extra_tuple:
                    self.category_id_to_name[key] = value[0]
                else:
                    self.category_extra_id_to_name[key] = value[0]

    def search_best_conf_for_category(self, pred_df, gt_df, is_extra_task=False):
        results = {}
        pr_dict = defaultdict(list)
        if is_extra_task:
            category_id_to_name = self.category_extra_id_to_name
        else:
            category_id_to_name = self.category_id_to_name
        for category_id, category_name in category_id_to_name.items():
            filtered_pred_df = select_dataframe(pred_df, "category", category_id)
            filtered_gt_df = select_dataframe(gt_df, "category", category_id)
            best_f1 = float("nan")
            best_conf_thres = float("nan")

            conf_thres_start = self.postprocess_conf_thres[category_id]
            conf_thres_end = 1 - conf_thres_start
            assert conf_thres_start < conf_thres_end < 1
            for cur_conf_thres in np.arange(conf_thres_start, conf_thres_end, 0.01):
                filtered_pred_df_conf, filtered_gt_df_conf = filter_low_conf(
                    filtered_pred_df, filtered_gt_df, cur_conf_thres
                )
                pred_tp, pred_fp, gt_tp, gt_fn = compute_tp_fp_fn(
                    filtered_pred_df_conf, filtered_gt_df_conf, False
                )
                precision, recall, f1 = compute_f1(pred_tp, pred_fp, gt_tp, gt_fn)
                pr_dict[category_name].append((cur_conf_thres, precision, recall))
                if np.isnan(best_conf_thres) or (not np.isnan(best_f1) and f1 > best_f1):
                    best_f1 = f1
                    best_conf_thres = cur_conf_thres

            results[category_id] = best_conf_thres
        return results, pr_dict

    def filter_low_conf_for_category(self, pred_df, gt_df, conf_thres, is_extra_task=False):
        if pred_df.empty or gt_df.empty:
            return pred_df, gt_df

        if is_extra_task:
            category_id_to_name = self.category_extra_id_to_name
        else:
            category_id_to_name = self.category_id_to_name

        for category in category_id_to_name:
            cur_conf_thres = conf_thres[category]
            idx_pred_is_category = pred_df["category"] == category
            idx_pred_is_not_category = pred_df["category"] != category
            idx_pred_high_conf = pred_df["conf"] >= cur_conf_thres
            idx = idx_pred_is_not_category | (idx_pred_is_category & idx_pred_high_conf)
            pred_df = pred_df[idx]
            idx_gt_is_category = gt_df["category"] == category
            if "matched_conf" in gt_df:
                idx_gt_low_conf = gt_df["matched_conf"] < cur_conf_thres
                idx = idx_gt_is_category & idx_gt_low_conf
                gt_df.loc[idx, "property"] = "FN"
        return pred_df, gt_df

    def generate_kpi(self, pred_instance, gt_instance, is_extra_task=False):
        pred_df = pd.DataFrame.from_records(pred_instance)
        gt_df = pd.DataFrame.from_records(gt_instance)
        if 'category' in gt_df:
            gt_df['category'] = gt_df['category'].astype(int)

        pr_dict = None
        if self.search_best_conf:
            conf_thres_dict, pr_dict = self.search_best_conf_for_category(pred_df, gt_df, is_extra_task)
            pred_df, gt_df = self.filter_low_conf_for_category(pred_df, gt_df, conf_thres_dict, is_extra_task)
        else:
            # list to dict
            conf_thres_dict = {}
            if is_extra_task:
                for category_id in self.category_extra_id_to_name:
                    conf_thres_dict[category_id] = self.postprocess_conf_thres[category_id]
            else:
                for category_id in self.category_id_to_name:
                    conf_thres_dict[category_id] = self.postprocess_conf_thres[category_id]
            pred_df, gt_df = self.filter_low_conf_for_category(pred_df, gt_df, conf_thres_dict, is_extra_task)

        pred_df = pred_df.reset_index(drop=True)
        gt_df = gt_df.reset_index(drop=True)

        result = dict()
        result["conf_thres"] = conf_thres_dict
        # eval all
        result["overall"] = self.compute_metrics(pred_df, gt_df)
        # eval by category
        result["by_category"] = {}
        if is_extra_task:
            for category_id in self.category_extra_id_to_name:
                filtered_pred_df = select_dataframe(pred_df, "category", category_id)
                filtered_gt_df = select_dataframe(gt_df, "category", category_id)
                category_name = self.category_extra_id_to_name[category_id]
                result["by_category"][category_name] = self.compute_metrics(
                    filtered_pred_df, filtered_gt_df
                )
        else:
            for category_id in self.category_id_to_name:
                filtered_pred_df = select_dataframe(pred_df, "category", category_id)
                filtered_gt_df = select_dataframe(gt_df, "category", category_id)
                category_name = self.category_id_to_name[category_id]
                result["by_category"][category_name] = self.compute_metrics(
                    filtered_pred_df, filtered_gt_df
                )

        self.generate_custom_kpi(pred_df, gt_df, result, is_extra_task)
        return result, pr_dict

    def generate_custom_kpi(self, pred_df, gt_df, result, is_extra_task):

        if is_extra_task:
            # eval by distance for cone
            if self.cone_class_id:
                result["by_distance_cone"] = {}
                cone_query_str = 'category in ' + self.cone_class_id
                for criteria_key, criteria_value in self.evaluator_config['distance_split_criteria'].items():
                    filtered_pred_df = select_dataframe_by_distance(
                        pred_df.query(cone_query_str).reset_index(drop=True),
                        criteria_value) if not pred_df.empty else pd.DataFrame
                    filtered_gt_df = select_dataframe_by_distance(gt_df.query(cone_query_str).reset_index(drop=True),
                                                                  criteria_value) if not gt_df.empty else pd.DataFrame
                    result["by_distance_cone"][criteria_key + ' cone'] = self.compute_metrics(
                        filtered_pred_df, filtered_gt_df
                    )

            # eval by distance for column
            if self.column_class_id:
                result["by_distance_column"] = {}
                column_query_str = 'category in ' + self.column_class_id
                for criteria_key, criteria_value in self.evaluator_config['distance_split_criteria'].items():
                    filtered_pred_df = select_dataframe_by_distance(
                        pred_df.query(column_query_str).reset_index(drop=True),
                        criteria_value) if not pred_df.empty else pd.DataFrame
                    filtered_gt_df = select_dataframe_by_distance(gt_df.query(column_query_str).reset_index(drop=True),
                                                                  criteria_value) if not gt_df.empty else pd.DataFrame
                    result["by_distance_column"][criteria_key + ' column'] = self.compute_metrics(
                        filtered_pred_df, filtered_gt_df
                    )

        else:
            # eval by distance for vehicle
            result["by_distance_vehicle"] = {}
            vehicle_query_str = 'category in ' + self.vehicle_class_id
            for criteria_key, criteria_value in self.evaluator_config['distance_split_criteria'].items():
                filtered_pred_df = select_dataframe_by_distance(pred_df.query(vehicle_query_str).reset_index(drop=True),
                                                                criteria_value) if not pred_df.empty else pd.DataFrame
                filtered_gt_df = select_dataframe_by_distance(gt_df.query(vehicle_query_str).reset_index(drop=True),
                                                              criteria_value) if not gt_df.empty else pd.DataFrame
                result["by_distance_vehicle"][criteria_key + ' vehicle'] = self.compute_metrics(
                    filtered_pred_df, filtered_gt_df
                )

            # eval by distance for vru
            result["by_distance_vru"] = {}
            vru_query_str = 'category in ' + self.vru_class_id
            for criteria_key, criteria_value in self.evaluator_config['distance_split_criteria'].items():
                filtered_pred_df = select_dataframe_by_distance(pred_df.query(vru_query_str).reset_index(drop=True),
                                                                criteria_value) if not pred_df.empty else pd.DataFrame
                filtered_gt_df = select_dataframe_by_distance(gt_df.query(vru_query_str).reset_index(drop=True),
                                                              criteria_value) if not gt_df.empty else pd.DataFrame
                result["by_distance_vru"][criteria_key + ' vru'] = self.compute_metrics(
                    filtered_pred_df, filtered_gt_df
                )

        # eval by yaw
        result["by_yaw"] = {}
        for criteria_key, criteria_value in self.evaluator_config['yaw_split_criteria'].items():
            filtered_pred_df = select_dataframe_by_yaw(pred_df, "yaw", criteria_value)
            filtered_gt_df = select_dataframe_by_yaw(gt_df, "yaw", criteria_value)
            result["by_yaw"][criteria_key] = self.compute_metrics(
                filtered_pred_df, filtered_gt_df
            )

    def compute_metrics(self, filtered_pred_df, filtered_gt_df):
        pred_tp, pred_fp, gt_tp, gt_fn = compute_tp_fp_fn(filtered_pred_df, filtered_gt_df, False)
        precision, recall, f1 = compute_f1(pred_tp, pred_fp, gt_tp, gt_fn)

        total_gt = len(filtered_gt_df) if not filtered_gt_df.empty else 0
        filtered_gt_df = select_dataframe(filtered_gt_df, 'property', 'TP')
        relative_dist_err_mean, _, _ = compute_error(filtered_gt_df, "relative_dist_error")
        relative_size_err_mean, _, _ = compute_error(filtered_gt_df, "relative_size_error")
        yaw_err_mean, _, _ = compute_error(filtered_gt_df, "yaw_error")
        result = {
            "total_pred": len(filtered_pred_df) if not filtered_pred_df.empty else 0,
            "total_gt": total_gt,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "relative_dist_error": relative_dist_err_mean,
            "relative_size_error": relative_size_err_mean,
            "yaw_error": yaw_err_mean
        }
        if self.with_velocity:
            vx_err_mean, _, _ = compute_error(filtered_gt_df, "vx_error")
            vy_err_mean, _, _ = compute_error(filtered_gt_df, "vy_error")
            stationary_acc, _, _ = compute_error(filtered_gt_df, "stationary_error")
            result['vx_error'] = vx_err_mean
            result['vy_error'] = vy_err_mean
            result['stationary_acc'] = stationary_acc
        if self.with_occlusion:
            result['occlusion_acc'] = compute_extra_attr_acc_point_level(filtered_gt_df, "occlusion_property")

        if self.with_trajectory:
            minADE_mean, _, _ = compute_error(filtered_gt_df, "minADE")
            minFDE_mean, _, _ = compute_error(filtered_gt_df, "minFDE")
            result["minADE"] = minADE_mean
            result["minFDE"] = minFDE_mean

        if self.with_static:
            result['static_acc'] = compute_extra_attr_acc_point_level(filtered_gt_df, "static_property")

        return result

    @staticmethod
    def cal_trajectory_error(matched_gt_bbox, pred_bbox):
        if (
                hasattr(matched_gt_bbox, "trajectory_X")
                and hasattr(matched_gt_bbox, "trajectory_Y")
                and hasattr(pred_bbox, "trajectory_X_0")
                and hasattr(pred_bbox, "trajectory_Y_0")
        ):
            num_trajectories = pred_bbox.num_trajectories
            all_ADE, all_FDE = [], []
            for traj_idx in range(num_trajectories):
                ADE, FDE = cal_prediction_ADE_FDE(
                    getattr(pred_bbox, "trajectory_X_%d" % traj_idx),
                    getattr(pred_bbox, "trajectory_Y_%d" % traj_idx),
                    matched_gt_bbox.trajectory_X,
                    matched_gt_bbox.trajectory_Y,
                )
                all_ADE.append(ADE)
                all_FDE.append(FDE)
            minADE, minFDE = min(all_ADE), min(all_FDE)
        else:
            minADE, minFDE = 0, 0
        return minADE, minFDE

    @staticmethod
    def is_stationary(bbox, threshold=0.5):
        return (bbox.vx ** 2 + bbox.vy ** 2) ** 0.5 < threshold

    def cal_velocity_error(self, matched_gt_bbox, pred_bbox):
        if (
                hasattr(matched_gt_bbox, "vx")
                and hasattr(matched_gt_bbox, "vy")
                and hasattr(pred_bbox, "vx")
                and hasattr(pred_bbox, "vy")
        ):
            vx_error = abs(pred_bbox.vx - matched_gt_bbox.vx)
            vy_error = abs(pred_bbox.vy - matched_gt_bbox.vy)
            stationary_error = self.is_stationary(pred_bbox) == self.is_stationary(matched_gt_bbox)
        else:
            vx_error, vy_error, stationary_error = 0, 0, 1

        return vx_error, vy_error, stationary_error

    def match_instance(self, pred_bboxes, gt_bboxes):
        gt_covered = [False] * len(gt_bboxes)
        # filter pure radar obj of visualization
        pred_bboxes = list(filter(lambda x: x.category != -999, pred_bboxes))
        pred_bboxes_list = [pred_bbox.to_dict(i) for i, pred_bbox in enumerate(pred_bboxes)]
        gt_bboxes_list = [gt_bbox.to_dict(i) for i, gt_bbox in enumerate(gt_bboxes)]

        match_dist_thres = 5
        match_rel_dist_thres = 0.1
        for pred_i, pred_bbox in enumerate(pred_bboxes):
            matched = False
            matched_dist = 999
            matched_rel_dist = 999
            matched_gt_bbox_idx = -1
            matched_gt_bbox = None
            pred_x, pred_y = pred_bbox.X, pred_bbox.Y
            pred_size = [pred_bbox.L, pred_bbox.W, pred_bbox.H]
            for gt_i, gt_bbox in enumerate(gt_bboxes):
                gt_x, gt_y = gt_bbox.X, gt_bbox.Y
                dist = np.sqrt((gt_x - pred_x) ** 2 + (gt_y - pred_y) ** 2)
                relative_dist = cal_relative_dist_error([pred_x, pred_y], [gt_x, gt_y])
                if (
                        not gt_covered[gt_i]
                        and dist < match_dist_thres
                        and dist < matched_dist
                        and pred_bbox.category == gt_bbox.category
                        and relative_dist < match_rel_dist_thres
                ):
                    matched_gt_bbox_idx = gt_i
                    matched_gt_bbox = gt_bbox
                    matched = True
                    matched_dist = dist
                    matched_rel_dist = relative_dist

            if not matched:
                continue

            matched_gt_size = [matched_gt_bbox.L, matched_gt_bbox.W, matched_gt_bbox.H]
            relative_size_error = cal_relative_size_error(pred_size, matched_gt_size)
            if self.cone_class_id and pred_bbox.category in ast.literal_eval(self.cone_class_id):
                yaw_error = float("naN")
            else:
                yaw_error = cal_yaw_error(pred_bbox.yaw, matched_gt_bbox.yaw)
            metric_dict = {
                'relative_dist_error': matched_rel_dist,
                'relative_size_error': relative_size_error,
                'yaw_error': yaw_error
            }
            if self.with_velocity:
                velocity_error = self.cal_velocity_error(matched_gt_bbox, pred_bbox)
                metric_dict['vx_error'] = velocity_error[0]
                metric_dict['vy_error'] = velocity_error[1]
                metric_dict['stationary_error'] = velocity_error[2]
            if self.with_occlusion:
                metric_dict['occlusion_property'] = cal_extra_attr_property_point_level(pred_bbox.occlusion,
                                                                                        matched_gt_bbox.occlusion)

            if self.with_trajectory:
                minADE, minFDE = self.cal_trajectory_error(matched_gt_bbox, pred_bbox)
                metric_dict['minADE'] = minADE
                metric_dict['minFDE'] = minFDE

            if self.with_static:
                metric_dict['static_property'] = cal_extra_attr_property_point_level(pred_bbox.static,
                                                                                     matched_gt_bbox.static)

            pred_bboxes_list[pred_i] = self.update_matched_instance(
                pred_bboxes_list[pred_i],
                gt_bboxes_list[matched_gt_bbox_idx],
                metric_dict
            )
            gt_bboxes_list[matched_gt_bbox_idx] = self.update_matched_instance(
                gt_bboxes_list[matched_gt_bbox_idx],
                pred_bboxes_list[pred_i],
                metric_dict
            )
            gt_covered[matched_gt_bbox_idx] = True
        return pred_bboxes_list, gt_bboxes_list

    ###################################################
    ################## kpi formatter ##################
    ###################################################

    def format_kpi_per_line(self, kpi_dict):
        new_kpi_dict = {
            'f1': '%.2f' % (kpi_dict['f1'] * 100),
            'recall': '%.2f' % (kpi_dict['recall'] * 100),
            'precision': '%.2f' % (kpi_dict['precision'] * 100),
            'dist(%)': '%.2f' % (kpi_dict['relative_dist_error'] * 100),
            'size(%)': '%.2f' % (kpi_dict['relative_size_error'] * 100),
            'yaw(deg)': '%.2f' % kpi_dict['yaw_error']
        }
        if self.with_velocity:
            new_kpi_dict['vx'] = '%.2f' % kpi_dict['vx_error']
            new_kpi_dict['vy'] = '%.2f' % kpi_dict['vy_error']
            new_kpi_dict['stationary_acc'] = '%.2f' % (kpi_dict['stationary_acc'] * 100)
        if self.with_occlusion:
            new_kpi_dict['occlusion_acc'] = '%.2f' % (kpi_dict['occlusion_acc'] * 100)
        if self.with_trajectory:
            new_kpi_dict['minADE'] = '%.2f' % kpi_dict['minADE']
            new_kpi_dict['minFDE'] = '%.2f' % kpi_dict['minFDE']
        if self.with_static:
            new_kpi_dict['static_acc'] = '%.2f' % (kpi_dict['static_acc'] * 100)

        new_kpi_dict['total_gt'] = str(int(kpi_dict['total_gt']))
        new_kpi_dict['total_pred'] = str(int(kpi_dict['total_pred']))
        return new_kpi_dict

    def format_custom_kpi(self, kpi_dict, is_extra_task=False):
        if not is_extra_task:
            # add an empty line for seperator
            index_name = ['-']
            row_data = [{}]
            # prepare by_distance_vehicle
            for key in kpi_dict['by_distance_vehicle']:
                index_name.append(key)
                row_data.append(self.format_kpi_per_line(kpi_dict['by_distance_vehicle'][key]))
            # add an empty line for seperator
            index_name.append('-')
            row_data.append({})
            # prepare by_distance_vru
            for key in kpi_dict['by_distance_vru']:
                index_name.append(key)
                row_data.append(self.format_kpi_per_line(kpi_dict['by_distance_vru'][key]))
            # add an empty line for seperator
            index_name.append('-')
            row_data.append({})
        else:
            # add an empty line for seperator
            index_name = ['-']
            row_data = [{}]
            if self.cone_class_id:
                # prepare by_distance_cone
                for key in kpi_dict['by_distance_cone']:
                    index_name.append(key)
                    row_data.append(self.format_kpi_per_line(kpi_dict['by_distance_cone'][key]))
                # add an empty line for seperator
                index_name.append('-')
                row_data.append({})
            if self.column_class_id:
                # prepare by_distance_column
                for key in kpi_dict['by_distance_column']:
                    index_name.append(key)
                    row_data.append(self.format_kpi_per_line(kpi_dict['by_distance_column'][key]))
                # add an empty line for seperator
                index_name.append('-')
                row_data.append({})
        # prepare by_yaw
        for key in kpi_dict['by_yaw']:
            index_name.append(key)
            row_data.append(self.format_kpi_per_line(kpi_dict['by_yaw'][key]))
        return index_name, row_data

    def format_kpi(self, kpi_dict, is_extra_task=False):
        # prepare overall
        index_name = ['overall']
        row_data = [self.format_kpi_per_line(kpi_dict['overall'])]
        # add an empty line for seperator
        index_name.append('-')
        row_data.append({})
        # prepare by_category
        for key in kpi_dict['by_category']:
            index_name.append(key)
            row_data.append(self.format_kpi_per_line(kpi_dict['by_category'][key]))
        # prepare custom
        custom_index_name, custom_row_data = self.format_custom_kpi(kpi_dict, is_extra_task)
        index_name += custom_index_name
        row_data += custom_row_data
        # transfer to html
        df = pd.DataFrame(row_data, index=index_name)
        df.index = pd.Index([" " * i if index == '-' else index for i, index in enumerate(df.index)])
        styled_df = df.style \
            .set_table_styles(self.table_styles) \
            .set_properties(**self.style_properties) \
            .format(None, na_rep="-")
        html = styled_df.to_html()
        return html

    def format_conf_threshold(self, conf_threshold_dict, is_extra_task=False):
        new_conf_threshold_dict = {}
        for category_id in conf_threshold_dict:
            if is_extra_task:
                category_name = self.category_extra_id_to_name[category_id]
            else:
                category_name = self.category_id_to_name[category_id]
            new_conf_threshold_dict[category_name] = ['%.2f' % conf_threshold_dict[category_id]]
        df = pd.DataFrame(new_conf_threshold_dict, index=['threshold'])
        styled_df = df.style.set_table_styles(self.table_styles) \
            .set_properties(**self.style_properties)
        html = styled_df.to_html()
        return html

    def format(self, kpi_dict, is_extra_task=False):
        result = ""
        if kpi_dict is None or len(kpi_dict) == 0:
            return result

        if kpi_dict['conf_thres']:
            if is_extra_task:
                conf_threshold_title = f'static obj conf threshold'
            else:
                conf_threshold_title = f'{self.task_name} conf threshold'
            conf_threshold_table = self.format_conf_threshold(kpi_dict['conf_thres'], is_extra_task)
        else:
            conf_threshold_title = None
            conf_threshold_table = None

        if is_extra_task:
            kpi_title = f'static obj kpi'
        else:
            kpi_title = f'{self.task_name} kpi'
        kpi_table = self.format_kpi(kpi_dict, is_extra_task)

        div_html = f"""
            <div class="resizable-table">
            {f"<h3 class='centered-title'>{conf_threshold_title}</h3>" if conf_threshold_title else ""}
            {conf_threshold_table if conf_threshold_table else ""}
            <h3 class="centered-title">{kpi_title}</h3>
            {kpi_table}
            </div>
        """

        return div_html
