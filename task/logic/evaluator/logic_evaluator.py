import numpy as np
import pandas as pd
from task.base.base_evaluator import BaseEvaluator
from task.base.builder import EVALUATOR
from task.base.util.eval_util import cal_prediction_ADE_FDE
from task.base.util.eval_util import compute_error, compute_error2
from task.base.util.eval_util import ordered_angle_distance


@EVALUATOR.register()
class LogicEvaluator(BaseEvaluator):
    def __init__(self, kpi_formatter, task_config):
        super().__init__(kpi_formatter, task_config)
        self.planner_time_interval = 0.1
        self.window_size = 1. # sec

    def generate_custom_kpi(self, pred_df, gt_df, result):
        pass

    def compute_metrics(self, filtered_pred_df, filtered_gt_df):
        result = {}
        minADE_mean, _, _ = compute_error(filtered_gt_df, "minADE")
        minFDE_mean, _, _ = compute_error(filtered_gt_df, "minFDE")
        Acc_GT_mean, _, _ = compute_error(filtered_gt_df, "Acc_GT")
        Jerk_GT_mean, _, _ = compute_error(filtered_gt_df, "Jerk_GT")
        lat_acc_gt_mean, _, _ = compute_error(filtered_gt_df, "lat_acc_gt")
        Acc_Pred_mean, _, _ = compute_error(filtered_gt_df, "Acc_Pred")
        Jerk_Pred_mean, _, _ = compute_error(filtered_gt_df, "Jerk_Pred")
        LatAcc_Pred_mean, _, _ = compute_error(filtered_gt_df, "LatAcc_Pred")
        angle_dist_mean, _, _ = compute_error(filtered_gt_df, "angle_dist")
        result["minADE"] = minADE_mean
        result["minFDE"] = minFDE_mean
        result["Acc_GT"] = Acc_GT_mean
        result["Jerk_GT"] = Jerk_GT_mean
        result["LatAcc_GT"] = lat_acc_gt_mean
        result["Acc_Pred"] = Acc_Pred_mean
        result["Jerk_Pred"] = Jerk_Pred_mean
        result["LatAcc_Pred"] = LatAcc_Pred_mean
        result["angle_dist"] = angle_dist_mean

        for name in filtered_gt_df.keys():
            if name.startswith("top_"):
                name_metric, _, _ = compute_error2(filtered_gt_df, name)
                result[name] = name_metric
        return result

    def match_instance(self, pred_bboxes, gt_bboxes):
        pred_bboxes_list = [pred_bbox.to_dict(i) for i, pred_bbox in enumerate(pred_bboxes)]
        gt_bboxes_list = [gt_bbox.to_dict(i) for i, gt_bbox in enumerate(gt_bboxes)]
        for pred_i, (gt_bbox, pred_bbox) in enumerate(zip(gt_bboxes, pred_bboxes)):
            matched_gt_bbox_idx = pred_i
            minADE, minFDE = self.cal_trajectory_error(gt_bbox, pred_bbox)
            acc_gt, jerk_gt, lat_acc_gt = self.cal_trajectory_dynamics(gt_bbox, is_gt=True)
            acc_pred, jerk_pred, lat_acc_pred = self.cal_trajectory_dynamics(pred_bbox)
            metric_dict = {
                'minADE': minADE,
                'minFDE': minFDE,
                'Acc_GT': acc_gt,
                'Jerk_GT': jerk_gt,
                'LatAcc_GT': lat_acc_gt,
                'Acc_Pred': acc_pred,
                'Jerk_Pred': jerk_pred,
                'LatAcc_Pred': lat_acc_pred
            }
            detail_metric = self.cal_trajectory_error2(gt_bbox, pred_bbox)
            for topk in range(len(detail_metric)):
                for i in range(len(detail_metric[topk])):
                    name = f"top_{topk}_{i+1}s"
                    metric_dict.update({f"{name}_ade" : detail_metric[topk][i][0]})
                    metric_dict.update({f"{name}_fde" : detail_metric[topk][i][1]})

            angle_dist = self.cal_angle_dist(pred_bbox, gt_bbox)
            metric_dict.update({"angle_dist": angle_dist})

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

        return pred_bboxes_list, gt_bboxes_list

    @staticmethod
    def cal_trajectory_error2(matched_gt_bbox, pred_bbox):
        try:
            if (
                    hasattr(matched_gt_bbox, "trajectory_X")
                    and hasattr(matched_gt_bbox, "trajectory_Y")
                    and hasattr(pred_bbox, "trajectory_X_0")
                    and hasattr(pred_bbox, "trajectory_Y_0")
            ):
                gt_traj_x = getattr(matched_gt_bbox, "trajectory_X")
                gt_traj_y = getattr(matched_gt_bbox, "trajectory_Y")
                gt_x = np.array(gt_traj_x)[..., None]
                gt_y = np.array(gt_traj_y)[..., None]
                gt_traj = np.hstack((gt_x, gt_y))
                gt_traj_mask = ~((gt_traj[:, 0] == -999) & (gt_traj[:, 1] == -999))
                gt_traj_len = gt_traj_mask.sum()
                num_trajectories = pred_bbox.num_trajectories
                pred_trajs = []
                pred_probs = []
                for traj_idx in range(num_trajectories):
                    pred_x = getattr(pred_bbox, "trajectory_X_%d" % traj_idx)
                    pred_y = getattr(pred_bbox, "trajectory_Y_%d" % traj_idx)
                    prob = getattr(pred_bbox, "trajectory_conf")[traj_idx]
                    pred_x = np.array(pred_x)[..., None]
                    pred_y = np.array(pred_y)[..., None]
                    pred_traj = np.hstack((pred_x, pred_y))
                    pred_trajs.append(pred_traj)
                    pred_probs.append(prob)

                sorted_pairs = sorted(zip(pred_probs, pred_trajs), reverse=True)
                sorted_pred_trajs = []
                for prob, traj in sorted_pairs:
                    sorted_pred_trajs.append(traj)
                topk_metric = []
                for topk in range(len(sorted_pred_trajs)):
                    pred_topk_traj = sorted_pred_trajs[topk]
                    distances = np.linalg.norm(pred_topk_traj - gt_traj, axis=1)
                    idxes = [(i+1)*10-1 for i in range(gt_traj.shape[0] // 10)]
                    ade_fde = []
                    for i, idx in enumerate(idxes):
                        if idx >= gt_traj_len:
                            ade = -1
                            fde = -1
                        else:
                            ade = np.mean(distances[:(idx+1)])
                            fde = distances[idx]
                        ade_fde.append([ade, fde])
                    topk_metric.append(ade_fde)
                return topk_metric
            else:
                return []
        except:
            print("cal_trajectory_error2.")
            return []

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

    def cal_trajectory_dynamics(self, trajectory_obj, is_gt=False):
        """ 计算轨迹每个点的v、a、j(x、y、xy)，使用滑动平均计算速度 """
        time_interval = self.planner_time_interval
        win_num = int(self.window_size / self.planner_time_interval)
        if not is_gt:
            trajectory_conf = getattr(trajectory_obj, 'trajectory_conf')
            top1_traj_idx = np.argmax(trajectory_conf)
            trajectory_X = getattr(trajectory_obj, 'trajectory_X_%d' % top1_traj_idx)
            trajectory_Y = getattr(trajectory_obj, 'trajectory_Y_%d' % top1_traj_idx)
        else:
            trajectory_X = getattr(trajectory_obj, 'trajectory_X')
            trajectory_Y = getattr(trajectory_obj, 'trajectory_Y')

        traj = np.stack([trajectory_X, trajectory_Y], axis=-1)
        velocity = (traj[win_num:]-traj[:-win_num]) / self.window_size
        velocity_norm = np.linalg.norm(velocity, axis=1)
        accel = (velocity[1:] - velocity[:-1]) / time_interval
        jerk = (accel[1:] - accel[:-1]) / time_interval

        # long acc and jerk
        v_x, v_y = velocity[:, 0], velocity[:, 1]
        theta = np.arctan2(v_y, v_x)
        lon_speed = v_x * np.cos(theta) + v_y * np.sin(theta)
        accel_norm = np.diff(lon_speed) / time_interval
        jerk_norm = np.diff(lon_speed, n=2) / time_interval

        """ Lat_Acc = (velocity_norm ^2)/curvature """
        R = self._calculate_R_v2(traj)
        Lat_Acc = velocity_norm**2 / R

        return np.mean(np.abs(accel_norm)), np.mean(np.abs(jerk_norm)), np.mean(np.abs(Lat_Acc))

    def _calculate_R_v2(self, traj):
        '''计算曲率方式2:利用局部点拟合圆'''
        win_num = int(self.window_size / self.planner_time_interval)
        radius = []

        traj_use = traj[int(win_num/2) - 2 : -int(win_num/2) + 2]
        for i in range(2, len(traj_use)-2):
            # 取三个点
            p1, p2, p3 = traj_use[i-2], traj_use[i], traj_use[i+2]
            area = 0.5 * np.abs(p1[0]*p2[1] + p2[0]*p3[1] + p3[0]*p1[1] - p1[1]*p2[0] - p2[1]*p3[0] - p3[1]*p1[0])
            # 各边长
            a = np.linalg.norm(p2 - p1)
            b = np.linalg.norm(p3 - p2)
            c = np.linalg.norm(p3 - p1)
            # 曲率半径
            r = (a * b * c) / (4.0 * area)
            radius.append(r)
        return np.array(radius)

    ###################################################
    ################## kpi formatter ##################
    ###################################################

    def format_kpi_per_line(self, kpi_dict):
        new_kpi_dict = {
            'minADE m(↓)': '%.2f' % (kpi_dict['minADE']),
            'minFDE m(↓)': '%.2f' % (kpi_dict['minFDE']),
            'Acc_GT m/s^2(↓)': '%.2f' % (kpi_dict['Acc_GT']),
            'Acc_Pred m/s^2(↓)': '%.2f' % (kpi_dict['Acc_Pred']),
            'Jerk_GT m/s^3(↓)': '%.2f' % (kpi_dict['Jerk_GT']),
            'Jerk_Pred m/s^3(↓)': '%.2f' % (kpi_dict['Jerk_Pred']),
            'LatAcc_GT m/s^2(↓)': '%.2f' % (kpi_dict['LatAcc_GT']),
            'LatAcc_Pred m/s^2(↓)': '%.2f' % (kpi_dict['LatAcc_Pred']),
            'angle_dist': '%.2f' % (kpi_dict['angle_dist'])
        }
        for name in kpi_dict.keys():
            if name.startswith("top_"):
                new_kpi_dict.update({name : f"{kpi_dict[name]:.2f}"})
        return new_kpi_dict

    def generate_kpi(self, pred_instance, gt_instance):
        pred_df = pd.DataFrame.from_records(pred_instance)
        gt_df = pd.DataFrame.from_records(gt_instance)
        pr_dict = None
        result = dict()
        result["conf_thres"] = False
        result["overall"] = self.compute_metrics(pred_df, gt_df)
        return result, pr_dict

    def format_kpi(self, kpi_dict):
        # prepare overall
        index_name = ['overall']
        row_data = [self.format_kpi_per_line(kpi_dict['overall'])]
        # transfer to html
        df = pd.DataFrame(row_data, index=index_name)
        df.index = pd.Index([" " * i if index == '-' else index for i, index in enumerate(df.index)])
        styled_df = df.style \
            .set_table_styles(self.table_styles) \
            .set_properties(**self.style_properties) \
            .format(None, na_rep="-")
        html = styled_df.to_html()
        return html

    def format(self, kpi_dict):
        result = ""
        if kpi_dict is None or len(kpi_dict) == 0:
            return result

        kpi_title = f'{self.task_name} kpi'
        kpi_table = self.format_kpi(kpi_dict)

        conf_threshold_title = None
        conf_threshold_table = None
        div_html = f"""
            <div class="resizable-table">
            {f"<h3 class='centered-title'>{conf_threshold_title}</h3>" if conf_threshold_title else ""}
            {conf_threshold_table if conf_threshold_table else ""}
            <h3 class="centered-title">{kpi_title}</h3>
            {kpi_table}
            </div>
        """

        return div_html

    def cal_angle_dist(self, pred_bbox, gt_bbox):
        trajectory_conf = getattr(pred_bbox, "trajectory_conf")
        top1_traj_idx = np.argmax(trajectory_conf)
        pred_traj_x = getattr(pred_bbox, "trajectory_X_%d" % top1_traj_idx)
        pred_traj_y = getattr(pred_bbox, "trajectory_Y_%d" % top1_traj_idx)
        pred_x = np.array(pred_traj_x)[..., None]
        pred_y = np.array(pred_traj_y)[..., None]
        pred_traj = np.hstack((pred_x, pred_y))

        gt_traj_x = getattr(gt_bbox, "trajectory_X")
        gt_traj_y = getattr(gt_bbox, "trajectory_Y")
        gt_x = np.array(gt_traj_x)[..., None]
        gt_y = np.array(gt_traj_y)[..., None]
        gt_traj = np.hstack((gt_x, gt_y))

        angle_dist = ordered_angle_distance(gt_traj, pred_traj)
        return angle_dist
