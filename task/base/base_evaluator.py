import copy
import numpy as np
import pandas as pd
from collections import defaultdict
from task.base.util.eval_util import InstanceInfo
from task.base.util.eval_util import select_dataframe
from task.base.util.eval_util import filter_low_conf
from task.base.util.eval_util import compute_tp_fp_fn
from task.base.util.eval_util import compute_f1


class BaseEvaluator:
    def __init__(self, config, task_name):
        self.config = config
        self.task_name = task_name
        self.task_config = config['Task'][task_name]
        self.evaluator_config = self.task_config['evaluator']
        self.global_config = config['Global']
        self.phase = self.global_config['phase']
        self.search_best_conf = self.phase == 'training'

        self.postprocess_conf_thres = self.task_config['postprocessor']['conf_threshold']
        self.category_id_to_name = {}
        for key, value in self.task_config['category_dict'].items():
            self.category_id_to_name[key] = value[0]

        # for kpi formatter
        self.table_styles = [
            {'selector': 'thead th', 'props': [('background-color', '#f4f4f4'), ('font-weight', 'bold')]},
            {'selector': 'tbody tr:nth-child(even)', 'props': [('background-color', '#f9f9f9')]},
            {'selector': 'tbody tr:hover', 'props': [('background-color', '#f1f1f1')]}
        ]
        self.style_properties = {'text-align': 'center', 'padding': '12px', 'background-color': 'white'}

    def generate_custom_kpi(self, pred_df, gt_df, result):
        raise NotImplementedError

    def compute_metrics(self, filtered_pred_df, filtered_gt_df):
        raise NotImplementedError

    def match_instance(self, pred_instance, gt_instance):
        raise NotImplementedError

    def generate_kpi(self, pred_instance, gt_instance):
        pred_df = pd.DataFrame.from_records(pred_instance)
        gt_df = pd.DataFrame.from_records(gt_instance)
        if 'category' in gt_df:
            gt_df['category'] = gt_df['category'].astype(int)

        pr_dict = None
        if self.search_best_conf:
            conf_thres_dict, pr_dict = self.search_best_conf_for_category(pred_df, gt_df)
            pred_df, gt_df = self.filter_low_conf_for_category(pred_df, gt_df, conf_thres_dict)
        else:
            # list to dict
            conf_thres_dict = {}
            for category_id in self.category_id_to_name:
                conf_thres_dict[category_id] = self.postprocess_conf_thres[category_id]
            pred_df, gt_df = self.filter_low_conf_for_category(pred_df, gt_df, conf_thres_dict)

        pred_df = pred_df.reset_index(drop=True)
        gt_df = gt_df.reset_index(drop=True)

        result = dict()
        result["conf_thres"] = conf_thres_dict
        # eval all
        result["overall"] = self.compute_metrics(pred_df, gt_df)
        # eval by category
        result["by_category"] = {}
        for category_id in self.category_id_to_name:
            filtered_pred_df = select_dataframe(pred_df, "category", category_id)
            filtered_gt_df = select_dataframe(gt_df, "category", category_id)
            category_name = self.category_id_to_name[category_id]
            result["by_category"][category_name] = self.compute_metrics(
                filtered_pred_df, filtered_gt_df
            )

        self.generate_custom_kpi(pred_df, gt_df, result)
        return result, pr_dict

    def process_single_frame(self, pred, gt, extra_args: dict):
        pred_instance, gt_instance = self.dict_to_instance(pred, gt, extra_args)
        if pred_instance or gt_instance:
            matched_pred_instance, matched_gt_instance = self.match_instance(pred_instance, gt_instance)
            return matched_pred_instance, matched_gt_instance
        else:
            return [], []

    def search_best_conf_for_category(self, pred_df, gt_df):
        results = {}
        pr_dict = defaultdict(list)
        for category_id, category_name in self.category_id_to_name.items():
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

    def filter_low_conf_for_category(self, pred_df, gt_df, conf_thres):
        if pred_df.empty or gt_df.empty:
            return pred_df, gt_df
        for category in self.category_id_to_name:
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

    @staticmethod
    def dict_to_instance(pred, gt, extra_args):
        pred_instance = []
        gt_instance = []
        for obj in pred:
            pred_instance.append(InstanceInfo(obj, is_gt=False, extra_args=extra_args))
        for obj in gt:
            gt_instance.append(InstanceInfo(obj, is_gt=True, extra_args=extra_args))
        return pred_instance, gt_instance

    @staticmethod
    def update_matched_instance(instance, matched_instance, metric_dict):
        new_dict = copy.deepcopy(instance)
        new_dict["property"] = "TP"
        for metric_k, metric_v in metric_dict.items():
            new_dict[metric_k] = metric_v

        update_black_list_keys = ["property", "is_gt", "_idx", "filename"]
        for key, value in instance.items():
            if key not in update_black_list_keys:
                new_dict["matched_" + str(key)] = matched_instance.get(key, None)
        return new_dict

    ###################################################
    ################## kpi formatter ##################
    ###################################################

    def format_conf_threshold(self, conf_threshold_dict):
        new_conf_threshold_dict = {}
        for category_id in conf_threshold_dict:
            category_name = self.category_id_to_name[category_id]
            new_conf_threshold_dict[category_name] = ['%.2f' % conf_threshold_dict[category_id]]
        df = pd.DataFrame(new_conf_threshold_dict, index=['threshold'])
        styled_df = df.style.set_table_styles(self.table_styles) \
            .set_properties(**self.style_properties)
        html = styled_df.to_html()
        return html

    def format_kpi_per_line(self, kpi_dict):
        raise NotImplementedError

    def format_custom_kpi(self, kpi_dict):
        raise NotImplementedError

    def format_kpi(self, kpi_dict):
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
        custom_index_name, custom_row_data = self.format_custom_kpi(kpi_dict)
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

    def format(self, kpi_dict):
        result = ""
        if kpi_dict is None or len(kpi_dict) == 0:
            return result

        if kpi_dict['conf_thres']:
            conf_threshold_title = f'{self.task_name} conf threshold'
            conf_threshold_table = self.format_conf_threshold(kpi_dict['conf_thres'])
        else:
            conf_threshold_title = None
            conf_threshold_table = None

        kpi_title = f'{self.task_name} kpi'
        kpi_table = self.format_kpi(kpi_dict)

        div_html = f"""
            <div class="resizable-table">
            {f"<h3 class='centered-title'>{conf_threshold_title}</h3>" if conf_threshold_title else ""}
            {conf_threshold_table if conf_threshold_table else ""}
            <h3 class="centered-title">{kpi_title}</h3>
            {kpi_table}
            </div>
        """

        return div_html
