import copy
from collections import defaultdict

import numpy as np
import torch
from task.base.builder import POSTPROCESSOR
from util.nms_util import map_nms, clip_segment
from util.nms_util import calculate_corners
from task.base.base_postprocessor import BasePostprocessor
from util.bezier import PiecewiseBezierCurve
from shapely.geometry import LineString


@POSTPROCESSOR.register()
class MapPostprocessor(BasePostprocessor):
    def __init__(self, attributes, config):
        super().__init__(attributes, config)

        '''
        filter_short_curve:
          length_threshold: 5
        smooth_curve:
          num_degree: 3
          threshold: 0.3
        '''
        self.task_config = config['Task']['map']
        self.process_config = self.task_config['postprocessor']
        self.filter_short_curve = self.process_config.get('filter_short_curve', None)
        self.smooth_curve = self.process_config.get('smooth_curve', None)
        if self.smooth_curve is not None:
            self.bezier = PiecewiseBezierCurve(**self.smooth_curve)
        if self.phase == 'training':
            self.filter_short_curve = None
            self.smooth_curve = None

        self.num_pts_per_polyline = self.task_config['head']['num_pts_per_polyline']
        self.category_hm_range = self.attributes['MapCategory'].hm_range
        self.max_reserved_obj = self.task_config['head']['num_polyline']
        self.conf_threshold = self.process_config['conf_threshold']
        self.map_nms_param = self.process_config.get('map_nms_param', None)
        self.category_id_to_name = {}
        for key, value in self.task_config['category_dict'].items():
            self.category_id_to_name[key] = value[0]
        self.lane_func_id_to_name = {}
        if 'MapExtraLanelineFunc' in self.task_config['attribute']:
            for key, value in self.task_config['attribute']['MapExtraLanelineFunc']['extra_attr_category_dict'].items():
                self.lane_func_id_to_name[key] = value[0]
        self.lane_flag_id_to_name = {}
        if 'MapExtraLanelineFlag' in self.task_config['attribute']:
            for key, value in self.task_config['attribute']['MapExtraLanelineFlag']['extra_attr_category_dict'].items():
                self.lane_flag_id_to_name[key] = value[0]
        self.extra_nms_param = defaultdict(dict)
        self.mix_nms_param = defaultdict(dict)
        for category_id, nms_cfg in self.map_nms_param.items():
            if 'extra_nms_cfg' in nms_cfg:
                for extra_name, extra_cfg in nms_cfg['extra_nms_cfg'].items():
                    self.extra_nms_param[extra_name][category_id] = extra_cfg
            if 'mix_nms_cfg' in nms_cfg:
                for cur_name, cur_cfg in nms_cfg['mix_nms_cfg'].items():
                    for sub_name, sub_cfg in cur_cfg.items():
                        self.mix_nms_param[cur_name][sub_name] = sub_cfg
        self.key_point_config = self.task_config['head'].get('key_point_config', {})

    def is_diversion(self, obj):
        return self.category_id_to_name[obj['category']] == 'lane' and 'laneline_func' in obj \
            and 'diversion' in [self.lane_func_id_to_name[func_id] for func_id in obj['laneline_func']]

    def is_double(self, obj):
        return self.category_id_to_name[obj['category']] == 'lane' and 'laneline_flag' in obj \
            and self.lane_flag_id_to_name[obj['laneline_flag']] == 'double'
            
    def is_single(self, obj):
        return self.category_id_to_name[obj['category']] == 'lane' and 'laneline_flag' in obj \
            and self.lane_flag_id_to_name[obj['laneline_flag']] == 'single'

    def get_lane_flag(self, obj):
        sub_lane_flag = ['single', 'double']
        for sub_name in sub_lane_flag:
            method_name = f"is_{sub_name}"
            check_func = getattr(self, method_name)
            if check_func(obj):
                return sub_name
        return None

    def process(self, vector, mask, is_gt, extra_args):
        if not is_gt:
            cls_scores = torch.Tensor(vector[:, 0, self.category_hm_range])
            cls_scores = cls_scores.contiguous().sigmoid()
            scores, labels = torch.max(cls_scores, dim=-1)
            scores, indexs = scores.view(-1).topk(self.max_reserved_obj)
            labels = labels[indexs]
            scores, polyline_index = scores.numpy(), indexs.numpy()
            labels = labels.numpy()
        else:
            polyline_index = []
            labels = []
            scores = []
            cls_scores = vector[:, 0, self.category_hm_range]
            for i in range(len(cls_scores)):
                if (cls_scores[i] == -1).all():
                    # here we can break it instead of continue,
                    # because it's in order when we fill gt to tensors in preprocess.
                    break
                polyline_index.append(i)
                labels.append(np.argmax(cls_scores[i]))
                scores.append(1.0)

        results = []
        vector = vector[polyline_index]
        for i in range(len(vector)):
            obj = {}
            for attr_name, attr_obj in self.attributes.items():
                if attr_name == 'MapCategory':
                    continue
                attr_obj.vector_to_output(vector[i], obj, is_gt, extra_args=None)
            obj['category'] = labels[i]
            obj['conf'] = scores[i]
            if obj['conf'] < self.conf_threshold[obj['category']]:
                continue
            if not is_gt:
                pts = obj['pts']
                if self.filter_short_curve is not None:
                    length_threshold = self.filter_short_curve.get('length_threshold', 0)
                    if np.linalg.norm(pts[1:] - pts[:-1], axis=1).sum() < length_threshold:
                        continue
                if self.smooth_curve is not None:
                    _, smoothed_curve_pts = self.bezier(pts)
                    obj['pts'] = smoothed_curve_pts
            results.append(obj)

        if not is_gt:
            for res in results:
                if self.category_id_to_name[res['category']] in ['arrow', 'stopline', 'speedbump', 'rod']:
                    pts = np.stack([res['pts'][0], res['pts'][-1]])
                    if self.category_id_to_name[res['category']] == 'arrow':
                        pts = clip_segment(pts, 2.5, 6.5)
                    pts = LineString(pts)
                    distances = np.linspace(0, pts.length, self.num_pts_per_polyline[-1])
                    sampled_pts = np.array([list(pts.interpolate(distance).coords) for distance in distances])
                    sampled_pts = sampled_pts.reshape(-1, 2)
                    res['pts'] = sampled_pts

        for res in results:
            if self.category_id_to_name[res['category']] == 'crosswalk':
                C0, C1, C2, C3 = calculate_corners(res['pts'][0], res['pts'][-1], res['crosswalk_wide'])
                pts = np.array([C0, C1, C2, C3])
                res['pts'] = pts

            if res['category'] in self.key_point_config:
                cur_key_point_config = self.key_point_config[res['category']]
                res['pts'] = res['pts'][cur_key_point_config['ids']]
                if 'visibility' in cur_key_point_config:
                    res['visibility'] = res['visibility'][cur_key_point_config['ids']]
            # for slot polygon
            elif self.category_id_to_name[res['category']] == 'slot':
                if 'visibility' in res:
                    res['visibility'] = res['slot_corner_visibility']
                res['pts'] = res['slot_corner_pt'].reshape(-1, 2)

        def need_extra_nms(obj):
            for extra_name in self.extra_nms_param:
                method_name = f"is_{extra_name}"
                if hasattr(self, method_name):
                    check_func = getattr(self, method_name)
                    if check_func(obj):
                        return extra_name
            return None

        if self.map_nms_param is not None and not is_gt:
            if len(self.extra_nms_param) > 0:
                extra_results = defaultdict(list)
                remain_results = []
                for obj in results:
                    extra_name = need_extra_nms(obj)
                    if extra_name is None:
                        if len(self.mix_nms_param) > 0:
                            for cur_name in self.mix_nms_param:
                                obj[cur_name] = getattr(self, f'get_{cur_name}')(obj)
                        remain_results.append(obj)
                    else:
                        extra_results[extra_name].append(obj)
                results = map_nms(remain_results, self.map_nms_param, conf_score_key='conf')
                for extra_name in extra_results:
                    tmp_result = map_nms(extra_results[extra_name], self.extra_nms_param[extra_name],
                                         conf_score_key='conf')
                    results.extend(tmp_result)
            else:
                if len(self.mix_nms_param) > 0:
                    for obj in results:
                        for cur_name in self.mix_nms_param:
                            obj[cur_name] = getattr(self, f'get_{cur_name}')(obj)
                results = map_nms(results, self.map_nms_param, conf_score_key='conf')
        return results
