import numpy as np
import torch
from functools import partial
from util.nms_util import bev_nms
from util.nms_util import bev_let_nms, sat_nms
from util.nms_util import parse_obj_postprocess
from task.base.builder import POSTPROCESSOR
from task.base.base_postprocessor import BasePostprocessor


@POSTPROCESSOR.register()
class ObstaclePostprocessor(BasePostprocessor):
    def __init__(self, attributes, config):
        super().__init__(attributes, config)

        self.task_config = config['Task']['obstacle']
        self.process_config = self.task_config['postprocessor']
        bev_nms_type = self.process_config['bev_nms_type']
        assert bev_nms_type in ['iou', 'sat', 'none']
        if bev_nms_type == 'iou':
            self.bev_nms_func = partial(
                bev_nms,
                front=self.front,
                right=self.right,
                bev_h_resolution=self.bev_h_resolution,
                bev_w_resolution=self.bev_w_resolution,
                iou_threshold=self.process_config['iou_threshold'],
                conf_score_key='conf',
                parse_obj_func=parse_obj_postprocess
            )
        elif bev_nms_type == 'sat':
            bev_nms_obj_scale = self.process_config['sat_nms_obj_scale']
            self.bev_nms_func = partial(
                sat_nms,
                conf_score_key='conf',
                parse_obj_func=parse_obj_postprocess,
                obj_scale=bev_nms_obj_scale)
        else:
            self.bev_nms_func = None

        use_let_nms = self.process_config['use_let_nms']
        if use_let_nms:
            let_nms_params = self.process_config['let_nms_params']
            let_nms_agnostic = self.process_config['let_nms_agnostic']
            assert len(let_nms_params) == len(self.task_config['category_dict'])
            self.let_nms_func = partial(
                bev_let_nms,
                conf_score_key='conf',
                let_nms_params=let_nms_params,
                agnostic=let_nms_agnostic,
                parse_obj_func=parse_obj_postprocess
            )
        else:
            self.let_nms_func = None

        self.n_class = self.attributes['ObstacleCategory'].hm_number
        self.category_hm_range = self.attributes['ObstacleCategory'].hm_range
        self.max_reserved_obj = self.process_config['max_reserved_obj']
        self.conf_threshold = self.process_config['conf_threshold']
        if 'roi' in self.task_config:
            self.left, self.front, self.right, self.back = self.task_config['roi']

    def process(self, vector, mask, is_gt, extra_args):
        results = []
        if not is_gt:
            cls_scores = torch.Tensor(vector[:, self.category_hm_range])
            cls_scores = cls_scores.contiguous().sigmoid()
            scores, indexs = cls_scores.view(-1).topk(self.max_reserved_obj)
            scores, indexs = scores.numpy(), indexs.numpy()
            labels = indexs % self.n_class
            bbox_index = indexs // self.n_class
        else:
            bbox_index = []
            labels = []
            scores = []
            cls_scores = vector[:, self.category_hm_range]
            for i in range(len(cls_scores)):
                if (cls_scores[i] == -1).all():
                    # here we can break it instead of continue,
                    # because it's in order when we fill gt to tensors in preprocess.
                    break
                bbox_index.append(i)
                labels.append(np.argmax(cls_scores[i]))
                scores.append(1.0)
        vector = vector[bbox_index]
        mask = mask[bbox_index]
        for i in range(len(vector)):
            obj = {}
            for attr_name, attr_obj in self.attributes.items():
                if attr_name == 'ObstacleCategory':
                    continue
                extra_args = {'mask': mask[i]}
                attr_obj.vector_to_output(vector[i], obj, is_gt, extra_args=extra_args)

            obj['category'] = labels[i]
            obj['conf'] = scores[i]
            if obj['conf'] < self.conf_threshold[obj['category']]:
                continue
            location = obj.pop('location')
            obj['X'], obj['Y'] = float(location[0]), float(location[1])
            if not (self.back <= obj['X'] <= self.front and self.right <= obj['Y'] <= self.left):
                continue
            results.append(obj)
        if not is_gt:
            if self.bev_nms_func is not None:
                results = self.bev_nms_func(results)
            if self.let_nms_func is not None:
                results = self.let_nms_func(results)
        return results
