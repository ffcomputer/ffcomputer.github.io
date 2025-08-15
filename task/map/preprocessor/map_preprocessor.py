import copy
import numpy as np
from collections import defaultdict
from task.base.builder import PREPROCESSOR
from task.base.base_preprocessor import BasePreprocessor
from task.base.util.head_util import vcs_to_img
from task.map.preprocessor.map_preprocess_driving import MapPreprocessDriving
from task.map.preprocessor.map_preprocess_parking import MapPreprocessParking
from task.map.preprocessor.map_preprocess_prior import MapPreprocessPrior
from task.map.preprocessor.map_preprocess_seg import rasterize
from task.map.preprocessor.map_preprocess_prior import MAX_MAP_PRIOR_OBJS


@PREPROCESSOR.register()
class MapPreprocessor(BasePreprocessor):
    def __init__(self, attributes, config):
        super().__init__(attributes, config)

        self.task_config = config['Task']['map']
        self.category_filter = []
        for _, categories in self.task_config['category_dict'].items():
            self.category_filter += categories

        self.num_polyline = self.task_config['head']['num_polyline']
        self.enable_visibility = 'MapExtraVisibility' in self.task_config['attribute']
        self.preprocessor_config = self.task_config['preprocessor']
        if 'MapExtraSlotRod' in self.task_config['attribute'] and 'rod' not in self.category_filter:
            self.category_filter.append('rod')
        if 'MapExtraSlotLock' in self.task_config['attribute'] and 'lock' not in self.category_filter:
            self.category_filter.append('lock')
        if 'MapExtraLanelineFunc' in self.task_config['attribute'] and 'diversion' not in self.category_filter:
            attr_category_dict = self.task_config['attribute']['MapExtraLanelineFunc']['extra_attr_category_dict']
            for _, value in attr_category_dict.items():
                if 'diversion' in value:
                    self.category_filter.append('diversion')
                    break
        if self.enable_visibility:
            thres_visibility = self.task_config['attribute']['MapExtraVisibility']['thres']
            self.method_visibility = self.task_config['attribute']['MapExtraVisibility']['method']
        else:
            thres_visibility = None
        self.num_pts_per_polyline = self.task_config['head']['num_pts_per_polyline']
        tmp_key_point_config = self.task_config['head'].get('key_point_config', {})
        key_point_config = {}
        for key, value in self.task_config['category_dict'].items():
            if key in tmp_key_point_config:
                key_point_config[value[0]] = tmp_key_point_config[key]

        self.point_level_attribute_dict = defaultdict(list)
        for attr_name, attr_obj in self.attributes.items():
            if hasattr(attr_obj, 'extra_label_key') and hasattr(attr_obj, 'for_category_id'):
                self.point_level_attribute_dict[attr_obj.for_category_id].append(attr_obj.extra_label_key)
        self.with_map_prior = self.task_config['head']['with_map_prior']
        if self.preprocessor_config['type'] == 'parking':
            self.preprocess_pipeline = MapPreprocessParking(self.task_config['category_dict'],
                                                            self.point_level_attribute_dict,
                                                            enable_visibility=self.enable_visibility,
                                                            thres_visibility=thres_visibility,
                                                            num_pts_per_polyline=self.num_pts_per_polyline,
                                                            key_point_config=key_point_config,
                                                            front=self.front, back=self.back,
                                                            left=self.left, right=self.right,
                                                            seg_raw_range=self.seg_raw_range)
        else:
            self.preprocess_pipeline = MapPreprocessDriving(self.task_config['category_dict'],
                                                            self.point_level_attribute_dict,
                                                            enable_visibility=self.enable_visibility,
                                                            thres_visibility=thres_visibility,
                                                            num_pts_per_polyline=self.num_pts_per_polyline,
                                                            key_point_config=key_point_config,
                                                            front=self.front, back=self.back,
                                                            left=self.left, right=self.right)

        if self.with_map_prior:

            self.max_prior_type_num = self.task_config['head']['max_prior_type_num']
            self.map_prior_dim = self.task_config['head']['map_prior_dim']
            self.prior_category_name_to_id = {}
            for key, value in self.task_config['category_dict'].items():
                for v in value:
                    self.prior_category_name_to_id[v] = key

            self.prior_type_name_to_id = defaultdict(dict)
            for attr, attr_config in self.task_config['attribute'].items():
                if attr.endswith('Type') and 'extra_attr_category_dict' in attr_config:
                    for_category_id = attr_config['for_category_id']
                    for key, value in attr_config['extra_attr_category_dict'].items():
                        for v in value:
                            self.prior_type_name_to_id[for_category_id][v] = key
            self.preprocess_prior_pipeline = MapPreprocessPrior(self.task_config['category_dict'],
                                                                self.point_level_attribute_dict,
                                                                num_pts_per_polyline=self.num_pts_per_polyline,
                                                                front=self.front, back=self.back,
                                                                left=self.left, right=self.right)

        self.aux_seg = self.task_config['head'].get('aux_seg', None)
        self.output_seg = self.task_config['head'].get('output_seg', None)
        seg_head_type = self.task_config['head'].get('seg_head_type', 'None')
        self.use_seg_head = seg_head_type.lower() != 'none'
        if self.use_seg_head:
            assert self.aux_seg is not None or self.output_seg is not None
        grid_resolution = self.global_config['bev_grid_resolution']
        upsample = self.global_config['bev_upsample']
        self.grid_resolution = (grid_resolution[0] / upsample, grid_resolution[1] / upsample)

    def process(self, label_json, extra_args):
        preprocess_result = {}
        max_obj = self.num_polyline
        hm = -1 * np.ones((max_obj, self.num_pts_per_polyline[-1], self.total_hm_numbers))
        mask = np.zeros((max_obj, self.num_pts_per_polyline[-1], self.total_hm_numbers))

        objs = []
        for obj in label_json["map_label"]:
            category = obj["category"]
            if category not in self.category_filter:
                continue
            objs.append(obj)

        objs = self.preprocess_pipeline(objs, extra_args)
        if self.use_seg_head:
            gt_semantic_mask, gt_pv_semantic_mask, gt_output_seg = rasterize(objs, extra_args,
                                                                             self.aux_seg,
                                                                             self.output_seg,
                                                                             self.config,
                                                                             self.front, self.back,
                                                                             self.left, self.right,
                                                                             self.grid_resolution)
            preprocess_result.update({
                'gt_bev_seg_mask': gt_semantic_mask,
                'gt_pv_seg_mask': gt_pv_semantic_mask,
                'gt_output_seg': gt_output_seg
            })

        obj_idx = 0
        for obj in objs:
            if obj_idx >= max_obj:
                # in fact, max_obj is big enough to hold all objects
                # so here is only a sanity check
                break
            for attr_name, attr_obj in self.attributes.items():
                attr_obj.label_to_vector(obj, hm, mask, obj_idx, extra_args=None)

            obj_idx += 1

        preprocess_result.update({'hm': hm, 'mask': mask})

        if self.with_map_prior:
            self.num_prior_polyline = self.task_config['head']['num_prior_polyline']
            num_categories = len(self.task_config['category_dict'])
            pt_prior = np.zeros((self.num_prior_polyline, self.num_pts_per_polyline[-1] * 2))
            category_prior = np.zeros((self.num_prior_polyline, num_categories + 1))
            type_prior = np.zeros((self.num_prior_polyline, self.max_prior_type_num + 1))
            raw_map_prior = extra_args['map_prior']
            map_prior_objs = self.preprocess_prior_pipeline(raw_map_prior, extra_args)
            map_prior_objs.sort(key=lambda obj: 0 if obj['category'] in self.prior_category_name_to_id else 1)
            for idx, map_prior_obj in enumerate(map_prior_objs):
                if idx >= self.num_prior_polyline:
                    break
                cat_id = self.prior_category_name_to_id.get(map_prior_obj["category"], num_categories)
                category_prior[idx, cat_id] = 1
                pts = vcs_to_img(map_prior_obj['pts'][:, :2], [self.left, self.front, self.right, self.back])
                pt_prior[idx, :] = pts.reshape(-1)
                type_id = self.prior_type_name_to_id[cat_id].get(map_prior_obj["type"])
                assert type_id is None or type_id < self.max_prior_type_num, f"type id : {type_id} exceeds max type num: {self.max_prior_type_num}"
                type_id = self.max_prior_type_num if type_id is None else type_id
                type_prior[idx, type_id] = 1

            map_prior = np.concatenate([category_prior, pt_prior, type_prior], axis=-1)
            assert map_prior.shape[1] == self.map_prior_dim
            real_map_prior_num = min(len(map_prior_objs), MAX_MAP_PRIOR_OBJS)
            map_prior[real_map_prior_num:] = -999
            map_prior_query_mask = ~np.all(map_prior == -999, axis=-1)
            preprocess_result.update(
                {'map_prior': map_prior, 'map_prior_pts': pt_prior, 'map_prior_query_mask': map_prior_query_mask})

        return preprocess_result

    def adapt_target(self, data_dict):
        assert 'label' in data_dict and isinstance(data_dict['label'], dict)
        assert 'mask' in data_dict and isinstance(data_dict['mask'], dict)
        assert 'valid' in data_dict and isinstance(data_dict['valid'], dict)
        task_name = 'map'
        task_label_dict = {}
        task_mask_dict = {}
        task_label_list = []
        task_mask_list = []
        task_map_prior_list = []
        task_seg_mask_list = []
        task_pv_seg_mask_dict = defaultdict(list)
        task_output_seg_mask_list = []
        task_label_prior_list = []
        task_prior_pts_list = []
        task_prior_query_mask_list = []

        for t_idx, cur_time_label in enumerate(data_dict[f'{task_name}_labels']):
            extra_args = {
                'frame_idx': t_idx,
                'calibration': copy.deepcopy(data_dict['adjusted_calibration']),
                'image': data_dict['image'],
                'metadata': data_dict['metadata'],
            }
            if self.enable_visibility:
                if 'vismask' in self.method_visibility:
                    freespace_label = data_dict['freespace_labels'][t_idx]['freespace_label']['gt_bev_freespace']
                    vismask = np.array(freespace_label)[..., 1]
                    extra_args['vismask'] = vismask
                if 'obstacle' in self.method_visibility:
                    extra_args['obstacle_objs'] = data_dict['obstacle_labels'][t_idx]['obstacle_label']

            if self.with_map_prior:
                extra_args['map_prior'] = data_dict['map_prior_labels'][t_idx]['map_prior_label']

            preprocess_dict = self.process(cur_time_label, extra_args)
            task_label_list.append(preprocess_dict['hm'])
            task_mask_list.append(preprocess_dict['mask'])
            if self.with_map_prior:
                task_map_prior_list.append(preprocess_dict['map_prior'])
                task_prior_pts_list.append(preprocess_dict['map_prior_pts'])
                task_prior_query_mask_list.append(preprocess_dict['map_prior_query_mask'])

            if self.use_seg_head:
                if 'bev_seg' in self.aux_seg:
                    task_seg_mask_list.append(preprocess_dict['gt_bev_seg_mask'])
                if 'pv_seg' in self.aux_seg:
                    for key, value in preprocess_dict['gt_pv_seg_mask'].items():
                        task_pv_seg_mask_dict[key].append(value)
                if self.output_seg is not None:
                    task_output_seg_mask_list.append(preprocess_dict['gt_output_seg'])

        if len(task_label_prior_list) > 0:
            task_label_dict['map_prior'] = np.stack(task_label_prior_list)
        if len(task_prior_pts_list) > 0:
            task_label_dict['map_prior_pts'] = np.stack(task_prior_pts_list)
        if len(task_prior_query_mask_list) > 0:
            task_label_dict['map_prior_query_mask'] = np.stack(task_prior_query_mask_list)

        if len(task_seg_mask_list) > 0:
            task_label_dict['gt_bev_seg_mask'] = np.stack(task_seg_mask_list)
        if len(task_pv_seg_mask_dict) > 0:
            for key, value in task_pv_seg_mask_dict.items():
                if len(value) > 0:
                    task_pv_seg_mask_dict[key] = np.stack(value)
            task_label_dict['gt_pv_seg_mask'] = task_pv_seg_mask_dict
        if len(task_output_seg_mask_list) > 0:
            task_label_dict['gt_output_seg'] = np.stack(task_output_seg_mask_list)

        task_label_dict['label'] = np.stack(task_label_list)
        task_mask_dict['mask'] = np.stack(task_mask_list)
        data_dict['label'][task_name] = task_label_dict
        data_dict['mask'][task_name] = task_mask_dict
        if self.with_map_prior:
            data_dict['map_prior'] = np.stack(task_map_prior_list)
            data_dict['map_prior_pts'] = np.stack(task_prior_pts_list)
            data_dict['map_prior_query_mask'] = np.stack(task_prior_query_mask_list)

        if f'{task_name}_valids' in data_dict:
            valids = np.array(data_dict[f'{task_name}_valids'])
        else:
            valids = np.ones(len(task_label_list))
        data_dict['valid'][task_name] = {'valid': valids.astype(np.float32)}
