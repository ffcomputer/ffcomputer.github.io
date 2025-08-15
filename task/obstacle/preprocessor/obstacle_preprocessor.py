import numpy as np
import torch
from dataset.util.calibration import rotateMatrixToEulerAngles
from task.map.preprocessor.map_preprocess_utils import crop, dialate_mask, get_visibilty_by_vismask
from util.nms_util import bev_nms
from util.nms_util import parse_obj_preprocess
from task.base.builder import PREPROCESSOR
from task.base.base_preprocessor import BasePreprocessor
from task.base.util.head_util import vcs_to_img
from util.radar_util import get_radar_objs
from util.radar_util import MAX_RADAR_GT_OBJS
from util.radar_util import RADAR_ATTR_LEN


@PREPROCESSOR.register()
class ObstaclePreprocessor(BasePreprocessor):
    def __init__(self, attributes, config):
        super().__init__(attributes, config)

        self.task_config = config['Task']['obstacle']
        self.extra_task = self.task_config.get('extra_task', {})
        self.category_filter = []
        for _, categories in self.task_config['category_dict'].items():
            self.category_filter += categories
        if 'ObstacleTrajectory' in attributes:
            self.with_trajectory =  True
            self.num_future_frames = attributes['ObstacleTrajectory'].num_future_frames
        else:
            self.with_trajectory =  False

        self.dialate_kernel_config = {}
        for extra_task_config in self.extra_task.values():
            if 'dialate_kernel' in extra_task_config:
                for c_id in extra_task_config['class_id']:
                    for category in self.task_config['category_dict'][c_id]:
                        self.dialate_kernel_config[category] = extra_task_config['dialate_kernel']

        # override roi if it is set in task_config
        if 'roi' in self.task_config:
            self.left, self.front, self.right, self.back = self.task_config['roi']
        self.with_radar_prior = self.task_config['head']['with_radar_prior']
        self.filter_static_obstacle_by_vismask = self.task_config['filter_static_obstacle_by_vismask']

    def process(self, label_json, extra_args):
        if extra_args is None:
            extra_args = {}
        data_return = {}
        max_obj = self.task_config['head']['num_queries']
        hm = -1 * np.ones((max_obj, self.total_hm_numbers))
        mask = np.zeros((max_obj, self.total_hm_numbers))

        obj_idx = 0
        gt_track_id = np.full((max_obj, 1), -1)
        extra_args.update({"instance_id": gt_track_id})
        extra_args.update({"track_id_dict": {}})

        if self.extra_task and self.filter_static_obstacle_by_vismask:
            vismask = extra_args['vismask']
            assert vismask.shape == (2048, 1600)
            crop_range = [self.left, self.front, self.right, self.back]
            crop_mask, resolution = crop(vismask, self.seg_raw_range, crop_range, return_resolution=True)
            dilated_mask_dict = {}

        for obj in label_json['obstacle_label']:
            if self.should_drop_gt(obj, obj_idx, max_obj):
                continue

            # static_obstacle satisfies 'pts' in obj while dynamic obstacle does not
            if self.extra_task and self.filter_static_obstacle_by_vismask and 'pts' in obj:
                dialate_kernel = self.dialate_kernel_config[obj['category']]
                if dialate_kernel not in dilated_mask_dict:
                    dilated_mask_dict[dialate_kernel] = dialate_mask(crop_mask, dialate_kernel, 0)
                visibility = get_visibilty_by_vismask(obj['pts'], dilated_mask_dict[dialate_kernel], crop_range,
                                                      resolution)
                if np.all(visibility <= 0):
                    continue

            for _, attr_obj in self.attributes.items():
                attr_obj.label_to_vector(obj, hm, mask, obj_idx, extra_args=extra_args)
                extra_args["instance_id"][obj_idx] = obj['track_id']
            obj_idx += 1

        if self.with_trajectory:
            self.get_trajectory_xy(hm, mask, extra_args['flows'], extra_args['frame_idx'],
                                   extra_args['prediction_label'], extra_args['track_id_dict'])

        if 'valid' in extra_args and extra_args['valid'] < 0:
            for idx, extra_task_config in enumerate(self.extra_task.values()):
                if (-extra_args['valid']) & (1 << idx):
                    class_id = extra_task_config['class_id']
                    mask[:, class_id] = -1

        if extra_args is not None:
            data_return.update(extra_args)

        data_return['hm'] = hm
        data_return['mask'] = mask
        data_return['obj_size'] = obj_idx
        return data_return

    def get_trajectory_xy(self, hm, mask, flows, frame_idx, prediction_label, track_id_dict):
        for future_idx in range(len(prediction_label)):
            if future_idx == 0:
                cum_flow = torch.Tensor(flows[frame_idx])
            else:
                cum_flow = cum_flow @ torch.Tensor(flows[frame_idx + future_idx])
            thetas = rotateMatrixToEulerAngles(cum_flow)
            av_cum_yaw = thetas[2]
            for obj in prediction_label[future_idx]['obstacle_label']:
                track_id = obj['track_id']
                if track_id not in track_id_dict:
                    continue
                X, Y, Z = obj['location']
                yaw = obj['yaw']
                ego_point = np.array([[X, Y, Z, 1]])
                ego_point_T = torch.Tensor(ego_point.T)
                aligned_point = cum_flow @ ego_point_T
                aligned_XY = aligned_point.T.numpy()[0, :2]
                if not (self.back <= aligned_XY[0] <= self.front and self.right <= aligned_XY[1] <= self.left):
                    continue

                XY = aligned_XY # scene-centric
                anchor_XY = track_id_dict[track_id]['trajectory_pts'][:2]
                XY_minus_anchor = XY - anchor_XY
                yaw_vcs = yaw + av_cum_yaw
                yaw_vcs = np.fmod(yaw_vcs, 2*np.pi)
                speed = obj['speed']
                state = [XY_minus_anchor[0], XY_minus_anchor[1], yaw_vcs, speed]

                cur_obj_idx = track_id_dict[track_id]['obj_idx']
                self.attributes['ObstacleTrajectory'].set_state(state, future_idx, hm, mask, cur_obj_idx)

    def nms_for_gt(self, obstacle_label):
        iou_threshold = 0.05
        nms_results = bev_nms(obstacle_label,
                              front=self.front, right=self.right,
                              bev_h_resolution=self.bev_h_resolution,
                              bev_w_resolution=self.bev_w_resolution,
                              iou_threshold=iou_threshold,
                              conf_score_key='score',
                              parse_obj_func=parse_obj_preprocess)
        return nms_results

    def should_drop_gt(self, obj, obj_idx, max_obj):
        if obj['ignore']:
            return True

        if obj['category'] not in self.category_filter:
            return True

        x, y, _ = obj['location']  # ego coordinate
        if not (self.back <= x <= self.front and self.right <= y <= self.left):
            return True

        if obj_idx >= max_obj:
            # in fact, max_obj is big enough to hold all objects
            # so here is only a sanity check
            return True

        return False

    def adapt_target(self, data_dict):
        assert 'label' in data_dict and isinstance(data_dict['label'], dict)
        assert 'mask' in data_dict and isinstance(data_dict['mask'], dict)
        task_name = 'obstacle'
        task_label_dict = {}
        task_mask_dict = {}
        task_label_list = []
        task_mask_list = []
        if f'{task_name}_valids' in data_dict:
            valids = np.array(data_dict[f'{task_name}_valids'])
        else:
            valids = None

        extra_args = {}
        for t_idx, cur_time_label in enumerate(data_dict[f'{task_name}_labels']):
            if self.extra_task and self.filter_static_obstacle_by_vismask:
                freespace_label = data_dict['freespace_labels'][t_idx]['freespace_label']['gt_bev_freespace']
                vismask = np.array(freespace_label)[..., 1]
                extra_args['vismask'] = vismask
            obstacle_label = cur_time_label['obstacle_label']
            nms_results = self.nms_for_gt(obstacle_label)
            cur_time_label['obstacle_label'] = nms_results
            extra_args['frame_idx'] = t_idx
            extra_args['valid'] = 1 if valids is None else valids[t_idx]
            if self.with_trajectory:
                assert 'prediction_labels' in data_dict
                if len(data_dict["prediction_labels"]) == 0:
                    cur_time_prediction_label = []
                    flows = []
                else:
                    cur_time_prediction_label = data_dict['prediction_labels'][t_idx:t_idx+self.num_future_frames]
                    flows = data_dict['flows']
                extra_args.update(prediction_label=cur_time_prediction_label,
                                  flows=flows)
            preprocess_dict = self.process(cur_time_label, extra_args)
            task_label_list.append(preprocess_dict['hm'])
            task_mask_list.append(preprocess_dict['mask'])

        task_label_dict['label'] = np.stack(task_label_list)
        task_mask_dict['mask'] = np.stack(task_mask_list)
        data_dict['label'][task_name] = task_label_dict
        data_dict['mask'][task_name] = task_mask_dict
        if valids is None:
            valids = np.ones(len(task_label_list))
        data_dict['valid'][task_name] = {'valid': valids.astype(np.float32)}
        # for radar
        if "radar" in data_dict:
            task_radar_list = []
            for r in data_dict["radar"]:
                radar_res = get_radar_objs(r)
                filtered_radar_res = []
                for radar_res_item in radar_res:
                    radar_x, radar_y = radar_res_item[0], radar_res_item[1]
                    if self.back <= radar_x <= self.front and self.right <= radar_y <= self.left:
                        filtered_radar_res.append(radar_res_item)

                filtered_radar_res += [[-999] * RADAR_ATTR_LEN] * (MAX_RADAR_GT_OBJS - len(filtered_radar_res))
                task_radar_list.append(np.array(filtered_radar_res))
            data_dict["radar"] = vcs_to_img(np.stack(task_radar_list), [self.left, self.front, self.right, self.back])
