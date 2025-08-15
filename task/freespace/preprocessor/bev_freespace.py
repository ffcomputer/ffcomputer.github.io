import cv2
import numpy as np
from typing import Sequence
from util.nms_util import Box3d
from util.misc import decimal_div, decimal_minus
from skimage.measure import block_reduce
from task.freespace.preprocessor.freespace_preprocess_utils import get_area_threshod_mask


class ClassRemap(object):
    """Remap segmentation gt with specific remap dict.
    Args:
        remap_dict dict[str: dict]: remap dict.
    """

    def __init__(self, remap_dict=None):
        self.remap_dict = remap_dict if remap_dict else {}

    @staticmethod
    def remap(data, remap_dict):
        if isinstance(data, Sequence):
            return [ClassRemap.remap(_, remap_dict) for _ in data]
        else:
            return np.vectorize(remap_dict.get)(np.array(data))

    def __call__(self, data):
        for key_name, each_map in self.remap_dict.items():
            assert key_name in data
            data[key_name] = ClassRemap.remap(data[key_name], each_map)
        return data


class BEVFreespaceGenerator:
    def __init__(self, config):
        task_config = config['Task']['freespace']
        global_config = config['Global']
        self.freespace_category_config = task_config['attribute']['FreespaceCategory']
        self.target_size = [global_config['bev_size']]
        self.freespace_gt_name = self.freespace_category_config['freespace_gt_name']
        self.extra_obstacle_gt_name = self.freespace_category_config['extra_obstacle_gt_name']
        self.lidardet_veh_mask_gt_name = self.freespace_category_config['lidardet_veh_mask_gt_name']
        self.extra_smallobj_gt_name = self.freespace_category_config['extra_smallobj_gt_name']
        self.head_output_vismask = task_config['head']['head_output_vismask']
        self.vismask_gt_name = self.freespace_category_config['vismask_gt_name']
        self.head_output_height = task_config['head']['head_output_height']
        self.height_out_thre = task_config['head']['height_out_thre']
        self.height_gt_name = self.freespace_category_config['height_gt_name']
        self.height_category_dict = task_config['height_category_dict']
        self.height_out_with_reg = task_config['head']['height_out_with_reg']
        self.category_dict = task_config['category_dict']
        self.ignore_index = self.freespace_category_config['ignore_index']
        self.median_blur_seg_height = True  # False
        self.height_thre = 0.25  # The pixel above this threshold are defined as freespace_no
        grid_conf = global_config['grid_conf']
        self.vcs_range = [grid_conf['xbound'][0], grid_conf['ybound'][0],
                          grid_conf['xbound'][1], grid_conf['ybound'][1]]
        if 'roi' in task_config['head']:
            roi = task_config['head']['roi'][::-1] # (bottom, right, top, left)
            self.target_size = [[int((roi[2] - roi[0]) * self.target_size[0][0] / (self.vcs_range[2] - self.vcs_range[0])),
                                int((roi[3] - roi[1]) * self.target_size[0][1] / (self.vcs_range[3] - self.vcs_range[1]))]]
            self.vcs_range = roi


        self.raw_gt_res_vcsrange_cfg = {
            (2048, 1600): (-51.2, -80.0, 153.6, 80.0),  # (bottom, right, top, left)
        }

        self.freespace_auto_remap_dict_17_type = {
            0: 255, 1: 0, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0, 7: 1, 8: 0, 9: 1,
            10: 1, 11: 1, 12: 1, 13: 1, 14: 1, 15: 1, 16: 1, 17: 1, 18: 1,
            19: 1, 20: 1, 21: 1, 22: 1, 23: 1, 24: 1, 25: 1, 26: 1, 27: 1,
            28: 1, 29: 1, 30: 1, 31: 1, 32: 1, 33: 1, 34: 1, 35: 1, 36: 1,
            37: 1, 38: 1, 39: 1, 40: 1, 41: 1, 42: 1, 255: 255}

        self.freespace_auto_remap_dict_33_type = {
            41: 255, 1: 0, 2: 1, 7: 1, 8: 0, 9: 1, 10: 1, 11: 1, 12: 1, 13: 1,
            14: 1, 15: 1, 16: 1, 17: 1, 18: 1, 19: 1, 20: 1, 21: 1, 22: 1,
            23: 1, 25: 1, 26: 1, 27: 1, 28: 1, 29: 1, 30: 1, 31: 1, 32: 1,
            35: 1, 38: 1, 39: 1, 43: 1, 48: 1, 50: 1, 255: 255}

        self.freespace_auto_remap_dict_33_type_2_5type = {
            41: 255, 1: 0, 2: 4, 7: 4, 8: 0, 9: 1, 10: 2, 11: 4, 12: 2, 13: 2,
            14: 2, 15: 2, 16: 2, 17: 2, 18: 2, 19: 2, 20: 2, 21: 2, 22: 2,
            23: 2, 25: 2, 26: 2, 27: 3, 28: 3, 29: 3, 30: 3, 31: 3, 32: 3,
            35: 3, 38: 3, 39: 3, 43: 1, 48: 2, 50: 2, 255: 255}

        self.output_extra_obstacle = self.freespace_category_config['output_extra_obstacle']
        self.output_lidardet = self.freespace_category_config['output_lidardet']
        self.output_bev_small_obj_map = self.freespace_category_config['output_bev_small_obj_map']
        self.all_upsample = global_config['bev_upsample']
        self.grid_resolution = global_config['bev_grid_resolution'][0]
        self.small_obj_area_thresh = [1200 / ((self.grid_resolution * 10 / self.all_upsample) ** 2)]

        self.gt_perlable_dilate_cfg = {
            'kernel_size': (5, 5),
            'dilate_seg_label': [1, 2, 7, 9, 11, 12, 14, 16, 17, 41, 42]
        }
        self.pooled_resize_threshold = 0.2

        self.ego_region_dict = {
            'ID4_CROZZ_CAR': [-0.848, -0.926, 3.744, 0.926],  # bottom, right, top, left
            'ID4_X_CAR': [-0.858, -0.926, 3.754, 0.926],  # bottom, right, top, left
            'XP_G6_CAR': [-1.02, -0.96, 3.733, 0.96],  # bottom, right, top, left
            'default': [-1.4, -1.0, 3.4, 1.0]  # bottom, right, top, left
        }
        self.data_plate_dict = {
            'ID4_CROZZ_CAR': ['AY9091'],
            'ID4_X_CAR': ['BT5537', 'C29102', 'EB3723', 'EB8639'],
            'XP_G6_CAR': ['AB7019', 'C72761', 'CE5350', 'EG5796']
        }
        self.ego_region_range = self.ego_region_dict['default']
        self.use_obstacle_label = self.freespace_category_config['use_obstacle_label']

    def get_vcsrange_bbox_data(self, raw_data, vcs_range, raw_vcs_range, pad_index):
        h, w = raw_data.shape[:2]
        vcsrange_bbox = (
            min(vcs_range[0], raw_vcs_range[0]),
            min(vcs_range[1], raw_vcs_range[1]),
            max(vcs_range[2], raw_vcs_range[2]),
            max(vcs_range[3], raw_vcs_range[3]))

        raw_resolution = (
            decimal_div(abs(decimal_minus(raw_vcs_range[3], raw_vcs_range[1])), w),
            decimal_div(abs(decimal_minus(raw_vcs_range[2], raw_vcs_range[0])), h))  # (y, x)

        pad_top = int(decimal_div(decimal_minus(vcsrange_bbox[2], raw_vcs_range[2]), raw_resolution[1]))
        pad_bottom = int(decimal_div(decimal_minus(raw_vcs_range[0], vcsrange_bbox[0]), raw_resolution[1]))
        pad_left = int(decimal_div(decimal_minus(vcsrange_bbox[3], raw_vcs_range[3]), raw_resolution[0]))
        pad_right = int(decimal_div(decimal_minus(raw_vcs_range[1], vcsrange_bbox[1]), raw_resolution[0]))

        out_h = h + pad_top + pad_bottom
        out_w = w + pad_left + pad_right
        out_shape = list(raw_data.shape)
        out_shape[:2] = [out_h, out_w]
        out = np.ones(out_shape, raw_data.dtype) * pad_index
        out[pad_top: pad_top + h, pad_left: pad_left + w, ...] = raw_data

        return out, vcsrange_bbox

    def crop_roi_vcs_range(self, data, vcs_range, raw_vcs_range, return_crop_coord=False):
        assert (
                vcs_range[0] >= raw_vcs_range[0]
                and vcs_range[1] >= raw_vcs_range[1]
                and vcs_range[2] <= raw_vcs_range[2]
                and vcs_range[3] <= raw_vcs_range[3])

        h, w = data.shape[:2]
        raw_resolution = (
            decimal_div(abs(decimal_minus(raw_vcs_range[3], raw_vcs_range[1])), w),
            decimal_div(abs(decimal_minus(raw_vcs_range[2], raw_vcs_range[0])), h))  # (y, x)

        top = int(decimal_div(decimal_minus(raw_vcs_range[2], vcs_range[2]), raw_resolution[1]))
        left = int(decimal_div(decimal_minus(raw_vcs_range[3], vcs_range[3]), raw_resolution[0]))
        crop_h = int(decimal_div(decimal_minus(vcs_range[2], vcs_range[0]), raw_resolution[1]))
        crop_w = int(decimal_div(decimal_minus(vcs_range[3], vcs_range[1]), raw_resolution[0]))

        if return_crop_coord:
            return (top, left, crop_h, crop_w)
        else:
            return data[top: top + crop_h, left: left + crop_w]

    def erode_freespace(self, gt_bev, kernel_size=3):
        mask = gt_bev == self.ignore_index
        gt_bev[mask] = 0
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        eroded_array = cv2.erode(gt_bev.astype(np.uint8), kernel, iterations=1)
        eroded_array[eroded_array != gt_bev] = self.ignore_index
        eroded_array[mask] = self.ignore_index
        return eroded_array

    def use_obstacle_gt(self, freespace_gt, obstacle_gt, lidarseg_model_version):
        #### step1: get the dynamic obstacles in the freespace gt. ####
        fs_dynamic_mask = np.zeros_like(freespace_gt, dtype=np.uint8)
        if lidarseg_model_version == 'TYPE-33':
            fs_dynamic_labels = [27, 28, 29, 30, 31, 32, 35, 38, 39]
            fs_dynamic_mask[np.isin(freespace_gt, fs_dynamic_labels)] = 1
        elif lidarseg_model_version == 'TYPE-17':
            fs_dynamic_labels = [22, 28]
            fs_dynamic_mask[np.isin(freespace_gt, fs_dynamic_labels)] = 1
        else:
            raise ValueError(f"Invalid lidarseg model version: {lidarseg_model_version}")

        ### step2: get the gt of obstacles.  ####
        obstacle_gt_mask = np.zeros_like(freespace_gt, dtype=np.uint8)
        obstacle_height_mask = np.zeros_like(freespace_gt, dtype=np.float32)

        if obstacle_gt is not None:
            obstacle_label = obstacle_gt['obstacle_label']
            for idx in range(len(obstacle_label)):
                if obstacle_label[idx]["category"] not in self.use_obstacle_label:
                    continue
                H, W, L = obstacle_label[idx]["dimension"]
                X, Y, _ = obstacle_label[idx]["location"]
                yaw = obstacle_label[idx]["yaw"]

                box = Box3d(X, Y, H / 2, L, W, H, yaw)
                pts = box.bottom_corners()[:2].T

                vcs_resolution = (
                    decimal_div(abs(decimal_minus(self.vcs_range[3], self.vcs_range[1])),
                                freespace_gt.shape[1]),
                    decimal_div(abs(decimal_minus(self.vcs_range[2], self.vcs_range[0])),
                                freespace_gt.shape[0]),)  # [w, h]

                pts[:, 0] = int(self.vcs_range[2] / vcs_resolution[1]) - pts[:, 0] / vcs_resolution[1]
                pts[:, 1] = int(self.vcs_range[3] / vcs_resolution[0]) - pts[:, 1] / vcs_resolution[0]
                pts[:, [1, 0]] = pts[:, [0, 1]]

                pts = np.array(pts, dtype=np.int32)
                cv2.fillPoly(obstacle_gt_mask, [pts[:, :2]], 1)
                cv2.fillPoly(obstacle_height_mask, [pts[:, :2]], box.H)

        return fs_dynamic_mask, obstacle_gt_mask, obstacle_height_mask

    def parse_freespace_from_autolabel(self, gt, obstacle_data, lidarseg_model_version):
        data = {}
        data[self.freespace_gt_name[0]] = {}

        if self.median_blur_seg_height:
            gt_bev_freespace = cv2.medianBlur(gt[..., 0].copy(), 3)
            height_raw = cv2.medianBlur(gt[..., 2].copy(), 3)
            height = height_raw / 50 - 1
            vismask = cv2.medianBlur(gt[..., 1].copy(), 3)
        else:
            gt_bev_freespace = gt[..., 0].copy()
            height_raw = gt[..., 2].copy()
            height = height_raw / 50 - 1
            vismask = gt[..., 1].copy()

        # Find the positions where the lidarseg value is for the parking lock and 
        # the height is less than 0.1m, and assign these positions as road.
        if lidarseg_model_version == 'TYPE-33':
            parking_lock_condition = (gt_bev_freespace == 23) & (height < 0.1)
        elif lidarseg_model_version == 'TYPE-17':
            parking_lock_condition = (gt_bev_freespace == 42) & (height < 0.1)
        else:
            raise ValueError(f"Invalid lidarseg model version: {lidarseg_model_version}")
        gt_bev_freespace[parking_lock_condition] = 1

        #####################  dilate process for specific categorys  #####################
        gt_bev_freespace = self.dilate_freespace_gt(gt_bev_freespace.copy())

        ###### Replace the dynamic obstacles in the freespace gt with the gt of obstacles. #########
        fs_dynamic_mask, obstacle_gt_mask, obstacle_height_mask = self.use_obstacle_gt(gt_bev_freespace,
                                                                                       obstacle_data,
                                                                                       lidarseg_model_version)
        # mask the dynamic obstacles in freespace gt
        gt_bev_freespace[fs_dynamic_mask == 1] = 1  # road
        height[fs_dynamic_mask == 1] = 0
        # use the gt of obstacles & id=28 is obstacle for both 'TYPE-33' and 'TYPE-17'
        gt_bev_freespace[obstacle_gt_mask == 1] = 28
        height[obstacle_height_mask != 0] = obstacle_height_mask[obstacle_height_mask != 0]

        ##### The elevation of the road surface area and speedbump is assigned a value of 0. #####
        height[gt_bev_freespace == 1] = 0  # road
        height[gt_bev_freespace == 8] = 0  # speedbump

        ##### Positions with heights greater than the threshold are assigned as obstacles.  #####
        mask_height = (height_raw != self.ignore_index) * (height >= self.height_thre)

        #####   1. remap freespace_gt to 0/1   2. remap freespace_gt to multitype  #####
        if lidarseg_model_version == 'TYPE-33':
            gt_bev_freespace = ClassRemap.remap(gt_bev_freespace.copy(),
                                                self.freespace_auto_remap_dict_33_type_2_5type)
        elif lidarseg_model_version == 'TYPE-17':
            raise ValueError(f"Fs output multi type but Invalid lidarseg model version: {lidarseg_model_version}")
        else:
            raise ValueError(f"Invalid lidarseg model version: {lidarseg_model_version}")

        ################## fill ego region with freespace_yes label is 0  ###############
        if self.ego_region_range is not None:
            top, left, crop_h, crop_w = self.crop_roi_vcs_range(gt_bev_freespace,
                                                                vcs_range=self.ego_region_range,
                                                                raw_vcs_range=self.vcs_range,
                                                                return_crop_coord=True)
            gt_bev_freespace[top: top + crop_h, left: left + crop_w] = 0
            height[top: top + crop_h, left: left + crop_w] = 0

        ###################### prepare the output data  ####################
        for i in range(len(self.freespace_gt_name)):
            data[self.freespace_gt_name[0]][self.freespace_gt_name[i]] = gt_bev_freespace
            if self.head_output_height:
                height_gt = height.copy()
                height_gt[height_gt == 4.1] = self.ignore_index
                assert gt_bev_freespace.shape == height.shape
                data[self.freespace_gt_name[0]][self.height_gt_name[0]] = height_gt

        if self.output_extra_obstacle:
            gt_bev_freespace = data[self.freespace_gt_name[0]][self.freespace_gt_name[0]]
            gt_bev_obstacle_extra = np.zeros_like(gt_bev_freespace)

            gt_bev_obstacle_extra[mask_height] = 1

            for i in range(len(self.extra_obstacle_gt_name)):
                data[self.freespace_gt_name[0]][self.extra_obstacle_gt_name[i]
                ] = gt_bev_obstacle_extra

        if self.output_lidardet and obstacle_data is not None:
            for i in range(len(self.lidardet_veh_mask_gt_name)):
                data[self.freespace_gt_name[0]][self.lidardet_veh_mask_gt_name[i]
                ] = obstacle_gt_mask
        else:
            lidar_det_veh_mask = np.zeros_like(gt[..., 2])
            # lidar_det_veh_mask[gt[..., 2] == 50] = 1
            for i in range(len(self.lidardet_veh_mask_gt_name)):
                data[self.freespace_gt_name[0]][self.lidardet_veh_mask_gt_name[i]
                ] = lidar_det_veh_mask
        return data

    def process_freespace(self, gt, obstacle_data, lidarseg_model_version, ignore_freespace):
        if ignore_freespace:
            data = {self.freespace_gt_name[0]: {}}
            ignore_gt = gt[..., 0].copy()
            ignore_gt.fill(self.ignore_index)
            for i in range(len(self.freespace_gt_name)):
                data[self.freespace_gt_name[0]][self.freespace_gt_name[i]] = ignore_gt
                if self.head_output_height:
                    data[self.freespace_gt_name[0]][self.height_gt_name[0]] = ignore_gt
            if self.output_extra_obstacle:
                gt_bev_obstacle_extra = np.zeros_like(ignore_gt)
                for i in range(len(self.extra_obstacle_gt_name)):
                    data[self.freespace_gt_name[0]][self.extra_obstacle_gt_name[i]
                    ] = gt_bev_obstacle_extra
            lidar_det_veh_mask = np.zeros_like(ignore_gt)
            for i in range(len(self.lidardet_veh_mask_gt_name)):
                data[self.freespace_gt_name[0]][self.lidardet_veh_mask_gt_name[i]
                ] = lidar_det_veh_mask
        else:
            data = self.parse_freespace_from_autolabel(gt, obstacle_data,
                                                       lidarseg_model_version)

        for key, value in data.items():
            index = 0
            for sub_key, sub_value in value.items():
                target_size = self.target_size[index % len(self.target_size)]
                sub_value_pooled = self.proportion_based_pooling(sub_value, target_size, sub_key,
                                                                 threshold=self.pooled_resize_threshold)
                data[key][sub_key] = sub_value_pooled
                index += 1

        if self.output_bev_small_obj_map:
            assert len(self.extra_smallobj_gt_name) == len(self.small_obj_area_thresh)
            for i in range(len(self.extra_smallobj_gt_name)):
                lower_area_thresh = 0
                upper_area_thresh = self.small_obj_area_thresh[i] + 2
                small_obj_mask = get_area_threshod_mask(data[self.freespace_gt_name[0]][self.freespace_gt_name[i]],
                                                        upper_area_thresh=upper_area_thresh,
                                                        lower_area_thresh=lower_area_thresh,
                                                        ignore_index=self.ignore_index)
                data[self.freespace_gt_name[0]][self.extra_smallobj_gt_name[i]] = small_obj_mask

        if self.head_output_vismask:
            vismask_output = self.parse_vismask_from_autolabel(gt)
            vismask_value = self.proportion_based_pooling(vismask_output, target_size,
                                                          self.vismask_gt_name[0],
                                                          threshold=self.pooled_resize_threshold)
            if ignore_freespace:
                vismask_value.fill(self.ignore_index)
            data[self.freespace_gt_name[0]][self.vismask_gt_name[0]] = vismask_value
        return data

    def generate_freespace_target(self, data, obstacle_data=None, ignore_freespace=False,
                                  move_downwards_freespace=False):
        gt_bev_freespace = np.array(data["gt_bev_freespace"])
        raw_gt_res = gt_bev_freespace.shape[:2]
        assert raw_gt_res in self.raw_gt_res_vcsrange_cfg
        raw_gt_vcs_range = self.raw_gt_res_vcsrange_cfg[raw_gt_res]

        ################  get the gt version is type-33 or type-17  ################
        if gt_bev_freespace[:, :, 0][0][0] == 33:
            lidarseg_model_version = 'TYPE-33'
        else:
            lidarseg_model_version = 'TYPE-17'
        if move_downwards_freespace:
            corrected_bev = np.ones_like(gt_bev_freespace) * 255  # fill ignore
            corrected_bev[6:] = gt_bev_freespace[:-6]  # move_dowbwards freespace
            gt_bev_freespace = corrected_bev

        gt_bev_freespace, vcs_range_bbox = self.get_vcsrange_bbox_data(gt_bev_freespace, self.vcs_range,
                                                                       raw_gt_vcs_range, self.ignore_index)
        gt_bev_freespace = self.crop_roi_vcs_range(gt_bev_freespace, self.vcs_range, vcs_range_bbox)

        output = self.process_freespace(gt_bev_freespace, obstacle_data, lidarseg_model_version,
                                        ignore_freespace=ignore_freespace)
        for key, value in output.items():
            data[key] = value
        return data

    def dilate_freespace_gt(self, gt_bev_freespace):
        gt_bev_freespace_seg = gt_bev_freespace.copy()
        gt_bev_freespace_res = gt_bev_freespace.copy()
        kernel = np.ones(self.gt_perlable_dilate_cfg['kernel_size'], np.uint8)
        dilate_seg_label = self.gt_perlable_dilate_cfg['dilate_seg_label']
        for seg_label in dilate_seg_label:
            category_mask = np.uint8(gt_bev_freespace_seg == seg_label)
            category_mask_dilated = cv2.dilate(category_mask, kernel, iterations=1)
            category_mask_closed = cv2.erode(category_mask_dilated, kernel, iterations=1)
            mask = (category_mask_closed == 1) & (gt_bev_freespace_res == 255)
            gt_bev_freespace_res[mask] = seg_label
        return gt_bev_freespace_res

    def proportion_based_pooling(self, gt_bev_freespace, target_size, gt_key_name, threshold):
        gt_h, gt_w = gt_bev_freespace.shape
        tgt_h, tgt_w = target_size
        if gt_h == tgt_h and gt_w == tgt_w:
            return gt_bev_freespace

        scale_h = gt_h / tgt_h
        scale_w = gt_w / tgt_w
        assert scale_h == scale_w
        assert gt_h % tgt_h == 0 and gt_w % tgt_w == 0

        if gt_key_name in self.height_gt_name:
            # step1: calculate ignore rate
            ignore_mask = gt_bev_freespace == self.ignore_index
            ignore_mask = block_reduce(ignore_mask.astype(np.float32),
                                       block_size=(int(scale_h), int(scale_w)),
                                       func=np.mean)
            ignore_mask = (ignore_mask > threshold).astype(int)
            # step2: calcuate height in block (get the max height)
            height_mask = gt_bev_freespace.copy()
            height_mask[gt_bev_freespace != self.ignore_index] = 0
            reshaped_height_mask = gt_bev_freespace.reshape(tgt_h, int(scale_h), tgt_w, int(scale_w))
            height_mask = reshaped_height_mask.max(axis=1).max(axis=2)
            # step3: merge height and ignore
            height_mask[ignore_mask == 1] = self.ignore_index
            return height_mask
        elif gt_key_name in self.freespace_gt_name:
            num_classes = len(self.category_dict)
            # step1: calculate ignore rate
            ignore_mask = gt_bev_freespace == self.ignore_index
            ignore_mask = block_reduce(ignore_mask.astype(np.float32),
                                       block_size=(int(scale_h), int(scale_w)),
                                       func=np.mean)
            ignore_mask = (ignore_mask > threshold).astype(int)
            # step2: calcuate multitype rate
            occ_maskes = []
            for i in range(num_classes):
                occ_mask = gt_bev_freespace == i
                occ_mask = block_reduce(occ_mask.astype(np.float32),
                                              block_size=(int(scale_h), int(scale_w)),
                                              func=np.mean)
                occ_mask[occ_mask <= threshold] = 0
                occ_maskes.append(occ_mask)
            occ_maskes = np.stack(occ_maskes, axis=-1)
            condition = (occ_maskes.sum(axis=-1) == 0) & (ignore_mask == 1)
            occ_maskes[condition] = self.ignore_index
            occ_maskes = np.transpose(occ_maskes, (2, 0, 1))
            max_channel_indices = np.argmax(occ_maskes, axis=0)
            max_values = np.max(occ_maskes, axis=0)
            dst_occ_maskes = max_channel_indices
            dst_occ_maskes[max_values == self.ignore_index] = self.ignore_index
            return dst_occ_maskes
        else:
            # step1: calculate occ rate
            occ_mask = gt_bev_freespace == 1
            occ_mask = block_reduce(occ_mask.astype(np.float32),
                                    block_size=(int(scale_h), int(scale_w)),
                                    func=np.mean)
            occ_mask = (occ_mask > threshold).astype(int)

            # step2: calculate ignore rate
            ignore_mask = gt_bev_freespace == self.ignore_index
            ignore_mask = block_reduce(ignore_mask.astype(np.float32),
                                       block_size=(int(scale_h), int(scale_w)),
                                       func=np.mean)
            ignore_mask = (ignore_mask > threshold).astype(int)

            # step3: merge occ and ignore
            ignore_mask = (occ_mask == 0) & (ignore_mask == 1)
            occ_mask[ignore_mask] = self.ignore_index
            return occ_mask

    def parse_vismask_from_autolabel(self, gt):
        if self.median_blur_seg_height:
            lidar_seg = cv2.medianBlur(gt[..., 0].copy(), 3)
            vismask = cv2.medianBlur(gt[..., 1].copy(), 3)
            height = cv2.medianBlur(gt[..., 2].copy(), 3)
        else:
            lidar_seg = gt[..., 0].copy()
            vismask = gt[..., 1].copy()
            height = gt[..., 2].copy()

        vismask_convert = np.zeros_like(vismask, dtype=np.uint8)
        vismask_convert[vismask == self.ignore_index] = self.ignore_index
        vismask_convert[vismask == 0] = 1
        vismask_convert[vismask == 1] = 0
        return vismask_convert
