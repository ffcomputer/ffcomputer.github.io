import torch
import torch.nn.functional as F
import numpy as np
from task.base.builder import PREPROCESSOR
from task.base.base_preprocessor import BasePreprocessor
from task.freespace.preprocessor.bev_freespace import BEVFreespaceGenerator
from util.projection_util import project_bev_to_image


@PREPROCESSOR.register()
class FreespacePreprocessor(BasePreprocessor):
    def __init__(self, attributes, config):
        super().__init__(attributes, config)

        self.task_config = config['Task']['freespace']
        self.bev_freespace_generator = BEVFreespaceGenerator(config)
        self.output_ipm_image = self.task_config['attribute']['FreespaceCategory']['output_ipm_image']
        self.head_output_vismask = self.task_config['head']['head_output_vismask']
        self.head_output_height = self.task_config['head']['head_output_height']

    def adapt_target(self, data_dict):
        assert 'label' in data_dict and isinstance(data_dict['label'], dict)
        assert 'mask' in data_dict and isinstance(data_dict['mask'], dict)
        task_name = 'freespace'
        task_label_dict = {}
        task_mask_dict = {}
        task_label_list = []
        task_mask_list = []

        task_obstacle_list = []
        task_smallobj_list = []
        task_ipm_list = []
        task_vismask_list = []
        task_height_list = []
        task_multitype_list = []

        for t_idx, cur_time_label in enumerate(data_dict[f'{task_name}_labels']):
            if 'obstacle_labels' in data_dict:
                cur_time_obstacle_label = data_dict['obstacle_labels'][t_idx]
            else:
                cur_time_obstacle_label = None
            preprocess_dict = self.bev_freespace_generator.generate_freespace_target(
                cur_time_label['freespace_label'],
                obstacle_data=cur_time_obstacle_label,
                ignore_freespace=data_dict['ignore_freespace'],
                move_downwards_freespace=data_dict['move_downwards_freespace'])
            for keys_name in preprocess_dict['gt_bev_freespace']:
                if keys_name == 'gt_bev_freespace':
                    task_label_list.append(preprocess_dict['gt_bev_freespace'][keys_name])
                    task_multitype_list.append(preprocess_dict['gt_bev_freespace'][keys_name])
                elif keys_name == 'gt_lidardet_veh_mask':
                    task_mask_list.append(preprocess_dict['gt_bev_freespace'][keys_name])
                elif keys_name == 'gt_extra_obstacle':
                    task_obstacle_list.append(preprocess_dict['gt_bev_freespace'][keys_name])
                elif keys_name == 'gt_small_obj_mask':
                    task_smallobj_list.append(preprocess_dict['gt_bev_freespace'][keys_name])
                elif keys_name == 'gt_bev_vismask':
                    task_vismask_list.append(preprocess_dict['gt_bev_freespace'][keys_name])
                elif keys_name == 'gt_bev_height':
                    task_height_list.append(preprocess_dict['gt_bev_freespace'][keys_name])

            if self.output_ipm_image:
                task_ipm_list.append(self.draw_ipm(data_dict, t_idx))

        task_label_dict['label'] = np.stack(task_label_list)
        task_mask_dict['mask'] = np.stack(task_mask_list)
        if len(task_obstacle_list) > 0:
            task_label_dict['gt_extra_obstacle'] = np.stack(task_obstacle_list)
        if len(task_smallobj_list) > 0:
            task_label_dict['gt_small_obj_mask'] = np.stack(task_smallobj_list)
        if len(task_ipm_list) > 0:
            task_label_dict['freespace_ipm_image'] = np.stack(task_ipm_list)
        if len(task_vismask_list) > 0:
            task_label_dict['gt_bev_vismask'] = np.stack(task_vismask_list)
        if len(task_height_list) > 0:
            task_label_dict['gt_bev_height'] = np.stack(task_height_list)
        if len(task_multitype_list) > 0:
            task_label_dict['gt_bev_freespace_multitype'] = np.stack(task_multitype_list)

        data_dict['label'][task_name] = task_label_dict
        data_dict['mask'][task_name] = task_mask_dict
        if f'{task_name}_valids' in data_dict:
            valids = np.array(data_dict[f'{task_name}_valids'])
        else:
            valids = np.ones(len(task_label_list))
        data_dict['valid'][task_name] = {'valid': valids.astype(np.float32)}

    def draw_ipm(self, data_dict, t_idx=0):
        all_upsample = self.global_config['bev_upsample']
        resolution = self.global_config['bev_grid_resolution'][0] / all_upsample
        half = resolution / 2
        grid_conf = self.global_config['grid_conf']
        height = int((grid_conf['xbound'][1] - grid_conf['xbound'][0]) / resolution)
        width = int((grid_conf['ybound'][1] - grid_conf['ybound'][0]) / resolution)
        grid_x = np.linspace(grid_conf['xbound'][1] - half, grid_conf['xbound'][0] + half, height)
        grid_y = np.linspace(grid_conf['ybound'][1] - half, grid_conf['ybound'][0] + half, width)
        grid_x = np.tile(grid_x[:, None], (1, width))
        grid_y = np.tile(grid_y[None], (height, 1))
        grid = np.stack([grid_x, grid_y, np.zeros_like(grid_x), np.ones_like(grid_x)], axis=0)
        grid = grid.reshape((4, -1))
        sampled_imgs = []
        masks = []
        weights = [1.0, 0.5, 0.5, 0.5, 0.5, 1.0]
        calibration = data_dict['adjusted_calibration']
        for idx, name in enumerate(self.global_config['input_size']):
            intrinsic = calibration[name]['intrinsic'][0].cpu().numpy()
            extrinsic = calibration[name]['extrinsic'][0].cpu().numpy()
            distCoeffs = calibration[name]['distCoeffs'][0].cpu().numpy()
            is_fisheye = 'fisheye' in name
            image = np.array(data_dict['image'][name][t_idx])
            proj_pts, mask = project_bev_to_image(grid, intrinsic, extrinsic,
                                                  distCoeffs, image.shape[0], image.shape[1],
                                                  is_fisheye=is_fisheye, is_grid=False)
            proj_pts[:, 0] = (proj_pts[:, 0] / image.shape[1]) * 2 - 1
            proj_pts[:, 1] = (proj_pts[:, 1] / image.shape[0]) * 2 - 1
            proj_pts[~mask] = -99
            proj_pts = torch.from_numpy(proj_pts).reshape(1, height, width, 2)
            image = torch.from_numpy(image)[None]
            sampled_img = F.grid_sample(image.float(), proj_pts.float(), mode='bilinear',
                                        padding_mode='zeros',
                                        align_corners=False)
            sampled_imgs.append(sampled_img.reshape(3, height, width))
            masks.append(torch.from_numpy(mask).reshape(height, width) * weights[idx])
        sampled_imgs = torch.stack(sampled_imgs).type(torch.float32)
        masks = torch.stack(masks).type(torch.float32)[:, None]
        ipm = (sampled_imgs * masks).sum(dim=0) / (masks.sum(dim=0) + 1e-5)
        ipm = ipm.permute(1, 2, 0).numpy().astype(np.uint8)
        return ipm
