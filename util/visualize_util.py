import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from util.nms_util import Box3d
from shapely.geometry import LineString
from util.projection_util import project_bev_to_image
from util.flatten_util import select_calib_by_idx
from util.flatten_util import flatten_calibration
from util.pnp_visualize_util import (
    plot_ego_car,
    plot_ego_planning,
    plot_guideline,
    plot_navi_line,
    plot_map_lines,
    plot_obstacle_bbox,
    add_all_images_to_figure,
)

COLOR_MAP = [
    (255, 255, 255),
    (255, 165, 0),  # orange
    (0, 255, 0),
    (160, 32, 240),  # purple
    (255, 192, 203),  # pink
    (0, 0, 255),
    (255, 255, 0),
    (205, 127, 50),  # Bronze
    (75, 0, 130),  # Indigo
    (0, 128, 128),  # Teal
    (148, 0, 211),  # Violet
    (128, 0, 0),  # Maroon
    (128, 128, 0),  # Olive
    (127, 255, 0)  # Chartreuse
]

COLOR_MAP_OCCL = [
    (255, 182, 193),  # Light Pink
    (255, 105, 180),  # Hot Pink
    (255, 0, 0),  # Red
    (220, 20, 60),  # Crimson
    (178, 34, 34),  # Firebrick
    (255, 255, 255)  # white ignore
]
COLOR_MAP_STATIC = [
    (255, 0, 0),  # red
    (0, 0, 255),  # blue
    (255, 255, 0),  # yellow
]

colors = [
    (255, 0, 0),  # Red
    (0, 255, 0),  # Green
    (0, 0, 255),  # Blue
    (255, 255, 0),  # Yellow
    (0, 255, 255),  # Cyan
    (255, 0, 255),  # Magenta
    (255, 165, 0),  # Orange
    (255, 192, 203),  # Pink
    (128, 0, 128),  # Purple
    (64, 224, 208),  # Turquoise
    (255, 215, 0),  # Gold
    (192, 192, 192),  # Silver
    (205, 127, 50),  # Bronze
    (75, 0, 130),  # Indigo
    (0, 128, 128),  # Teal
    (148, 0, 211),  # Violet
    (128, 0, 0),  # Maroon
    (128, 128, 0),  # Olive
    (127, 255, 0)  # Chartreuse
]


def visualize_pr_curve(task_name, pr_dict, pr_path):
    for category, pr_cur_category in pr_dict.items():
        confs, precisions, recalls = zip(*pr_cur_category)
        confs, precisions, recalls = np.array(confs), np.array(precisions), np.array(recalls)
        precisions_at_target_recall = []
        if len(recalls) > 0 and not np.any(np.isnan(recalls)):
            for recall in recalls:
                precisions_at_target_recall.append(max(precisions[recalls >= recall]))
        else:
            precisions_at_target_recall = precisions
        precisions_at_target_recall = np.array(precisions_at_target_recall)
        # pr curve
        plt.clf()
        plt.figure()
        plt.plot(recalls, precisions_at_target_recall, marker='.')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.savefig(os.path.join(pr_path, f'pr_{task_name}_{category}.png'))
        plt.close()
        # precision
        plt.clf()
        plt.figure()
        plt.plot(confs, precisions, label="Precision", color='blue', linestyle='-', marker='o')
        plt.plot(confs, recalls, label="Recall", color='green', linestyle='-', marker='x')
        plt.xlabel('Confidence Threshold')
        plt.ylabel('Score')
        plt.title('Confidence, Precision, and Recall Curves')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(pr_path, f'conf_precision_recall_{task_name}_{category}.png'))
        plt.close()


class BevVisualizer:
    def __init__(self, left, right, back, front, bev_w_resolution, bev_h_resolution, camera_front_size, enable_visibility,
                 freespace_roi=None, vis_bev_grid=True, vis_grid_w=5.0, vis_grid_h=5.0, navi_scale_ratio = 0.01):
        self.left = left
        self.right = right
        self.back = back
        self.front = front
        self.bev_w_resolution = bev_w_resolution
        self.bev_h_resolution = bev_h_resolution
        self.enable_visibility = enable_visibility
        self.obstacle_name = 'obstacle'
        self.map_name = 'map'
        self.logic_name = 'logic'
        self.freespace_name = 'freespace'
        self.planning_name = 'planning'
        self.vis_bev_grid = vis_bev_grid
        self.vis_grid_w = vis_grid_w
        self.vis_grid_h = vis_grid_h
        self.camera_front_size = camera_front_size
        self.freespace_roi = freespace_roi
        self.navi_scale_ratio = navi_scale_ratio

    def visualize(self, image, pred_result, gt_result, valid, metadata, category_id_to_name_all_tasks, cur_calib, extra_args={}):
        # we use a fixed image size for visualization
        img_h, img_w = 540, 960
        image = image.copy()
        for cam_id in image:
            cur_cam_img = image[cam_id]
            cur_cam_img = 128 + 128 * cur_cam_img
            cur_cam_img = np.transpose(cur_cam_img, (1, 2, 0))
            cur_cam_img = cur_cam_img.astype(np.uint8)
            cur_cam_img = cv2.cvtColor(cur_cam_img, cv2.COLOR_YUV2RGB)
            if not (cam_id == 'camera_front_30fov' and 'fisheye_front' in image):
                cur_cam_img = cv2.resize(cur_cam_img, (img_w, img_h))
            image[cam_id] = cur_cam_img
        assert img_h % 3 == 0

        if 'fisheye_front' in image:
            if 'camera_front_30fov' not in image:
                # 1front + 4fish + 1rear
                total_img_h = img_h * 4 + img_h // 3
                total_img_w = img_w * 3
                image_canvas = np.zeros(shape=(total_img_h, total_img_w, 3), dtype=np.uint8)
                image_canvas[:img_h, img_w:img_w * 2, :] = image['camera_front']
                image_canvas[img_h:img_h * 2, img_w:img_w * 2, :] = image['fisheye_front']
                image_canvas[img_h * 2 + img_h // 3:img_h * 3 + img_h // 3, img_w:img_w * 2, :] = image['fisheye_rear']
                if 'camera_rear' in image:
                    image_canvas[img_h * 3 + img_h // 3:, img_w:img_w * 2, :] = image['camera_rear']
                elif 'camera_rear_wide' in image:
                    image_canvas[img_h * 3 + img_h // 3:, img_w:img_w * 2, :] = image['camera_rear_wide']
                image_canvas[img_h + img_h * 2 // 3:img_h * 2 + img_h * 2 // 3, :img_w, :] = image['fisheye_left']
                image_canvas[img_h + img_h * 2 // 3:img_h * 2 + img_h * 2 // 3, img_w * 2:, :] = image['fisheye_right']
                cam_front_canvas = image_canvas[:img_h, img_w:img_w * 2, :]
            else:
                # 1front + 1narrow + 4cycle + 1rear
                total_img_h = img_h * 3
                total_img_w = img_w * 3
                margin = 4
                image_canvas = np.zeros(shape=(total_img_h, total_img_w, 3), dtype=np.uint8)
                h_30fov, w_30fov = image['camera_front_30fov'].shape[:2]
                resized_h = int(h_30fov * total_img_w / w_30fov)
                image_canvas[img_h - resized_h - margin:img_h - margin, :, :] = cv2.resize(image['camera_front_30fov'],
                                                                                           (total_img_w,
                                                                                            resized_h))  # top mid
                image_canvas[img_h:img_h * 2, :img_w, :] = image['fisheye_front']
                image_canvas[img_h:img_h * 2, img_w:img_w * 2, :] = image['camera_front']
                image_canvas[img_h:img_h * 2, img_w * 2:img_w * 3, :] = image['fisheye_right']
                image_canvas[img_h * 2:img_h * 3, :img_w, :] = image['fisheye_rear']
                if 'camera_rear' in image:
                    image_canvas[img_h * 2:img_h * 3, img_w:img_w * 2, :] = image['camera_rear']
                elif 'camera_rear_wide' in image:
                    image_canvas[img_h * 2:img_h * 3, img_w:img_w * 2, :] = image['camera_rear_wide']
                image_canvas[img_h * 2:img_h * 3, img_w * 2:img_w * 3, :] = image['fisheye_left']
                cam_front_canvas = image_canvas[img_h:img_h * 2, img_w:img_w * 2, :]
        else:
            if 'camera_front_30fov' not in image:
                # 1front + 4cycle + 1rear
                total_img_h = img_h * 2
                total_img_w = img_w * 3
                image_canvas = np.zeros(shape=(total_img_h, total_img_w, 3), dtype=np.uint8)
                image_canvas[:img_h, :img_w, :] = image['camera_front_left']
                image_canvas[:img_h, img_w:img_w * 2, :] = image['camera_front']
                image_canvas[:img_h, img_w * 2:img_w * 3, :] = image['camera_front_right']
                image_canvas[img_h:img_h * 2, :img_w, :] = image['camera_rear_left']
                image_canvas[img_h:img_h * 2, img_w * 2:img_w * 3, :] = image['camera_rear_right']
                if 'camera_rear' in image:
                    image_canvas[img_h:img_h * 2, img_w:img_w * 2, :] = image['camera_rear']
                elif 'camera_rear_wide' in image:
                    image_canvas[img_h:img_h * 2, img_w:img_w * 2, :] = image['camera_rear_wide']
                cam_front_canvas = image_canvas[:img_h, img_w:img_w * 2, :]
            else:
                # 1front + 1narrow + 4cycle + 1rear
                total_img_h = img_h * 3
                total_img_w = img_w * 3
                image_canvas = np.zeros(shape=(total_img_h, total_img_w, 3), dtype=np.uint8)
                image_canvas[:img_h, img_w:img_w * 2, :] = image['camera_front_30fov']  # top mid
                image_canvas[img_h:img_h * 2, :img_w, :] = image['camera_front_left']
                image_canvas[img_h:img_h * 2, img_w:img_w * 2, :] = image['camera_front']
                image_canvas[img_h:img_h * 2, img_w * 2:img_w * 3, :] = image['camera_front_right']
                image_canvas[img_h * 2:img_h * 3, :img_w, :] = image['camera_rear_left']
                image_canvas[img_h * 2:img_h * 3, img_w * 2:img_w * 3, :] = image['camera_rear_right']
                if 'camera_rear' in image:
                    image_canvas[img_h * 2:img_h * 3, img_w:img_w * 2, :] = image['camera_rear']
                elif 'camera_rear_wide' in image:
                    image_canvas[img_h * 2:img_h * 3, img_w:img_w * 2, :] = image['camera_rear_wide']
                cam_front_canvas = image_canvas[img_h:img_h * 2, img_w:img_w * 2, :]

        self.draw_valid(image_canvas, valid)

        all_canvas = []
        fs_canvas = []
        if self.freespace_name in gt_result:
            fs_canvas.append(self.draw_freespace_task(total_img_h, gt_result, category_id_to_name_all_tasks,
                                                      is_gt=True))
        if self.freespace_name in pred_result:
            if self.freespace_name in gt_result:
                image_pad = np.zeros(shape=(total_img_h, 20, 3), dtype=np.uint8)
                fs_canvas.append(image_pad)
            fs_canvas.append(self.draw_freespace_task(total_img_h, pred_result, category_id_to_name_all_tasks,
                                                      is_gt=False))

        if gt_result is not None and len(gt_result) > 0:
            all_canvas.append(self.draw_bev(total_img_h, gt_result, category_id_to_name_all_tasks, extra_args=extra_args, is_gt=True))
            if self.planning_name in gt_result:
                for plan_idx, plan_obj in enumerate(gt_result[self.planning_name]):
                    self.draw_frontview_planning(plan_obj, cam_front_canvas, cur_calib, is_gt=True)
        all_canvas.append(image_canvas)
        if pred_result is not None and len(pred_result) > 0:
            all_canvas.append(self.draw_bev(total_img_h, pred_result, category_id_to_name_all_tasks, extra_args=extra_args, is_gt=False))
            if self.planning_name in pred_result:
                for plan_idx, plan_obj in enumerate(pred_result[self.planning_name]):
                    self.draw_frontview_planning(plan_obj, cam_front_canvas, cur_calib, is_gt=False)

        ################ if freespace vismask draw vismask   #############################
        fs_vismask_canvas = []
        if self.freespace_name in gt_result and 'gt_bev_vismask' in gt_result[self.freespace_name]:
            fs_vismask_canvas.append(self.draw_freespace_task(total_img_h, gt_result, category_id_to_name_all_tasks,
                                                              is_gt=True,
                                                              freespace_task='gt_bev_vismask'))
        if self.freespace_name in pred_result and 'freespace_vismask' in pred_result[self.freespace_name]:
            if self.freespace_name in gt_result:
                image_pad = np.zeros(shape=(total_img_h, 20, 3), dtype=np.uint8)
                fs_vismask_canvas.append(image_pad)
            fs_vismask_canvas.append(self.draw_freespace_task(total_img_h, pred_result, category_id_to_name_all_tasks,
                                                              is_gt=False, freespace_task='gt_bev_vismask'))

        ################ if freespace multitype draw multitype   #############################
        fs_multitype_canvas = []
        if self.freespace_name in gt_result and 'gt_bev_freespace_multitype' in gt_result[self.freespace_name]:
            fs_multitype_canvas.append(self.draw_freespace_task(total_img_h, gt_result, category_id_to_name_all_tasks,
                                                                is_gt=True,
                                                                freespace_task='gt_bev_freespace_multitype'))
        if self.freespace_name in pred_result and 'freespace_multitype' in pred_result[self.freespace_name]:
            if self.freespace_name in gt_result:
                image_pad = np.zeros(shape=(total_img_h, 20, 3), dtype=np.uint8)
                fs_multitype_canvas.append(image_pad)
            fs_multitype_canvas.append(self.draw_freespace_task(total_img_h, pred_result, category_id_to_name_all_tasks,
                                                                is_gt=False,
                                                                freespace_task='gt_bev_freespace_multitype'))

        ################ if freespace height draw height   #############################
        fs_height_canvas = []
        if self.freespace_name in gt_result and 'gt_bev_height' in gt_result[self.freespace_name]:
            fs_height_canvas.append(self.draw_freespace_task(total_img_h, gt_result, category_id_to_name_all_tasks,
                                                             is_gt=True,
                                                             freespace_task='gt_bev_height'))
        if self.freespace_name in pred_result and 'freespace_height_cls' in pred_result[self.freespace_name]:
            if self.freespace_name in gt_result:
                image_pad = np.zeros(shape=(total_img_h, 20, 3), dtype=np.uint8)
                fs_height_canvas.append(image_pad)
            fs_height_canvas.append(self.draw_freespace_task(total_img_h, pred_result, category_id_to_name_all_tasks,
                                                             is_gt=False, freespace_task='gt_bev_height'))

        map_seg_canvas = []
        if 'map_seg' in gt_result:
            map_seg_gt = self.draw_map_seg(total_img_h, gt_result['map_seg'], is_gt=True)
            map_seg_canvas.append(map_seg_gt)

        if 'map_seg' in pred_result:
            map_seg_pred = self.draw_map_seg(total_img_h, pred_result['map_seg'], is_gt=False)
            map_seg_canvas.append(map_seg_pred)

        all_canvas = custom_concat(all_canvas, fs_canvas, fs_vismask_canvas, fs_multitype_canvas,
                                   fs_height_canvas, map_seg_canvas=map_seg_canvas)
        all_canvas = cv2.resize(all_canvas, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        return np.transpose(all_canvas, (2, 0, 1))

    def draw_map_seg(self, total_img_h, map_mask, is_gt=False, show_instance=True, thre=0.5):
        bev_h = int((self.front - self.back) / self.bev_h_resolution)
        bev_w = int((self.left - self.right) / self.bev_w_resolution)
        bev_resize_h = total_img_h
        bev_resize_w = int(bev_resize_h / bev_h * bev_w)
        bev_ratio = bev_resize_w / bev_w

        if len(map_mask.shape) == 3:
            seg_img = np.zeros((map_mask.shape[1], map_mask.shape[2], 3)).astype(np.uint8)
        else:
            seg_img = np.zeros((map_mask.shape[0], map_mask.shape[1], 3)).astype(np.uint8)

        if show_instance:
            color_map = get_colormap_for_instance()
            for i in range(1, np.max(map_mask) + 1):
                seg_img[map_mask == i] = color_map[i]
        else:
            color_map = get_colormap_for_map_seg()
            for i in range(0, map_mask.shape[0]):
                seg_img[map_mask[i, ...] >= thre] = color_map[i]

        seg_img_resize = cv2.resize(seg_img, (bev_resize_w, bev_resize_h))
        # draw ego car
        self.draw_ego_car(seg_img_resize, bev_ratio)
        return seg_img_resize

    def pack_infer_visualize(self, image, pred_result, gt_result, valid, metadata, category_id_to_name_all_tasks, b_idx,
                             t_idx, adjusted_calibration, debug_infer, trajectory, extra_args={}):
        # we use a fixed image size for visualization
        img_h, img_w = 768, 960
        image = image.copy()
        for cam_id in image:
            cur_cam_img = image[cam_id]
            cur_cam_img = 128 + 128 * cur_cam_img
            cur_cam_img = np.transpose(cur_cam_img, (1, 2, 0))
            cur_cam_img = cur_cam_img.astype(np.uint8)
            cur_cam_img = cv2.cvtColor(cur_cam_img, cv2.COLOR_YUV2RGB)
            image[cam_id] = cur_cam_img
        assert img_h % 3 == 0

        image = self.project_to_image_and_draw(image, pred_result, b_idx, t_idx, adjusted_calibration)

        if 'fisheye_front' in image:
            if 'camera_front_30fov' not in image:
                # 1front + 4fish + 1rear
                total_img_h = img_h * 4 + img_h // 3
                total_img_w = img_w * 3
                image_canvas = np.zeros(shape=(total_img_h, total_img_w, 3), dtype=np.uint8)
                image_canvas[:image['camera_front'].shape[0], 480:480 + image['camera_front'].shape[1], :] = image[
                    'camera_front']
                image_canvas[image['camera_front'].shape[0]:image['camera_front'].shape[0] + img_h, img_w:img_w * 2,
                :] = image['fisheye_front']
                image_canvas[img_h * 2 + img_h // 3:img_h * 3 + img_h // 3, img_w:img_w * 2, :] = image['fisheye_rear']
                if 'camera_rear' in image:
                    image_canvas[img_h * 3 + img_h // 3:image['camera_rear'].shape[0] + img_h * 3 + img_h // 3,
                    img_w:img_w * 2, :] = image['camera_rear']
                elif 'camera_rear_wide' in image:
                    image_canvas[img_h * 3 + img_h // 3:image['camera_rear_wide'].shape[0] + img_h * 3 + img_h // 3,
                    img_w:img_w * 2, :] = image['camera_rear_wide']
                image_canvas[img_h + img_h * 2 // 3:img_h * 2 + img_h * 2 // 3, :img_w, :] = image['fisheye_left']
                image_canvas[img_h + img_h * 2 // 3:img_h * 2 + img_h * 2 // 3, img_w * 2:, :] = image['fisheye_right']
            else:
                # 1front + 1narrow + 4cycle + 1rear
                total_img_h = img_h * 3
                total_img_w = img_w * 3
                margin = 4
                image_canvas = np.zeros(shape=(total_img_h, total_img_w, 3), dtype=np.uint8)
                h_30fov, w_30fov = image['camera_front_30fov'].shape[:2]
                resized_h = int(h_30fov * total_img_w / w_30fov)
                image_canvas[img_h - resized_h - margin:img_h - margin, :, :] = cv2.resize(image['camera_front_30fov'],
                                                                                           (total_img_w,
                                                                                            resized_h))  # top mid
                image_canvas[img_h:img_h * 2, :img_w, :] = image['fisheye_front']
                image_canvas[img_h:img_h * 2, img_w:img_w * 2, :] = image['camera_front']
                image_canvas[img_h:img_h * 2, img_w * 2:img_w * 3, :] = image['fisheye_right']
                image_canvas[img_h * 2:img_h * 3, :img_w, :] = image['fisheye_rear']
                if 'camera_rear' in image:
                    image_canvas[img_h * 2:img_h * 3, img_w:img_w * 2, :] = image['camera_rear']
                elif 'camera_rear_wide' in image:
                    image_canvas[img_h * 2:img_h * 3, img_w:img_w * 2, :] = image['camera_rear_wide']
                image_canvas[img_h * 2:img_h * 3, img_w * 2:img_w * 3, :] = image['fisheye_left']

        else:
            # 1front + 1narrow + 4cycle + 1rear
            total_img_h = img_h * 3
            total_img_w = img_w * 3

            for cam_id in image:
                cur_cam_img = image[cam_id]
                cur_cam_img = cv2.resize(cur_cam_img, (img_w, img_h))
                image[cam_id] = cur_cam_img

            image_canvas = np.zeros(shape=(total_img_h, total_img_w, 3), dtype=np.uint8)
            if 'camera_front_30fov' in image:
                image_canvas[:img_h, img_w:img_w * 2, :] = image['camera_front_30fov']  # top mid
            image_canvas[img_h:img_h * 2, :img_w, :] = image['camera_front_left']
            image_canvas[img_h:img_h * 2, img_w:img_w * 2, :] = image['camera_front']
            image_canvas[img_h:img_h * 2, img_w * 2:img_w * 3, :] = image['camera_front_right']
            if 'camera_rear_right' in image:
                image_canvas[img_h * 2:img_h * 3, :img_w, :] = image['camera_rear_right']
            if 'camera_rear' in image:
                image_canvas[img_h * 2:img_h * 3, img_w:img_w * 2, :] = image['camera_rear']
            elif 'camera_rear_wide' in image:
                image_canvas[img_h * 2:img_h * 3, img_w:img_w * 2, :] = image['camera_rear_wide']
            image_canvas[img_h * 2:img_h * 3, img_w * 2:img_w * 3, :] = image['camera_rear_left']

        self.draw_valid(image_canvas, valid)
        self.draw_metadata(image_canvas, metadata)

        all_canvas = []
        fs_canvas = []
        if self.freespace_name in gt_result:
            fs_canvas.append(self.draw_freespace_task(total_img_h, gt_result, category_id_to_name_all_tasks,
                                                      is_gt=True))
        if self.freespace_name in pred_result:
            if self.freespace_name in gt_result:
                image_pad = np.zeros(shape=(total_img_h, 20, 3), dtype=np.uint8)
                fs_canvas.append(image_pad)
            fs_canvas.append(self.draw_freespace_task(total_img_h, pred_result, category_id_to_name_all_tasks,
                                                      is_gt=False))

        if 'fisheye_front' in image and 'camera_front_30fov' not in image:
            cam_front_canvas = image_canvas[:img_h, img_w:img_w * 2, :]
        else:
            cam_front_canvas = image_canvas[img_h:img_h * 2, img_w:img_w * 2, :]

        cur_calib_idx = b_idx * t_idx + t_idx
        cur_calib = select_calib_by_idx(flatten_calibration(adjusted_calibration), cur_calib_idx)
        if gt_result is not None and len(gt_result) > 0:
            all_canvas.append(self.draw_bev(total_img_h, gt_result, category_id_to_name_all_tasks, is_gt=True, extra_args=extra_args))
            if self.planning_name in gt_result:
                for plan_idx, plan_obj in enumerate(gt_result[self.planning_name]):
                    self.draw_frontview_planning(plan_obj, cam_front_canvas, cur_calib, is_gt=True)
        all_canvas.append(image_canvas)
        if pred_result is not None and len(pred_result) > 0:
            all_canvas.append(self.draw_bev(total_img_h, pred_result, category_id_to_name_all_tasks, is_gt=False,
                                            debug_infer=debug_infer, trajectory=trajectory, extra_args=extra_args))
            if self.planning_name in pred_result:
                for plan_idx, plan_obj in enumerate(pred_result[self.planning_name]):
                    self.draw_frontview_planning(plan_obj, cam_front_canvas, cur_calib, is_gt=False)

        ################ if freespace vismask draw vismask   #############################
        fs_vismask_canvas = []
        if self.freespace_name in gt_result and 'gt_bev_vismask' in gt_result[self.freespace_name]:
            fs_vismask_canvas.append(self.draw_freespace_task(total_img_h, gt_result, category_id_to_name_all_tasks,
                                                              is_gt=True,
                                                              freespace_task='gt_bev_vismask'))
        if self.freespace_name in pred_result and 'freespace_vismask' in pred_result[self.freespace_name]:
            if self.freespace_name in gt_result:
                image_pad = np.zeros(shape=(total_img_h, 20, 3), dtype=np.uint8)
                fs_vismask_canvas.append(image_pad)
            fs_vismask_canvas.append(self.draw_freespace_task(total_img_h, pred_result, category_id_to_name_all_tasks,
                                                              is_gt=False, freespace_task='gt_bev_vismask'))

        ################ if freespace multitype draw multitype   #############################
        fs_multitype_canvas = []
        if self.freespace_name in gt_result and 'gt_bev_freespace_multitype' in gt_result[self.freespace_name]:
            fs_multitype_canvas.append(self.draw_freespace_task(total_img_h, gt_result, category_id_to_name_all_tasks,
                                                                is_gt=True,
                                                                freespace_task='gt_bev_freespace_multitype'))
        if self.freespace_name in pred_result and 'freespace_multitype' in pred_result[self.freespace_name]:
            if self.freespace_name in gt_result:
                image_pad = np.zeros(shape=(total_img_h, 20, 3), dtype=np.uint8)
                fs_multitype_canvas.append(image_pad)
            fs_multitype_canvas.append(self.draw_freespace_task(total_img_h, pred_result, category_id_to_name_all_tasks,
                                                                is_gt=False,
                                                                freespace_task='gt_bev_freespace_multitype'))

        ################ if freespace height draw height   #############################
        fs_height_canvas = []
        if self.freespace_name in gt_result and 'gt_bev_height' in gt_result[self.freespace_name]:
            fs_height_canvas.append(self.draw_freespace_task(total_img_h, gt_result, category_id_to_name_all_tasks,
                                                             is_gt=True, freespace_task='gt_bev_height'))
        if self.freespace_name in pred_result and 'freespace_height_cls' in pred_result[self.freespace_name]:
            if self.freespace_name in gt_result:
                image_pad = np.zeros(shape=(total_img_h, 20, 3), dtype=np.uint8)
                fs_height_canvas.append(image_pad)
            fs_height_canvas.append(self.draw_freespace_task(total_img_h, pred_result, category_id_to_name_all_tasks,
                                                             is_gt=False, freespace_task='gt_bev_height'))

        map_seg_canvas = []
        if 'map_seg' in gt_result:
            map_seg_gt = self.draw_map_seg(total_img_h, gt_result['map_seg'], is_gt=True)
            map_seg_canvas.append(map_seg_gt)

        if 'map_seg' in pred_result:
            map_seg_pred = self.draw_map_seg(total_img_h, pred_result['map_seg'], is_gt=False)
            map_seg_canvas.append(map_seg_pred)

        all_canvas = custom_concat(all_canvas, fs_canvas, fs_vismask_canvas, fs_multitype_canvas,
                                   fs_height_canvas, is_pack_infer=True,
                                   map_seg_canvas=map_seg_canvas)
        all_canvas = cv2.resize(all_canvas, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        return np.transpose(all_canvas, (2, 0, 1))

    def project_to_image(self, pt_3d, intrinsic, extrinsic, dist_coeffs, height, width, is_fisheye):
        undistorted_cam_pts = np.dot(intrinsic, np.dot(extrinsic, pt_3d)[:3])

        scale = undistorted_cam_pts[2, :]
        depth_valid = scale > 0
        undistorted_cam_pts = np.array([undistorted_cam_pts[0] / scale, undistorted_cam_pts[1] / scale])
        undistorted_cam_pts = undistorted_cam_pts.transpose()

        distorted_cam_pts = self.distort(undistorted_cam_pts, intrinsic, dist_coeffs, is_fisheye)
        distorted_x_valid = (0 < distorted_cam_pts[:, 0]) * (distorted_cam_pts[:, 0] < width)
        distorted_y_valid = (0 < distorted_cam_pts[:, 1]) * (distorted_cam_pts[:, 1] < height)
        distorted_valid = distorted_x_valid * distorted_y_valid

        if is_fisheye:
            valid = distorted_valid * depth_valid
        else:
            pts_left = np.arange(height)
            pts_left = np.vstack((np.zeros_like(pts_left), pts_left)).T
            undistorted_pts_left = self.undistort(pts_left, intrinsic, dist_coeffs, is_fisheye)
            undistorted_min = undistorted_pts_left[:, 0].min()

            pts_right = np.arange(height)
            pts_right = np.vstack((np.ones_like(pts_right) * width, pts_right)).T
            undistorted_pts_right = self.undistort(pts_right, intrinsic, dist_coeffs, is_fisheye)
            undistorted_max = undistorted_pts_right[:, 0].max()

            undistorted_valid = (undistorted_min < undistorted_cam_pts[:, 0]) * \
                                (undistorted_cam_pts[:, 0] < undistorted_max)
            valid = distorted_valid * depth_valid * undistorted_valid

        return distorted_cam_pts, valid

    def distort(self, pts, intrinsic, dist_coeffs, is_fisheye):
        pts = np.array(pts).reshape((-1, 1, 2)).astype(np.float32)
        rtemp = ttemp = np.array([0, 0, 0], dtype='float32')
        # normalize the undistorted pts
        pts[:, :, 0] = (pts[:, :, 0] - intrinsic[0, 2]) / intrinsic[0, 0]
        pts[:, :, 1] = (pts[:, :, 1] - intrinsic[1, 2]) / intrinsic[1, 1]
        pts_3d = cv2.convertPointsToHomogeneous(pts)
        if is_fisheye:
            dist_coeffs = dist_coeffs[:, :4]
            distorted_pts, _ = cv2.fisheye.projectPoints(pts_3d, rtemp, ttemp, intrinsic, dist_coeffs)
        else:
            distorted_pts, _ = cv2.projectPoints(pts_3d, rtemp, ttemp, intrinsic, dist_coeffs)
        return np.squeeze(distorted_pts, axis=1)

    def undistort(self, pts, intrinsic, dist_coeffs, is_fisheye):
        pts = np.array(pts).reshape((-1, 1, 2)).astype(np.float32)
        if is_fisheye:
            dist_coeffs = dist_coeffs[:, :4]
            undistorted_pts = cv2.fisheye.undistortPoints(
                pts, intrinsic, dist_coeffs, P=intrinsic
            )
        else:
            undistorted_pts = cv2.undistortPoints(pts, intrinsic, dist_coeffs, P=intrinsic)

        return np.squeeze(undistorted_pts)

    def project_to_image_and_draw(self, images, pred_result, b_idx, t_idx, adjusted_calibration):
        for camera_name in images:
            h, w, c = images[camera_name].shape
            img = images[camera_name]
            is_fisheye = 'fisheye' in camera_name

            if t_idx == None:
                extrinsic = adjusted_calibration[camera_name]['extrinsic'].detach().cpu().numpy()
                intrinsic = adjusted_calibration[camera_name]['intrinsic'].detach().cpu().numpy()
                distCoeffs = adjusted_calibration[camera_name]['distCoeffs'].detach().cpu().numpy()
            elif len(adjusted_calibration[camera_name]['extrinsic'].shape) == 2:
                extrinsic = adjusted_calibration[camera_name]['extrinsic'].detach().cpu().numpy()
                intrinsic = adjusted_calibration[camera_name]['intrinsic'].detach().cpu().numpy()
                distCoeffs = adjusted_calibration[camera_name]['distCoeffs'].detach().cpu().numpy()
            elif len(adjusted_calibration[camera_name]['extrinsic'].shape) == 3:
                extrinsic = adjusted_calibration[camera_name]['extrinsic'][t_idx, :, :].detach().cpu().numpy()
                intrinsic = adjusted_calibration[camera_name]['intrinsic'][t_idx, :, :].detach().cpu().numpy()
                distCoeffs = adjusted_calibration[camera_name]['distCoeffs'][t_idx, :, :].detach().cpu().numpy()
            elif len(adjusted_calibration[camera_name]['extrinsic'].shape) == 4:
                extrinsic = adjusted_calibration[camera_name]['extrinsic'][b_idx, t_idx, :, :].detach().cpu().numpy()
                intrinsic = adjusted_calibration[camera_name]['intrinsic'][b_idx, t_idx, :, :].detach().cpu().numpy()
                distCoeffs = adjusted_calibration[camera_name]['distCoeffs'][b_idx, t_idx, :, :].detach().cpu().numpy()

            for task_name in pred_result:
                if task_name == self.map_name:
                    reference_points = pred_result[task_name]
                    for idx, ref_obj in enumerate(reference_points):
                        pts = ref_obj['pts']
                        slot_rod_pt = ref_obj.get('slot_rod_pt', None)

                        pts = np.concatenate([pts, np.zeros((pts.shape[0], 1), dtype=pts.dtype),
                                              np.ones((pts.shape[0], 1), dtype=pts.dtype)],
                                             axis=-1).T

                        if slot_rod_pt is not None:
                            # slot_rod_pt = np.array(slot_rod_pt)
                            slot_rod_pt = np.array(slot_rod_pt).reshape(2, 2)
                            slot_rod_pt = np.concatenate(
                                [slot_rod_pt, np.zeros((slot_rod_pt.shape[0], 1), dtype=slot_rod_pt.dtype),
                                 np.ones((slot_rod_pt.shape[0], 1), dtype=slot_rod_pt.dtype)],
                                axis=-1).T

                            proj_slot_rod_pt, valid_slot_rod_pt = self.project_to_image(slot_rod_pt, intrinsic,
                                                                                        extrinsic, distCoeffs, h, w,
                                                                                        is_fisheye=is_fisheye)

                        proj_pts, valid_pts = self.project_to_image(pts, intrinsic, extrinsic, distCoeffs, h, w,
                                                                    is_fisheye=is_fisheye)

                        if len(proj_pts) > 4:
                            for j in range(len(proj_pts)):
                                if valid_pts[j]:
                                    cv2.circle(img, (int(proj_pts[j, 0]), int(proj_pts[j, 1])),
                                               radius=6, color=colors[idx % len(colors)], thickness=-1)
                        else:
                            if slot_rod_pt is not None:
                                for k in range(len(proj_slot_rod_pt) - 1):
                                    if valid_slot_rod_pt[k] and valid_slot_rod_pt[k + 1]:
                                        cv2.line(img, (int(proj_slot_rod_pt[0, 0]), int(proj_slot_rod_pt[0, 1])),
                                                 (int(proj_slot_rod_pt[1, 0]), int(proj_slot_rod_pt[1, 1])),
                                                 color=colors[idx % len(colors)],
                                                 lineType=cv2.LINE_AA, thickness=4)
                            for j in range(len(proj_pts) - 1):
                                if valid_pts[j] and valid_pts[j + 1]:
                                    cv2.line(img, (int(proj_pts[j, 0]), int(proj_pts[j, 1])),
                                             (int(proj_pts[j + 1, 0]), int(proj_pts[j + 1, 1])),
                                             color=colors[idx % len(colors)],
                                             lineType=cv2.LINE_AA, thickness=4)

                if task_name == self.obstacle_name:
                    objs = pred_result[task_name]
                    vis_pts_list = []
                    for idx, obj in enumerate(objs):
                        X = obj['X']
                        Y = obj['Y']
                        Z = obj['H'] / 2
                        L = obj['L']
                        W = obj['W']
                        H = obj['H']
                        yaw = obj['yaw']
                        box = Box3d(X, Y, Z, L, W, H, yaw)
                        pts = box.corners
                        pad = np.ones((1, pts.shape[1]), dtype=pts.dtype)
                        vis_pts = np.concatenate([pts, pad], axis=0)
                        vis_pts_list.append(vis_pts)

                    if vis_pts_list != []:
                        all_instance_pts = np.stack(vis_pts_list, axis=0).transpose(0, 2, 1)
                        all_instance_pts = all_instance_pts.reshape(-1, all_instance_pts.shape[-1]).transpose()
                        proj_pts_all, valid_pts_all = self.project_to_image(all_instance_pts, intrinsic, extrinsic,
                                                                            distCoeffs, h, w,
                                                                            is_fisheye=is_fisheye)
                        proj_pts_all = proj_pts_all.reshape(-1, 8, 2)
                        valid_pts_all = valid_pts_all.reshape(-1, 8)
                        for idx, (proj_pts, valid_pts) in enumerate(zip(proj_pts_all, valid_pts_all)):
                            proj_pts = proj_pts.astype(np.int32)
                            if np.sum(valid_pts) == 8:
                                cv2.line(img, tuple(proj_pts[1][:2]), tuple(proj_pts[5][:2]), colors[idx % len(colors)],
                                         4)
                                cv2.line(img, tuple(proj_pts[5][:2]), tuple(proj_pts[4][:2]), colors[idx % len(colors)],
                                         4)
                                cv2.line(img, tuple(proj_pts[4][:2]), tuple(proj_pts[0][:2]), colors[idx % len(colors)],
                                         4)
                                cv2.line(img, tuple(proj_pts[1][:2]), tuple(proj_pts[2][:2]), colors[idx % len(colors)],
                                         4)
                                cv2.line(img, tuple(proj_pts[4][:2]), tuple(proj_pts[7][:2]), colors[idx % len(colors)],
                                         4)
                                cv2.line(img, tuple(proj_pts[5][:2]), tuple(proj_pts[6][:2]), colors[idx % len(colors)],
                                         4)
                                cv2.line(img, tuple(proj_pts[0][:2]), tuple(proj_pts[3][:2]), colors[idx % len(colors)],
                                         4)
                                cv2.line(img, tuple(proj_pts[3][:2]), tuple(proj_pts[2][:2]), colors[idx % len(colors)],
                                         4)
                                cv2.line(img, tuple(proj_pts[2][:2]), tuple(proj_pts[6][:2]), colors[idx % len(colors)],
                                         4)
                                cv2.line(img, tuple(proj_pts[6][:2]), tuple(proj_pts[7][:2]), colors[idx % len(colors)],
                                         4)
                                cv2.line(img, tuple(proj_pts[7][:2]), tuple(proj_pts[3][:2]), colors[idx % len(colors)],
                                         4)
                                cv2.line(img, tuple(proj_pts[0][:2]), tuple(proj_pts[1][:2]), colors[idx % len(colors)],
                                         4)

            images[camera_name] = img

        return images

    @staticmethod
    def draw_valid(image_canvas, valid):
        color = (255, 0, 0)
        thickness = 2
        font_scale = 3
        x_start = 10
        y_start = 50
        y_per_line = 45
        if valid is not None:
            idx = 0
            for key, value in valid.items():
                if value < 1:
                    cv2.putText(image_canvas, f'{key} gt is invalid', (x_start, y_start + y_per_line * idx),
                                cv2.FONT_HERSHEY_PLAIN, font_scale,
                                color=color, thickness=thickness)
                    idx += 1

    def draw_trajectory(self, canvas, trajectory, bev_ratio, color=(255, 0, 255)):
        bottom, right, top, left = self.back, self.right, self.front, self.left
        traj = np.array([t.cpu().numpy() for t in trajectory])
        traj[:, 0] = (top - traj[:, 0]) / self.bev_h_resolution * bev_ratio
        traj[:, 1] = (left - traj[:, 1]) / self.bev_w_resolution * bev_ratio
        traj[:, [1, 0]] = traj[:, [0, 1]]
        traj = traj.astype(np.int32)

        for idx, pt in enumerate(traj):
            cv2.circle(canvas, pt, 4, color=color, thickness=-1)

    @staticmethod
    def draw_metadata(image_canvas, metadata):
        model_version = metadata.get('model_version', None)
        map_conf = metadata.get('map_conf', None)
        obstacle_conf = metadata.get('obstacle_conf', None)
        logic_conf = metadata.get('logic_conf', None)
        time_stamp = metadata.get('time_stamp', None)
        color = (255, 255, 0)
        thickness = 2
        font_scale = 3
        x_start = 15
        y_start = 50
        y_per_line = 45
        if model_version is not None:
            h, w, _ = image_canvas.shape
            filename_parts = model_version.split('/')
            major_name = '/'.join(filename_parts[len(filename_parts) - 2:])
            model_version = 'model_version: ' + major_name
            cv2.putText(image_canvas, model_version, (x_start, y_start), cv2.FONT_HERSHEY_PLAIN,
                        font_scale, color=color, thickness=thickness)
        if logic_conf is not None:
            logic_conf = 'logic_conf: ' + str(logic_conf)
            cv2.putText(image_canvas, logic_conf, (x_start, y_start + y_per_line), cv2.FONT_HERSHEY_PLAIN, font_scale,
                        color=color, thickness=thickness)
        if map_conf is not None:
            map_conf = 'map_conf: ' + str(map_conf)
            cv2.putText(image_canvas, map_conf, (x_start, y_start + 2 * y_per_line), cv2.FONT_HERSHEY_PLAIN, font_scale,
                        color=color, thickness=thickness)
        if obstacle_conf is not None:
            obstacle_conf = 'obstacle_conf: ' + str(obstacle_conf)
            cv2.putText(image_canvas, obstacle_conf, (x_start, y_start + 3 * y_per_line), cv2.FONT_HERSHEY_PLAIN,
                        font_scale,
                        color=color, thickness=thickness)
        if time_stamp is not None:
            time_stamp = 'time_stamp: ' + str(time_stamp)
            cv2.putText(image_canvas, time_stamp, (x_start, y_start + 4 * y_per_line), cv2.FONT_HERSHEY_PLAIN,
                        font_scale,
                        color=color, thickness=thickness)

    def pnp_visualize(
        self,
        images,
        pred_result,
        gt_result,
        category_id_to_name_all_tasks,
        fig_size = (6, 6),
        pixels = 500,
        extra_args={}
    ):
        fig, ax = plt.subplots(figsize=fig_size, dpi = pixels)
        ax.set_xlim((-100, 100))
        ax.set_ylim((-50, 150))
        if gt_result is not None and len(gt_result) > 0:
            ax = self.plot_pnp_raw_data(
                plt_ax=ax,
                pred_or_gt_result=gt_result,
                category_id_to_name_all_tasks=category_id_to_name_all_tasks,
                is_gt=True,
            )

        if pred_result is not None and len(pred_result) > 0:
            ax = self.plot_pnp_raw_data(
                plt_ax=ax,
                pred_or_gt_result=pred_result,
                category_id_to_name_all_tasks=category_id_to_name_all_tasks,
                is_gt=False,
                extra_args=extra_args,
            )
        plot_ego_car(ax)
        add_all_images_to_figure(fig, images)
        ax.tick_params(axis='x', labelsize=5)
        ax.tick_params(axis='y', labelsize=5)
        ax.legend(fontsize=5, loc="upper right")
        return fig

    def plot_pnp_raw_data(
        self,
        plt_ax,
        pred_or_gt_result,
        category_id_to_name_all_tasks,
        is_gt,
        extra_args = {},
    ):
        if self.map_name in pred_or_gt_result:
            for polyline_idx, polyline_obj in enumerate(pred_or_gt_result[self.map_name]):
                plot_map_lines(plt_ax, polyline_obj, category_id_to_name_all_tasks[self.map_name])

        if self.logic_name in pred_or_gt_result:
            for _, log_obj in enumerate(pred_or_gt_result[self.logic_name]):
                plot_guideline(plt_ax, log_obj, is_gt)

        if self.planning_name in pred_or_gt_result:
            for _, plan_obj in enumerate(pred_or_gt_result[self.planning_name]):
                plot_ego_planning(plt_ax, plan_obj, is_gt)

        if self.obstacle_name in pred_or_gt_result:
            for _, bbox_obj in enumerate(pred_or_gt_result[self.obstacle_name]):
                plot_obstacle_bbox(plt_ax, bbox_obj)
        if 'navi_info_resample' in extra_args:
            plot_navi_line(plt_ax, extra_args['navi_info_resample'])

        return plt_ax

    def draw_bev(self,
                 total_img_h,
                 pred_or_gt_result,
                 category_id_to_name_all_tasks,
                 is_gt,
                 extra_args = {},
                 debug_infer=False,
                 trajectory=None):
        bev_h = int((self.front - self.back) / self.bev_h_resolution)
        bev_w = int((self.left - self.right) / self.bev_w_resolution)
        bev_canvas = np.zeros(shape=(bev_h, bev_w, 3), dtype=np.uint8)
        bev_resize_h = total_img_h
        bev_resize_w = int(bev_resize_h / bev_h * bev_w)
        bev_canvas = cv2.resize(bev_canvas, (bev_resize_w, bev_resize_h))
        bev_ratio = bev_resize_w / bev_w
        if self.vis_bev_grid:
            self.draw_2d_grid(bev_canvas, bev_ratio)
        # draw ego car
        self.draw_ego_car(bev_canvas, bev_ratio)
        # draw trajectory
        if trajectory is not None:
            self.draw_trajectory(bev_canvas, trajectory, bev_ratio)
        # draw map
        if self.map_name in pred_or_gt_result:
            for polyline_idx, polyline_obj in enumerate(pred_or_gt_result[self.map_name]):
                conf_color = colors[polyline_idx % len(colors)]
                self.draw_each_polyline(polyline_obj, bev_canvas, bev_ratio,
                                        category_id_to_name_all_tasks[self.map_name], debug_infer=debug_infer,
                                        conf_color=conf_color)
        # draw logic
        if self.logic_name in pred_or_gt_result:
            for plan_idx, plan_obj in enumerate(pred_or_gt_result[self.logic_name]):
                self.draw_ego_planning(plan_obj, bev_canvas, bev_ratio, is_gt)
            if 'navi_info' in extra_args:
                self.draw_navi(bev_canvas, bev_ratio, extra_args['navi_info'])
        # draw obstacle
        if self.obstacle_name in pred_or_gt_result:
            for _, bbox_obj in enumerate(pred_or_gt_result[self.obstacle_name]):
                self.draw_each_bbox(bbox_obj, bev_canvas, bev_ratio, category_id_to_name_all_tasks[self.obstacle_name],
                                    is_gt, debug_infer=debug_infer)
                self.draw_each_trajectory(bbox_obj, bev_canvas, bev_ratio, is_gt)

        # draw planning
        if self.planning_name in pred_or_gt_result:
            for _, plan_obj in enumerate(pred_or_gt_result[self.planning_name]):
                self.draw_ego_planning(plan_obj, bev_canvas, bev_ratio, is_gt)
            if 'navi_info' in extra_args:
                self.draw_navi(bev_canvas, bev_ratio, extra_args['navi_info'])
        return bev_canvas

    def draw_2d_grid(self, bev_canvas, bev_ratio):
        h_lines = np.arange(self.left, self.right, -self.vis_grid_w)
        v_lines = np.arange(self.back, self.front, self.vis_grid_h)
        grid_color = (74, 74, 74)
        for u in h_lines:
            line_u = int(self.left / self.bev_h_resolution) - u / self.bev_w_resolution
            line_u = int(line_u * bev_ratio)
            line_v0 = 0
            line_v1 = bev_canvas.shape[0] - 1
            cv2.line(bev_canvas, tuple([line_u, line_v0]), tuple([line_u, line_v1]),
                     grid_color, 2)
        for v in v_lines:
            line_v = int(self.front / self.bev_h_resolution) - v / self.bev_h_resolution
            line_v = int(line_v * bev_ratio)
            line_u0 = 0
            line_u1 = bev_canvas.shape[1] - 1
            cv2.line(bev_canvas, tuple([line_u0, line_v]), tuple([line_u1, line_v]),
                     grid_color, 2)

    def draw_ego_car(self, bev_canvas, bev_ratio, freespace_roi=None):
        ego_l = 4.8  # fake data
        ego_w = 2.0  # fake data
        cam2vcs_distance = 1.0  # fake data
        ego_box = Box3d(ego_l / 2 - cam2vcs_distance, 0, 0, ego_l, ego_w, 0, 0)
        ego_pts = ego_box.bottom_corners()[:2].T
        if freespace_roi is not None:
            ego_pts[:, 0] = int(freespace_roi[1] / self.bev_h_resolution) - ego_pts[:, 0] / self.bev_h_resolution
            ego_pts[:, 1] = int(freespace_roi[0] / self.bev_w_resolution) - ego_pts[:, 1] / self.bev_w_resolution
        else:
            ego_pts[:, 0] = int(self.front / self.bev_h_resolution) - ego_pts[:, 0] / self.bev_h_resolution
            ego_pts[:, 1] = int(self.left / self.bev_w_resolution) - ego_pts[:, 1] / self.bev_w_resolution
        ego_pts[:, [1, 0]] = ego_pts[:, [0, 1]]  # xy transpose
        ego_pts = (ego_pts * bev_ratio).astype(int)
        ego_color = (192, 192, 192)  # silvery gray
        ego_points = np.array(
            [tuple(ego_pts[0][:2]), tuple(ego_pts[1][:2]),
             tuple(ego_pts[2][:2]), tuple(ego_pts[3][:2])])
        cv2.fillPoly(bev_canvas, [ego_points], ego_color)

    def draw_each_polyline(self, polyline_obj, bev_canvas, bev_ratio, category_id_to_name, debug_infer=None,
                           conf_color=None):
        polyline_pts = polyline_obj['pts']  # num_pts,2
        polyline_pts_draw = []
        for point_idx in range(len(polyline_pts)):
            poly_y = int(self.front / self.bev_h_resolution) - polyline_pts[point_idx][0] / self.bev_h_resolution
            poly_x = int(self.left / self.bev_w_resolution) - polyline_pts[point_idx][1] / self.bev_w_resolution
            poly_y = int(poly_y * bev_ratio)
            poly_x = int(poly_x * bev_ratio)
            polyline_pts_draw.append((poly_x, poly_y))

        visibility = polyline_obj.get('visibility', [1.0] * len(polyline_pts))
        category_name = category_id_to_name[polyline_obj['category']]
        if category_name == 'roadedge':
            polyline_line_color = (255, 0, 0)  # red
            if self.enable_visibility:
                draw_polyline_with_visibility(bev_canvas, polyline_pts_draw,
                                              polyline_line_color, visibility,
                                              isClosed=False, thickness=3)
            else:
                polyline_pts_draw = np.expand_dims(np.array(polyline_pts_draw), axis=0).astype(np.int32)
                # draw polyline for road boundary
                cv2.polylines(bev_canvas, polyline_pts_draw, isClosed=False, color=polyline_line_color,
                              thickness=3)
        elif category_name == 'lane':
            for i in range(len(polyline_pts_draw)):
                if 'laneline_color' in polyline_obj:
                    cur_polyline_color = polyline_obj['laneline_color'][i]
                    if cur_polyline_color == 0:
                        polyline_color = (255, 255, 255)  # white
                    elif cur_polyline_color == 1:
                        polyline_color = (255, 255, 0)  # yellow
                    else:  # unknown
                        polyline_color = (192, 192, 192)  # silvery gray
                else:
                    polyline_color = (192, 192, 192)  # silvery gray

                cur_polyline_type = polyline_obj['laneline_type'][i]
                next_i = min(len(polyline_pts_draw) - 1, i + 1)
                if self.enable_visibility:
                    polyline_color = get_visibility_color(visibility[i], polyline_color)
                if cur_polyline_type == 0:  # draw segment for solid lines
                    next_polyline_type = polyline_obj['laneline_type'][next_i]
                    if next_polyline_type == cur_polyline_type:
                        cv2.line(bev_canvas, polyline_pts_draw[i], polyline_pts_draw[next_i],
                                 polyline_color, 4)
                    else:
                        cv2.circle(bev_canvas, polyline_pts_draw[i], radius=4,
                                   color=polyline_color, thickness=-1)
                elif cur_polyline_type == 1:  # draw dot for dashed lines
                    cv2.circle(bev_canvas, polyline_pts_draw[i], radius=5,
                               color=polyline_color, thickness=-1)
                elif cur_polyline_type == 2:
                    direction_length = np.linalg.norm(
                        np.array(polyline_pts_draw[i]) - np.array(polyline_pts_draw[next_i]))
                    if direction_length > 1e-5:
                        tip_length = 16 / direction_length
                        next_polyline_type = polyline_obj['laneline_type'][next_i]
                        if next_polyline_type == cur_polyline_type:
                            cv2.arrowedLine(bev_canvas, polyline_pts_draw[i], polyline_pts_draw[next_i], polyline_color,
                                            3, 5,
                                            0, tip_length)
                elif cur_polyline_type == 3:
                    start_point = np.array(polyline_pts_draw[i])
                    end_point = np.array(polyline_pts_draw[next_i])
                    direction = end_point - start_point
                    direction_length = np.linalg.norm(direction)
                    tip_angle = 45
                    if direction_length > 1e-5:
                        tip_length = 16 / direction_length
                        angle_rad = np.deg2rad(tip_angle)
                        # Rotate direction vector by +tip_angle
                        left_wing = np.array([
                            np.cos(angle_rad) * direction[0] - np.sin(angle_rad) * direction[1],
                            np.sin(angle_rad) * direction[0] + np.cos(angle_rad) * direction[1]
                        ]) * tip_length

                        # Rotate direction vector by -tip_angle
                        right_wing = np.array([
                            np.cos(-angle_rad) * direction[0] - np.sin(-angle_rad) * direction[1],
                            np.sin(-angle_rad) * direction[0] + np.cos(-angle_rad) * direction[1]
                        ]) * tip_length

                        # Calculate vertices of the arrow tip
                        arrow_tip_left = np.array(end_point) - left_wing
                        arrow_tip_right = np.array(end_point) - right_wing
                        cv2.line(bev_canvas, tuple(arrow_tip_left.astype(int)), tuple(end_point), polyline_color, 3)
                        cv2.line(bev_canvas, tuple(arrow_tip_right.astype(int)), tuple(end_point), polyline_color, 3)
        elif category_name == 'arrow':
            height, width = bev_canvas.shape[:2]
            polyline_pts_draw = np.array(polyline_pts_draw)
            # arrow_type and arrow_yaw is instance level attribute
            arrow_type = polyline_obj['arrow_type']
            if arrow_type < 0:
                arrow_type = 0
            yaw = polyline_obj['arrow_yaw']
            edge = polyline_pts_draw[-1] - polyline_pts_draw[0]
            h = np.linalg.norm(edge)
            mid_pt = (polyline_pts_draw[-1] + polyline_pts_draw[0]) / 2
            img = cv2.imread(f'assets/imgs/{arrow_type}.jpg')[..., ::-1]
            w = h * img.shape[1] / img.shape[0]
            canvas = np.zeros_like(bev_canvas)
            width_thre = 100
            ratio = width_thre / max(width_thre, w)
            box_points = cv2.boxPoints((mid_pt, (w * ratio, h * ratio), 0))
            center_x, center_y = mid_pt
            box_points[:, 0] = np.minimum(np.maximum(box_points[:, 0], 0), width - 1)
            box_points[:, 1] = np.minimum(np.maximum(box_points[:, 1], 0), height - 1)
            left = int(min(box_points[:, 0]))
            right = int(max(box_points[:, 0]))
            top = int(min(box_points[:, 1]))
            bottom = int(max(box_points[:, 1]))
            if right > left and bottom > top:
                if self.enable_visibility:
                    avg_visibility = np.mean(visibility)
                    if avg_visibility < 0.5:
                        color_mask = np.zeros_like(img)
                        img = cv2.addWeighted(img, 0.6, color_mask, 0.4, 0)
                    else:
                        color_mask = np.ones_like(img) * 255
                        img = cv2.addWeighted(img, 1.0, color_mask, 0.2, 0)
                canvas[top: bottom, left: right] = cv2.resize(img, (right - left, bottom - top), cv2.INTER_NEAREST)
                mask = np.zeros((height, width), dtype=np.uint8)
                mask[top: bottom, left: right] = 1
                rows, cols, _ = canvas.shape
                rotation_matrix = cv2.getRotationMatrix2D((center_x, center_y), yaw * 180 / np.pi, 1)
                rotated_canvas = cv2.warpAffine(canvas, rotation_matrix, (cols, rows))
                mask = cv2.warpAffine(mask, rotation_matrix, (cols, rows))[..., np.newaxis]
                bev_canvas[:] = (bev_canvas * (1 - mask) + rotated_canvas * mask).astype(np.uint8)
        elif category_name == 'stopline':
            polyline_line_color = (128, 0, 128)  # purple
            if self.enable_visibility:
                draw_polyline_with_visibility(bev_canvas, polyline_pts_draw,
                                              polyline_line_color, visibility,
                                              isClosed=False, thickness=16)
            else:
                polyline_pts_draw = np.expand_dims(np.array(polyline_pts_draw), axis=0).astype(np.int32)
                cv2.polylines(bev_canvas, polyline_pts_draw, isClosed=False, color=polyline_line_color,
                              thickness=16)
        elif category_name == 'crosswalk':
            polyline_line_color = (0, 128, 128)  # teal
            if self.enable_visibility:
                pts_01 = interpolate_pts(np.stack([polyline_pts_draw[0], polyline_pts_draw[1]]), len(visibility))
                pts_23 = interpolate_pts(np.stack([polyline_pts_draw[2], polyline_pts_draw[3]]), len(visibility))
                polyline_pts_draw = np.concatenate([pts_01, pts_23], axis=0)
                polyline_pts_draw = polyline_pts_draw.astype(np.int32)
                visibility = np.concatenate([visibility, visibility[::-1]], axis=0)
                draw_polyline_with_visibility(bev_canvas, polyline_pts_draw,
                                              polyline_line_color, visibility,
                                              isClosed=True, thickness=6)
            else:
                polyline_pts_draw = np.expand_dims(np.array(polyline_pts_draw), axis=0).astype(np.int32)
                cv2.polylines(bev_canvas, polyline_pts_draw, isClosed=True, color=polyline_line_color,
                              thickness=6)
        elif category_name == 'diversion':
            polyline_line_color = (255, 127, 80)  # Coral
            if self.enable_visibility:
                draw_polyline_with_visibility(bev_canvas, polyline_pts_draw,
                                              polyline_line_color, visibility,
                                              isClosed=True, thickness=6)
            else:
                polyline_pts_draw = np.expand_dims(np.array(polyline_pts_draw), axis=0).astype(np.int32)
                cv2.polylines(bev_canvas, polyline_pts_draw, isClosed=True, color=polyline_line_color,
                              thickness=6)
        elif category_name == 'speedbump':
            polyline_line_color = (255, 165, 0)  # orange
            if self.enable_visibility:
                draw_polyline_with_visibility(bev_canvas, polyline_pts_draw,
                                              polyline_line_color, visibility,
                                              isClosed=False, thickness=6)
            else:
                polyline_pts_draw = np.expand_dims(np.array(polyline_pts_draw), axis=0).astype(np.int32)
                cv2.polylines(bev_canvas, polyline_pts_draw, isClosed=False, color=polyline_line_color,
                              thickness=6)
        elif category_name == 'slot':
            polyline_line_color = (0, 255, 255)  # cyan
            polyline_pts_draw = [polyline_pts_draw[i] for i in [0, 3, 2, 1]]
            if 'visibility' in polyline_obj:
                visibility = polyline_obj['visibility']
                polyline_obj['visibility'] = [visibility[i] for i in [0, 3, 2, 1]]
            if 'slot_yaw' in polyline_obj:
                yaw = polyline_obj['slot_yaw']
                rect = cv2.minAreaRect(np.array(polyline_pts_draw))
                center_x, center_y = rect[0]
                start_x, start_y = int(center_x), int(center_y)
                end_x, end_y = int(center_x - 20 * np.sin(yaw)), int(center_y - 20 * np.cos(yaw))
                cv2.arrowedLine(bev_canvas, (start_x, start_y), (end_x, end_y), (255, 0, 255), 5, cv2.LINE_AA, 0, 0.8)
            if 'slot_rod' in polyline_obj and polyline_obj['slot_rod'] == 1:
                slot_rod_pt = np.array(polyline_obj['slot_rod_pt'])
                slot_rod_pt[::2] = (self.front - slot_rod_pt[::2]) / self.bev_h_resolution * bev_ratio
                slot_rod_pt[1::2] = (self.left - slot_rod_pt[1::2]) / self.bev_w_resolution * bev_ratio
                slot_rod_pt = slot_rod_pt.astype(np.int32)
                cv2.line(bev_canvas, (slot_rod_pt[1], slot_rod_pt[0]), (slot_rod_pt[3], slot_rod_pt[2]), (128, 128, 0),
                         3)
            if 'slot_lock' in polyline_obj and polyline_obj['slot_lock'] == 1:
                slot_lock_pt = np.array(polyline_obj['slot_lock_pt'])
                slot_lock_pt[0] = (self.front - slot_lock_pt[0]) / self.bev_h_resolution * bev_ratio
                slot_lock_pt[1] = (self.left - slot_lock_pt[1]) / self.bev_w_resolution * bev_ratio
                slot_lock_pt = slot_lock_pt.astype(np.int32)
                cv2.circle(bev_canvas, (slot_lock_pt[1], slot_lock_pt[0]), radius=8, color=(255, 255, 0), thickness=-1)
            if self.enable_visibility:
                draw_polyline_with_visibility(bev_canvas, polyline_pts_draw,
                                              polyline_line_color, visibility,
                                              isClosed=False, thickness=6)
            else:
                polyline_pts_draw = np.expand_dims(np.array(polyline_pts_draw), axis=0).astype(np.int32)
                # draw polyline for psd
                cv2.polylines(bev_canvas, polyline_pts_draw, isClosed=True, color=polyline_line_color,
                              thickness=6)
        elif category_name == 'rod':
            polyline_line_color = (255, 192, 203)  # pink
            if self.enable_visibility:
                draw_polyline_with_visibility(bev_canvas, polyline_pts_draw,
                                              polyline_line_color, visibility,
                                              isClosed=False, thickness=6)
            else:
                polyline_pts_draw = np.expand_dims(np.array(polyline_pts_draw), axis=0).astype(np.int32)
                # draw polyline for rod
                cv2.polylines(bev_canvas, polyline_pts_draw, isClosed=False, color=polyline_line_color,
                              thickness=6)
        elif category_name == 'noparking':
            polyline_line_color = (0, 0, 255)  # blue
            if self.enable_visibility:
                draw_polyline_with_visibility(bev_canvas, polyline_pts_draw,
                                              polyline_line_color, visibility,
                                              isClosed=True, thickness=6)
            else:
                polyline_pts_draw = np.expand_dims(np.array(polyline_pts_draw), axis=0).astype(np.int32)
                # draw polyline for noparking
                cv2.polylines(bev_canvas, polyline_pts_draw, isClosed=True, color=polyline_line_color,
                              thickness=6)
        elif category_name == 'lock':
            polyline_line_color = (127, 255, 0)  # Chartreuse
            if self.enable_visibility:
                draw_polyline_with_visibility(bev_canvas, polyline_pts_draw,
                                              polyline_line_color, visibility,
                                              isClosed=True, thickness=3)
            else:
                polyline_pts_draw = np.expand_dims(np.array(polyline_pts_draw), axis=0).astype(np.int32)
                cv2.polylines(bev_canvas, polyline_pts_draw, isClosed=True, color=polyline_line_color,
                              thickness=3)
        elif category_name == 'centerline':
            for i in range(len(polyline_pts_draw)):
                polyline_color = (255, 0, 255)  # silvery gray
                next_i = min(len(polyline_pts_draw) - 1, i + 1)
                cv2.line(bev_canvas, polyline_pts_draw[i], polyline_pts_draw[next_i],
                         polyline_color, 2)
                cv2.circle(bev_canvas, polyline_pts_draw[i], radius=4,
                           color=conf_color, thickness=2)
        elif category_name == 'section':
            if polyline_obj['section_type'][0] in [0]:
                polyline_color = (0, 0, 255)  # white
            else:
                polyline_color = (255, 255, 255)  # white
            polyline_pts_draw = np.expand_dims(np.array(polyline_pts_draw), axis=0).astype(np.int32)
            cv2.polylines(bev_canvas, polyline_pts_draw, isClosed=True, color=polyline_color,
                          thickness=6)
        elif category_name == 'reference':
            for i in range(len(polyline_pts_draw)):
                polyline_color = (255, 0, 255)  # blue
                next_i = min(len(polyline_pts_draw) - 1, i + 1)
                cv2.line(bev_canvas, polyline_pts_draw[i], polyline_pts_draw[next_i],
                         polyline_color, 4)
                cv2.circle(bev_canvas, polyline_pts_draw[i], radius=6,
                           color=polyline_color, thickness=1)
        elif category_name == 'split_merge_point':
            polyline_color = (0, 255, 0)  # blue
            cv2.circle(bev_canvas, polyline_pts_draw[0], radius=8,
                       color=polyline_color, thickness=-1)

        if debug_infer and polyline_obj['conf'] < 0.3 and category_name != 'arrow':
            conf = round(polyline_obj['conf'], 2)
            index = len(polyline_pts_draw) // 2
            x_start = polyline_pts_draw[index][0] - 50
            y_start = polyline_pts_draw[index][1]
            thickness = 3
            font_scale = 3
            conf = 'conf: ' + str(conf)
            cv2.putText(bev_canvas, conf, (x_start, y_start), cv2.FONT_HERSHEY_PLAIN, font_scale,
                        color=conf_color, thickness=thickness)

    def draw_velocity(self, obj, bev_canvas, bev_ratio):
        vx, vy = obj.get('vx'), obj.get('vy')
        if vx is not None and vy is not None:
            v = (vx ** 2 + vy ** 2) ** 0.5
            X, Y = obj['X'], obj['Y']
            ct_y = int(self.front / self.bev_h_resolution) - X / self.bev_h_resolution
            ct_x = int(self.left / self.bev_w_resolution) - Y / self.bev_w_resolution
            ct_y = int(ct_y * bev_ratio)
            ct_x = int(ct_x * bev_ratio)
            end_y = ct_y - int(vx * bev_ratio * 4.0)
            end_x = ct_x - int(vy * bev_ratio * 4.0)
            cv2.arrowedLine(bev_canvas, (ct_x, ct_y), (end_x, end_y), (255, 0, 255), 3, 5, 0, 0.05)

    def draw_each_bbox(self, bbox_obj, bev_canvas, bev_ratio, category_id_to_name, is_gt, debug_infer=None):
        category = bbox_obj['category']
        X, Y = bbox_obj['X'], bbox_obj['Y']
        L, W, H = bbox_obj['L'], bbox_obj['W'], bbox_obj['H']
        yaw = bbox_obj['yaw']

        box = Box3d(X, Y, H / 2, L, W, H, yaw)
        pts = box.bottom_corners()[:2].T
        pts[:, 0] = int(self.front / self.bev_h_resolution) - pts[:, 0] / self.bev_h_resolution
        pts[:, 1] = int(self.left / self.bev_w_resolution) - pts[:, 1] / self.bev_w_resolution
        pts[:, [1, 0]] = pts[:, [0, 1]]
        pts = (pts * bev_ratio).astype(int)

        linewidth = 10
        color = COLOR_MAP[category]
        # draw the front side with a different color
        cv2.line(bev_canvas, tuple(pts[0][:2]), tuple(pts[1][:2]), (255, 0, 0), linewidth)
        cv2.line(bev_canvas, tuple(pts[1][:2]), tuple(pts[2][:2]), color, linewidth)
        cv2.line(bev_canvas, tuple(pts[2][:2]), tuple(pts[3][:2]), color, linewidth)
        cv2.line(bev_canvas, tuple(pts[3][:2]), tuple(pts[0][:2]), color, linewidth)

        if "occlusion" in bbox_obj:
            occlusion = bbox_obj["occlusion"][0]
            if occlusion != -999:
                occl_color = COLOR_MAP_OCCL[occlusion]
                linewidth_occl = 5
                self.draw_box(bev_canvas, pts, occl_color, linewidth_occl)

        if "static" in bbox_obj:
            static = bbox_obj["static"][0]
            if static not in [0, 1]:
                static = -1
            static_color = COLOR_MAP_STATIC[static]
            linewidth_static = 5
            self.draw_box(bev_canvas, pts, static_color, linewidth_static)

        if debug_infer and bbox_obj['conf'] < 0.4:
            conf = round(bbox_obj['conf'], 2)
            x_start = int(np.mean(pts[:, 0]))
            y_start = int(np.mean(pts[:, 1]))
            thickness = 3
            font_scale = 3
            conf = 'conf: ' + str(conf)
            cv2.putText(bev_canvas, conf, (x_start, y_start), cv2.FONT_HERSHEY_PLAIN, font_scale,
                        color=color, thickness=thickness)
        # draw velocity
        self.draw_velocity(bbox_obj, bev_canvas, bev_ratio)

    def draw_each_trajectory(self, trajectory_obj, bev_canvas, bev_ratio, is_gt, show_topk=1):
        if is_gt:
            has_key = 'trajectory_X' in trajectory_obj and 'trajectory_Y' in trajectory_obj
        else:
            has_key = 'trajectory_X_0' in trajectory_obj and 'trajectory_Y_0' in trajectory_obj
        if not has_key:
            return

        if not is_gt:
            trajectory_conf = trajectory_obj['trajectory_conf']
            num_trajectories  = len(trajectory_conf)
            idx_conf_list = [(traj_idx, trajectory_conf[traj_idx]) for traj_idx in range(num_trajectories)]
            sorted_trajectory_conf = sorted(idx_conf_list, key=lambda x: x[1])
            show_topk = min(show_topk, num_trajectories)
            show_topk = max(show_topk, 1)
            sorted_trajectory_conf = sorted_trajectory_conf[num_trajectories - show_topk:]
            num_future_frames = len(trajectory_obj['trajectory_X_0'])
            for traj_idx, cur_trajectory_conf in sorted_trajectory_conf:
                trajectory_X = trajectory_obj['trajectory_X_%d' % traj_idx]
                trajectory_Y = trajectory_obj['trajectory_Y_%d' % traj_idx]
                normed_prob = cur_trajectory_conf ** .5
                color_value = int(255 * (1 - normed_prob))
                color_value = min(color_value, 255)
                color_value = max(color_value, 0)
                color = (color_value, color_value, 255)
                pts = []
                for pred_idx in range(num_future_frames):
                    # add center
                    X, Y = trajectory_obj['X'], trajectory_obj['Y']
                    traj_X = trajectory_X[pred_idx] + X
                    traj_Y = trajectory_Y[pred_idx] + Y

                    poly_y = int(self.front / self.bev_h_resolution) - traj_X / self.bev_h_resolution
                    poly_x = int(self.left / self.bev_w_resolution) - traj_Y / self.bev_w_resolution
                    poly_y = int(poly_y * bev_ratio)
                    poly_x = int(poly_x * bev_ratio)
                    pts.append((poly_x, poly_y))
                pts = np.expand_dims(np.array(pts), axis=0).astype(np.int32)
                cv2.polylines(bev_canvas, pts, isClosed=False, color=color, thickness=2)
        else:
            trajectory_X = trajectory_obj['trajectory_X']
            trajectory_Y = trajectory_obj['trajectory_Y']
            num_future_frames = len(trajectory_X)
            pts = []
            for pred_idx in range(num_future_frames):
                if trajectory_X[pred_idx] == -999 and trajectory_Y[pred_idx] == -999:
                    continue
                # add center
                X, Y = trajectory_obj['X'], trajectory_obj['Y']
                traj_X = trajectory_X[pred_idx] + X
                traj_Y = trajectory_Y[pred_idx] + Y

                poly_y = int(self.front / self.bev_h_resolution) - traj_X / self.bev_h_resolution
                poly_x = int(self.left / self.bev_w_resolution) - traj_Y / self.bev_w_resolution
                poly_y = int(poly_y * bev_ratio)
                poly_x = int(poly_x * bev_ratio)
                pts.append((poly_x, poly_y))
            pts = np.expand_dims(np.array(pts), axis=0).astype(np.int32)
            cv2.polylines(bev_canvas, pts, isClosed=False, color=(0, 0, 255), thickness=2)

    def draw_ego_planning(self, trajectory_obj, bev_canvas, bev_ratio, is_gt, show_topk=1):
        if is_gt:
            has_key = 'trajectory_X' in trajectory_obj and 'trajectory_Y' in trajectory_obj
        else:
            has_key = 'trajectory_X_0' in trajectory_obj and 'trajectory_Y_0' in trajectory_obj
        if not has_key:
            return

        if not is_gt:
            trajectory_conf = trajectory_obj['trajectory_conf']
            num_trajectories  = len(trajectory_conf)
            idx_conf_list = [(traj_idx, trajectory_conf[traj_idx]) for traj_idx in range(num_trajectories)]
            sorted_trajectory_conf = sorted(idx_conf_list, key=lambda x: x[1])
            show_topk = min(show_topk, num_trajectories)
            show_topk = max(show_topk, 1)
            sorted_trajectory_conf = sorted_trajectory_conf[num_trajectories - show_topk:]
            num_future_frames = len(trajectory_obj['trajectory_X_0'])
            for traj_idx, cur_trajectory_conf in sorted_trajectory_conf:
                trajectory_X = trajectory_obj['trajectory_X_%d' % traj_idx]
                trajectory_Y = trajectory_obj['trajectory_Y_%d' % traj_idx]
                for pred_idx in range(num_future_frames):
                    poly_y = int(self.front / self.bev_h_resolution) - trajectory_X[pred_idx] / self.bev_h_resolution
                    poly_x = int(self.left / self.bev_w_resolution) - trajectory_Y[pred_idx] / self.bev_w_resolution
                    poly_y = int(poly_y * bev_ratio)
                    poly_x = int(poly_x * bev_ratio)
                    point = np.array([poly_x, poly_y])
                    t = pred_idx / (num_future_frames - 1)
                    # interpolate trajectory
                    start_color = (255, 0, 0) # red
                    end_color = (255, 255, 0) # yellow
                    color = tuple(int(start_color[i] + (end_color[i] - start_color[i]) * t) for i in range(3))
                    cv2.circle(bev_canvas, point, radius=6, color=color, thickness=-1)
        else:
            trajectory_X = trajectory_obj['trajectory_X']
            trajectory_Y = trajectory_obj['trajectory_Y']
            num_future_frames = len(trajectory_X)
            for pred_idx in range(num_future_frames):
                if trajectory_X[pred_idx] == -999 and trajectory_Y[pred_idx] == -999:
                    continue
                poly_y = int(self.front / self.bev_h_resolution) - trajectory_X[pred_idx] / self.bev_h_resolution
                poly_x = int(self.left / self.bev_w_resolution) - trajectory_Y[pred_idx] / self.bev_w_resolution
                poly_y = int(poly_y * bev_ratio)
                poly_x = int(poly_x * bev_ratio)
                point = np.array([poly_x, poly_y])

                t = pred_idx / (num_future_frames - 1)
                start_color = (255, 165, 0) # orange
                end_color = (255, 105, 180) # pink
                color = tuple(int(start_color[i] + (end_color[i] - start_color[i]) * t) for i in range(3))
                cv2.circle(bev_canvas, point, radius=6, color=color, thickness=-1)

    def draw_navi(self, bev_canvas, bev_ratio, navi_info):
        navi_line  = navi_info
        pts = []
        for i in range(len(navi_line)):
            vector = navi_line[i]
            start_x, start_y, valid = vector
            if valid == 0: # invalid
                continue
            # add center
            X, Y = start_x * 1 / self.navi_scale_ratio, start_y * 1 / self.navi_scale_ratio
            poly_y = int(self.front / self.bev_h_resolution) - X / self.bev_h_resolution
            poly_x = int(self.left / self.bev_w_resolution) - Y / self.bev_w_resolution
            poly_y = int(poly_y * bev_ratio)
            poly_x = int(poly_x * bev_ratio)
            pts.append((poly_x, poly_y))
        pts = np.expand_dims(np.array(pts), axis=0).astype(np.int32)
        Cyan = (0, 255, 255)
        Neon_Green = (0, 255, 0)
        cv2.polylines(bev_canvas, pts, isClosed=False, color=Neon_Green, thickness=2)

    def draw_frontview_planning(self, trajectory_obj, camera_front, calib, is_gt, traj_width=2.):
        if is_gt:
            has_key = 'trajectory_X' in trajectory_obj and 'trajectory_Y' in trajectory_obj
        else:
            has_key = 'trajectory_X_0' in trajectory_obj and 'trajectory_Y_0' in trajectory_obj
        if not has_key:
            return

        if not is_gt:
            color = (255, 0, 0) # red
            trajectory_conf = trajectory_obj['trajectory_conf']
            num_trajectories  = len(trajectory_conf)
            idx_conf_list = [(traj_idx, trajectory_conf[traj_idx]) for traj_idx in range(num_trajectories)]
            sorted_trajectory_conf = sorted(idx_conf_list, key=lambda x: x[1])
            top1_traj_idx, top1_trajectory_conf = sorted_trajectory_conf[-1]
            trajectory_X = trajectory_obj['trajectory_X_%d' % top1_traj_idx]
            trajectory_Y = trajectory_obj['trajectory_Y_%d' % top1_traj_idx]
        else:
            color = (0, 0, 255) # blue
            trajectory_X = trajectory_obj['trajectory_X']
            trajectory_Y = trajectory_obj['trajectory_Y']

        plan_traj_vcs = np.stack([trajectory_X, trajectory_Y], axis=-1)
        img_h, img_w, c = camera_front.shape
        ori_img_h, ori_img_w = self.camera_front_size
        cam_pts_3d = proj_traj_to_pv_wide_path(plan_traj_vcs, calib, ori_img_h, ori_img_w, traj_width=2.)
        if len(cam_pts_3d) != 0:
            # # recale
            cam_pts_3d[..., 0] = cam_pts_3d[..., 0] / ori_img_w * img_w
            cam_pts_3d[..., 1] = cam_pts_3d[..., 1] / ori_img_h * img_h
            cam_pts_2d= cam_pts_3d[..., :2].astype(np.int32)

            # draw trajectory in faded away
            draw_faded_path(cam_pts_2d, camera_front, color, min_alpha=0.)

    def draw_freespace_task(self, total_img_h, pred_or_gt_result, category_id_to_name_all_tasks,
                            is_gt=True, freespace_task='freespace'):
        if freespace_task == 'freespace' and is_gt:
            gt = {self.freespace_name: pred_or_gt_result[self.freespace_name]['label']}
            freespace_gt = self.draw_freespace(total_img_h, gt,
                                               category_id_to_name_all_tasks[self.freespace_name], is_gt=is_gt)
            return freespace_gt
        elif freespace_task == 'freespace' and not is_gt:
            if 'freespace' in pred_or_gt_result[self.freespace_name]:
                pred = {self.freespace_name: pred_or_gt_result[self.freespace_name]['freespace']}
                freespace_pred = self.draw_freespace(total_img_h,
                                                     pred, category_id_to_name_all_tasks[self.freespace_name],
                                                     is_gt=is_gt)
            else:
                raise ValueError(
                    f"Invalid freespace pred not with freespace!: {pred_or_gt_result[self.freespace_name]}")
            return freespace_pred
        elif freespace_task == 'gt_bev_vismask' and is_gt:
            gt = {self.freespace_name: pred_or_gt_result[self.freespace_name]['gt_bev_vismask']}
            freespace_gt = self.draw_freespace(total_img_h, gt,
                                               category_id_to_name_all_tasks[self.freespace_name],
                                               is_gt=True, is_vismask=True)
            return freespace_gt
        elif freespace_task == 'gt_bev_vismask' and not is_gt:
            if 'freespace_vismask' in pred_or_gt_result[self.freespace_name]:
                pred = {self.freespace_name: pred_or_gt_result[self.freespace_name]['freespace_vismask']}
                freespace_pred = self.draw_freespace(total_img_h,
                                                     pred, category_id_to_name_all_tasks[self.freespace_name],
                                                     is_gt=False, is_vismask=True)
            else:
                raise ValueError(
                    f"Invalid freespace pred not with vismask!: {pred_or_gt_result[self.freespace_name]}")
            return freespace_pred
        elif freespace_task == 'gt_bev_freespace_multitype' and is_gt:
            gt = {self.freespace_name: pred_or_gt_result[self.freespace_name]['gt_bev_freespace_multitype']}
            freespace_gt = self.draw_freespace(total_img_h, gt,
                                               category_id_to_name_all_tasks[self.freespace_name],
                                               is_gt=True, is_multitype=True)
            return freespace_gt
        elif freespace_task == 'gt_bev_freespace_multitype' and not is_gt:
            if 'freespace_multitype' in pred_or_gt_result[self.freespace_name]:
                if pred_or_gt_result[self.freespace_name]['freespace_multitype'].ndim == 3:
                    pred = {self.freespace_name: pred_or_gt_result[self.freespace_name]['freespace_multitype'][0]}
                else:
                    pred = {self.freespace_name: pred_or_gt_result[self.freespace_name]['freespace_multitype']}
                freespace_pred = self.draw_freespace(total_img_h,
                                                     pred, category_id_to_name_all_tasks[self.freespace_name],
                                                     is_gt=False, is_multitype=True)
            else:
                raise ValueError(
                    f"Invalid freespace pred not with multitype!: {pred_or_gt_result[self.freespace_name]}")
            return freespace_pred
        elif freespace_task == 'gt_bev_height' and is_gt:
            gt = {self.freespace_name: pred_or_gt_result[self.freespace_name]['gt_bev_height']}
            freespace_gt = self.draw_freespace(total_img_h, gt,
                                               category_id_to_name_all_tasks[self.freespace_name],
                                               is_gt=True, is_height=True)
            return freespace_gt
        elif freespace_task == 'gt_bev_height' and not is_gt:
            if 'freespace_height_cls' in pred_or_gt_result[self.freespace_name]:
                pred = {self.freespace_name: pred_or_gt_result[self.freespace_name]['freespace_height_cls']}
                freespace_pred = self.draw_freespace(total_img_h,
                                                     pred, category_id_to_name_all_tasks[self.freespace_name],
                                                     is_gt=False, is_height=True)
            else:
                raise ValueError(
                    f"Invalid freespace pred not with height!: {pred_or_gt_result[self.freespace_name]}")
            return freespace_pred

    def draw_freespace(self, total_img_h, fs_result, category_id_to_name, is_gt, is_vismask=False,
                       is_multitype=False, is_height=False):
        if self.freespace_roi is not None:
            bev_h = int((self.freespace_roi[1] - self.freespace_roi[3]) / self.bev_h_resolution)
            bev_w = int((self.freespace_roi[0] - self.freespace_roi[2]) / self.bev_w_resolution)
        else:
            bev_h = int((self.front - self.back) / self.bev_h_resolution)
            bev_w = int((self.left - self.right) / self.bev_w_resolution)
        bev_resize_h = total_img_h
        bev_resize_w = int(bev_resize_h / bev_h * bev_w)
        bev_ratio = bev_resize_w / bev_w

        # draw freespace pred
        if is_vismask:
            color_map = get_colormap_for_vismask()
        elif is_height:
            color_map = get_colormap_for_height()
        elif is_multitype:
            color_map = get_colormap_for_fs_multitype()
        else:
            color_map = get_colormap_for_freespace()
        if is_gt and is_height:
            bev_fs = convert_height_to_category(fs_result[self.freespace_name])
        elif is_gt and is_multitype and fs_result[self.freespace_name].ndim == 3:
            bev_fs = convert_multitype_to_category(fs_result[self.freespace_name])
        else:
            bev_fs = fs_result[self.freespace_name].astype("uint8")
        if is_gt:
            fs_result_img = np.zeros((bev_fs.shape[0], bev_fs.shape[1], 3)).astype(np.uint8)
            if is_height:
                fs_result_img[bev_fs == 0] = color_map[0]
                fs_result_img[bev_fs == 1] = color_map[1]
                fs_result_img[bev_fs == 2] = color_map[2]
                fs_result_img[bev_fs == 3] = color_map[3]
                fs_result_img[bev_fs == 255] = color_map[4]
            elif is_multitype:
                fs_result_img[bev_fs == 0] = color_map[0]
                # fs_result_img[bev_fs == 1] = color_map[1]
                fs_result_img[bev_fs == 1] = color_map[1]
                fs_result_img[bev_fs == 2] = color_map[2]
                fs_result_img[bev_fs == 3] = color_map[3]
                fs_result_img[bev_fs == 4] = color_map[4]
                fs_result_img[bev_fs == 255] = color_map[5]
            else:
                fs_result_img[bev_fs == 0] = color_map[0]
                fs_result_img[bev_fs == 1] = color_map[1]
                fs_result_img[bev_fs == 255] = color_map[2]
        else:
            fs_result_img = color_map[bev_fs]
        fs_result_img = cv2.resize(fs_result_img, (bev_resize_w, bev_resize_h))
        # draw ego car
        self.draw_ego_car(fs_result_img, bev_ratio, freespace_roi=self.freespace_roi)

        text = 'vismask_' if is_vismask else 'height_' if is_height else 'multitype_' if is_multitype else 'fs_'
        text += 'gt' if is_gt else 'pred'
        text_color = (255, 0, 0) if is_gt else (0, 255, 0)
        cv2.putText(fs_result_img, text, org=(20, 40),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=2, color=text_color, thickness=3)
        return fs_result_img

    def draw_box(self, bev_canvas, pts, color, linewidth):
        cv2.line(bev_canvas, tuple(pts[0][:2]), tuple(pts[1][:2]), color, linewidth)
        cv2.line(bev_canvas, tuple(pts[1][:2]), tuple(pts[2][:2]), color, linewidth)
        cv2.line(bev_canvas, tuple(pts[2][:2]), tuple(pts[3][:2]), color, linewidth)
        cv2.line(bev_canvas, tuple(pts[3][:2]), tuple(pts[0][:2]), color, linewidth)


def get_visibility_color(visibility, color):
    if visibility >= 0.5:
        return color
    elif visibility >= -0.5:
        return tuple([c // 2 for c in color])
    else:
        return tuple([c // 4 for c in color])


def interpolate_pts(pts, num_sample):
    pts = LineString(pts)
    distances = np.linspace(0, pts.length, num_sample)
    pts = np.array([list(pts.interpolate(distance).coords) for distance in distances])
    pts = pts.reshape(-1, 2)
    return pts


def draw_polyline_with_visibility(bev_canvas, polyline_pts_draw, polyline_line_color,
                                  visibility, isClosed, thickness):
    for i in range(len(polyline_pts_draw)):
        next_i = min(len(polyline_pts_draw) - 1, i + 1)
        cur_visibility_color = get_visibility_color(visibility[i], polyline_line_color)
        cv2.line(bev_canvas, polyline_pts_draw[i], polyline_pts_draw[next_i], cur_visibility_color, thickness=thickness)
    if isClosed:
        cur_visibility_color = get_visibility_color(visibility[-1], polyline_line_color)
        cv2.line(bev_canvas, polyline_pts_draw[0], polyline_pts_draw[-1], cur_visibility_color, thickness=thickness)


def get_colormap_for_freespace():
    """Colormap for 2 class bev freespace.
    Returns:
        ndarray: bgr color array, shape is Nx3.
    """
    colors = np.zeros((3, 3), dtype="uint8")
    colors[0, :] = [255, 255, 255]  # freespace_yes
    colors[1, :] = [0, 0, 0]  # freespace_no
    colors[2, :] = [128, 128, 128]  # ignore
    return colors


def proj_traj_to_pv_wide_path(pt_2d, calib, img_h=768, img_w=1920, traj_width=1., camera_name='camera_front', num_pts=100):
    """
        pt_2d: array(N, 2), vcs trajectory
    """
    # smoothing trajectory path by interpolation
    pts = LineString(pt_2d)
    distances = np.linspace(0, pts.length, num_pts)
    sampled_pts = np.array([list(pts.interpolate(distance).coords) for distance in distances])
    sampled_pts = sampled_pts.reshape(-1, 2)

    expand_points = []
    for i in range(len(sampled_pts) - 1):
        point = sampled_pts[i]
        next_point= sampled_pts[i + 1]

        # vertical direction
        direction = next_point - point
        normal_vector = np.array([-direction[1], direction[0]])
        normal = normal_vector / (np.linalg.norm(normal_vector) + 1e-9)

        # lateral expanded points
        offset = normal * traj_width / 2.
        expand_points.append([point - offset, point + offset])

    # end point
    expand_points.append([next_point - offset, next_point + offset])
    expand_points = np.concatenate(expand_points, axis=0)  # (N*2, 2)

    pt_zeros = np.zeros((expand_points.shape[0], 1), dtype=pt_2d.dtype)
    pt_ones = np.ones((expand_points.shape[0], 1), dtype=pt_2d.dtype)
    pt_3d = np.concatenate([expand_points, pt_zeros, pt_ones], axis=-1).T
    intrinsic = calib[camera_name]['intrinsic']
    extrinsic = calib[camera_name]['extrinsic']
    dist_coeffs = calib[camera_name]['distCoeffs']
    dist_cam_pts, valid = project_bev_to_image(pt_3d, intrinsic, extrinsic,
                                            dist_coeffs, img_h, img_w,
                                            is_fisheye=False,
                                            is_grid=False)
    cam_pts_3d = dist_cam_pts[valid]
    return cam_pts_3d


def draw_faded_path(pt_2d, canvas, color=(0, 0, 255), min_alpha=0.):
    """
        pt_2d: array([T*2, 2]), lateral expanded path
    """
    H, W, C = canvas.shape
    boundry_line = H - 0
    T = len(pt_2d) // 2

    # set boundry point as the first point for better visualization
    first_point = pt_2d[:2]
    if max(first_point[:, 1]) < boundry_line:
        first_point[:, 1] = boundry_line
        pt_2d = np.concatenate([first_point, pt_2d], axis=0)

    for i in range(T):
        alpha = max(1. - (i / (T - 1 + 1e-9)), min_alpha)
        alpha_255 = int(255 * alpha)
        color_with_alpha = (*color, alpha_255)
        overlay = canvas.copy()

        point = pt_2d[i*2:(i+1)*2]
        next_i = min(T-1, i+1)
        next_point= pt_2d[next_i*2:(next_i+1)*2]

        # clip near-boundry points
        if min(point[:, 1]) > boundry_line and max(next_point[:, 1]) < boundry_line:
            point[:, 1] = boundry_line

        # start drawing from boundry
        if min(point[:, 1]) > boundry_line:
            continue
        pts = np.array([point[0], point[1], next_point[1], next_point[0]], dtype=np.int32).reshape(-1, 2) # counter-clockwise
        cv2.fillPoly(overlay, [pts], color=color_with_alpha)
        cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)


def get_colormap_for_fs_multitype():
    """Colormap for 2 class bev freespace.
    Returns:
        ndarray: bgr color array, shape is Nx3.
    """
    colors = np.zeros((6, 3), dtype="uint8")
    colors[0, :] = [255, 255, 255]  # write    freespace_yes
    colors[1, :] = [255, 0, 0]  # red      building
    colors[2, :] = [0, 255, 255]  # cyan      static_obstacle
    colors[3, :] = [0, 0, 255]  # blue     dynamic_obstacle
    colors[4, :] = [255, 255, 0]  # yellow   road_boundary
    colors[5, :] = [128, 128, 128]  # ignore
    return colors


def get_colormap_for_height():
    """Colormap for 2 class bev freespace.
    Returns:
        ndarray: bgr color array, shape is Nx3.
    """
    colors = np.zeros((5, 3), dtype="uint8")
    colors[0, :] = [255, 255, 255]  # write    <= 10cm
    colors[1, :] = [255, 0, 0]  # red     10cm < height <= 60cm
    colors[2, :] = [0, 255, 255]  # cyan     60cm < height <= 180cm
    colors[3, :] = [0, 0, 255]  # blue     180cm < height
    colors[4, :] = [128, 128, 128]  # ignore
    return colors


def get_colormap_for_vismask():
    """Colormap for 2 class bev freespace.
    Returns:
        ndarray: bgr color array, shape is Nx3.
    """
    colors = np.zeros((3, 3), dtype="uint8")
    colors[0, :] = [0, 0, 0]  # vismask_no
    colors[1, :] = [255, 255, 255]  # vismask_yes
    colors[2, :] = [128, 128, 128]  # ignore
    return colors


def custom_concat(all_canvas, fs_canvas, fs_vismask_canvas, fs_multitype_canvas, fs_height_canvas,
                  is_pack_infer=False, map_seg_canvas=[]):
    if len(map_seg_canvas) == 0:
        obstacle_map_canvas = cv2.hconcat(all_canvas)
    else:
        if is_pack_infer:
            all_canvas.append(map_seg_canvas[0])
        else:
            all_canvas.insert(0, map_seg_canvas[0])
            all_canvas.append(map_seg_canvas[1])
        obstacle_map_canvas = cv2.hconcat(all_canvas)

    if not any([fs_canvas, fs_vismask_canvas, fs_multitype_canvas, fs_height_canvas]):
        all_canvas = obstacle_map_canvas
    else:
        row1_canvas = obstacle_map_canvas
        if is_pack_infer:
            freespace_canvases = []
            for canvas in [fs_canvas, fs_vismask_canvas, fs_multitype_canvas, fs_height_canvas]:
                if isinstance(canvas, list) and len(canvas) > 0 and all(
                        isinstance(item, np.ndarray) for item in canvas):
                    freespace_canvases.append(canvas[0])
            if freespace_canvases:
                row2_canvas = cv2.hconcat(freespace_canvases)
            else:
                row2_canvas = None
        else:
            freespace_canvases = []
            for canvas in [fs_canvas, fs_vismask_canvas, fs_multitype_canvas, fs_height_canvas]:
                if isinstance(canvas, list) and len(canvas) > 0 and all(
                        isinstance(item, np.ndarray) for item in canvas):
                    for i in range(len(canvas)):
                        freespace_canvases.append(canvas[i])
            if freespace_canvases:
                row2_canvas = cv2.hconcat(freespace_canvases)
            else:
                row2_canvas = None

        if row1_canvas.shape[1] <= row2_canvas.shape[1]:
            if row1_canvas.shape[1] < row2_canvas.shape[1] * 2 // 3:
                row1_canvas = pad_to_width(row1_canvas, row2_canvas.shape[1] * 2 // 3, left=True, right=True)
                row2_canvas = cv2.resize(row2_canvas, (row1_canvas.shape[1], row1_canvas.shape[0]),
                                         interpolation=cv2.INTER_AREA)
            else:
                row1_canvas = pad_to_width(row1_canvas, row2_canvas.shape[1], left=True, right=True)
        else:
            row2_canvas = pad_to_width(row2_canvas, row1_canvas.shape[1], left=False, right=True)

        all_canvas = cv2.vconcat([row1_canvas, row2_canvas])
    return all_canvas


def pad_to_width(canvas, target_width, left=False, right=False):
    height, width, _ = canvas.shape
    if width < target_width:
        total_padding = target_width - width
        if left and right:
            left_padding = total_padding // 2
            right_padding = total_padding - left_padding
        elif not left and right:
            left_padding = 0
            right_padding = total_padding - left_padding
        else:
            left_padding = total_padding
            right_padding = 0
        canvas = cv2.copyMakeBorder(canvas, 0, 0, left_padding, right_padding,
                                    cv2.BORDER_CONSTANT, value=[0, 0, 0])
    return canvas


def convert_height_to_category(height_gt):
    categories = np.zeros_like(height_gt, dtype=np.uint8)
    categories[height_gt == 255] = 255
    categories[height_gt <= 0.1] = 0
    categories[(height_gt > 0.1) & (height_gt <= 0.6)] = 1
    categories[(height_gt > 0.6) & (height_gt <= 1.8)] = 2
    categories[(height_gt > 1.8) & (height_gt != 255)] = 3
    return categories


def get_colormap_for_map_seg():
    colors = np.zeros((7, 3), dtype="uint8")
    colors[0, :] = [255, 0, 0]
    colors[1, :] = [255, 255, 255]
    colors[2, :] = [0, 255, 0]  # arrow
    colors[3, :] = [128, 0, 128]
    colors[4, :] = [0, 128, 128]
    colors[5, :] = [255, 127, 80]
    colors[6, :] = [255, 165, 0]
    return colors


def get_colormap_for_instance():
    color_map_30 = [
        (255, 255, 255),  # 背景
        (255, 0, 0),  # 红
        (0, 255, 0),  # 绿
        (0, 0, 255),  # 蓝
        (255, 255, 0),  # 黄
        (255, 0, 255),  # 洋红
        (0, 255, 255),  # 青
        (255, 128, 0),  # 橙
        (128, 255, 128),  # 黄绿
        (0, 128, 255),  # 深天蓝
        (128, 0, 255),  # 紫
        (255, 0, 128),  # 深粉
        (255, 192, 203),  # 粉红
        (128, 128, 0),  # 橄榄
        (128, 0, 128),  # 深紫
        (192, 255, 62),  # 浅黄绿
        (62, 192, 255),  # 浅天蓝
        (192, 62, 255),  # 浅紫
        (255, 255, 100),  # 浅黄
        (255, 62, 192),  # 淡粉
        (192, 255, 0),  # 亮黄绿
        (0, 192, 255),  # 深浅天蓝
        (255, 192, 0),  # 深橙
        (192, 0, 255),  # 紫罗兰
        (0, 255, 128),  # 青绿
        (128, 128, 128),  # 灰色
        (192, 192, 128),  # 浅卡其
        (128, 192, 192),  # 蓝灰
        (192, 128, 192),  # 浅丁香
        (200, 200, 100),  # 浅驼色
    ]
    for i in range(70):
        color_map_30.append((255, 255, 255))
    return np.array(color_map_30, dtype=np.uint8)


def convert_multitype_to_category(multitype_gt):
    class_dim, h, w = multitype_gt.shape
    processed_gt = np.zeros((h, w), dtype=np.uint8)
    ignore_mask = (multitype_gt == 255).all(axis=0)
    processed_gt[ignore_mask] = 255
    # get the probility of idx_0 and idx_1-4
    prob_0 = multitype_gt[0]
    prob_1_4 = multitype_gt[1:5]
    # get the max prob of idx_1-4 (1~4)
    max_class_1_4 = np.argmax(prob_1_4, axis=0) + 1
    max_prob_1_4 = np.max(prob_1_4, axis=0)
    # condition: probility of 1-4 is all 0 and  probility of idx=0 > 0.2
    condition_class_0 = (max_prob_1_4 == 0.0) & (prob_0 > 0.2)
    processed_gt[condition_class_0] = 0
    processed_gt[~condition_class_0 & ~ignore_mask] = max_class_1_4[~condition_class_0 & ~ignore_mask]
    return processed_gt
