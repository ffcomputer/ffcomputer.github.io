import cv2
import torch
import numpy as np
from util.projection_util import perspective
from util.version_util import get_np_int
from task.base.util.eval_util import dist_pt2line
from task.map.preprocessor.map_preprocess_utils import sample_points


def line_to_mask(obj, mask, left, front, grid_resolution, color, thickness, offset_mask=None, instance_mask=None,
                 instance_id=0):
    # pts: [X/H, Y/W], coords: [x/cols/w, y/rows/h]
    pts = obj['pts']
    coords_x = (left - pts[:, 1]) / grid_resolution[1]
    coords_y = (front - pts[:, 0]) / grid_resolution[0]
    coords = np.stack([coords_x, coords_y], axis=-1).astype(np.int32)
    assert len(coords) >= 2
    cv2.polylines(mask, np.int32([coords]), False, color=color, thickness=thickness)

    if offset_mask is not None or instance_mask is not None:
        mask_this_obj = np.zeros_like(mask, dtype=np.uint8)
        cv2.polylines(mask_this_obj, np.int32([coords]), False, color=color, thickness=thickness)

    if offset_mask is not None and offset_mask.size > 0:
        rows, cols = np.nonzero(mask_this_obj > 0)
        bev_centers = np.zeros((len(rows), 2), dtype=np.float32)
        bev_centers[:, 0] = front - (rows + 0.5) * grid_resolution[0]  # x
        bev_centers[:, 1] = left - (cols + 0.5) * grid_resolution[1]  # y

        offsets = np.zeros_like(bev_centers)
        for i, point in enumerate(bev_centers):
            dist, offset = dist_pt2line(point, pts[:-1], pts[1:], return_offset=True)
            min_idx = dist.squeeze().argmin(axis=-1)
            offset = offset.squeeze()[min_idx]
            offsets[i] = offset

        for idx, (r, c) in enumerate(zip(rows, cols)):
            offset_mask[0, r, c] = offsets[idx, 0]  # front direction offset
            offset_mask[1, r, c] = offsets[idx, 1]  # left direction offset

    if instance_mask is not None and instance_mask.size > 0:
        instance_mask[:, mask_this_obj > 0] = instance_id


def line_to_pvmask(obj, mask, camera_param, height, width, is_fisheye=False, color=1, thickness=1, z=-1.6):
    pts = obj['pts']
    num_sample_pts = 200
    pts, _ = sample_points(pts, num_sample_pts)
    if pts is not None:
        zeros = np.zeros((num_sample_pts, 1))
        zeros[:] = z
        ones = np.ones((num_sample_pts, 1))
        vcs_coords = np.concatenate([pts, zeros, ones], axis=1).transpose(1, 0)
        pix_coords = perspective(vcs_coords, *camera_param, height, width, is_fisheye)
        # pix_coords = pix_coords.numpy()
        cv2.polylines(mask, np.int32([pix_coords]), False, color=color, thickness=thickness)


def get_down_sample_size_ceil(input_size, down_sample_ratio):
    down_sample_size0 = input_size[0] // down_sample_ratio
    down_sample_size1 = input_size[1] // down_sample_ratio
    if input_size[0] % down_sample_ratio != 0:
        down_sample_size0 += 1
    if input_size[1] % down_sample_ratio != 0:
        down_sample_size1 += 1
    return down_sample_size0, down_sample_size1


def rasterize(objs, extra_args, aux_seg, output_seg, config,
              front, back, left, right, grid_resolution):
    seg_classes = aux_seg['seg_classes']
    task_config = config['Task']['map']
    assert seg_classes == 1 or seg_classes == len(task_config['category_dict'])
    bev_h = np.round((front - back) / grid_resolution[0]).astype(get_np_int())
    bev_w = np.round((left - right) / grid_resolution[1]).astype(get_np_int())
    if 'bev_seg' in aux_seg:
        gt_semantic_mask = np.zeros((seg_classes, bev_h, bev_w), dtype=np.uint8)
    else:
        gt_semantic_mask = None
    if output_seg is not None:
        gt_output_seg = np.zeros((output_seg['gt_c'], bev_h, bev_w), dtype=np.float32)
    else:
        gt_output_seg = None

    calib = {}
    if 'pv_seg' in aux_seg:
        input_size = config['Global']['input_size']
        feat_down_sample = aux_seg['pv_seg']['feat_down_sample']
        gt_pv_semantic_mask = {}
        for camera, size in input_size.items():
            down_sample_h, down_sample_w = get_down_sample_size_ceil(size, feat_down_sample)
            gt_pv_semantic_mask[camera] = np.zeros(
                (seg_classes, down_sample_h, down_sample_w), dtype=np.uint8)
        frame_idx = extra_args['frame_idx']
        calibration = extra_args['calibration']

        for name, param in calibration.items():
            if 'extrinsic' in param:
                extrinsic = param['extrinsic'][frame_idx]
                intrisic = param['intrinsic'][frame_idx]
                distCoeffs = param['distCoeffs'][frame_idx]
                scale_factor = torch.eye(3, dtype=intrisic.dtype, device=intrisic.device)
                scale_factor[0, 0] /= feat_down_sample
                scale_factor[1, 1] /= feat_down_sample
                intrisic = scale_factor @ intrisic
                calib[name] = (intrisic, extrinsic, distCoeffs)
    else:
        gt_pv_semantic_mask = None
        feat_down_sample = None

    seg_id = 0
    ins_id = 1
    for obj in objs:
        if len(obj['pts']) < 2:
            continue
        if aux_seg['seg_classes'] != 1:
            for key, value in task_config['category_dict'].items():
                if obj['category'] in value:
                    seg_id = key
                    break
        if 'bev_seg' in aux_seg:
            line_to_mask(obj, gt_semantic_mask[seg_id], left, front, grid_resolution,
                         color=1, thickness=aux_seg['bev_seg']['thickness'])
        if 'pv_seg' in aux_seg:
            for camera_name, camera_param in calib.items():
                is_fisheye = 'fisheye' in camera_name
                size = config['Global']['input_size'][camera_name]
                down_sample_h, down_sample_w = get_down_sample_size_ceil(size, feat_down_sample)
                line_to_pvmask(obj, gt_pv_semantic_mask[camera_name][seg_id], camera_param,
                               height=down_sample_h,
                               width=down_sample_w,
                               is_fisheye=is_fisheye, color=1,
                               thickness=aux_seg['pv_seg'].get('thickness', 1))
        if output_seg is not None:
            category_dict = output_seg.get('category_dict', {})
            if not bool(category_dict):
                output_seg_id = seg_id
            else:
                output_seg_id = -1
                for key, value in category_dict.items():
                    if obj['category'] in value:
                        output_seg_id = key
                        break
                if output_seg_id == -1:
                    continue
            if output_seg['predict_offsets']:
                offset_slice = slice(output_seg['offset_range'].start, output_seg['offset_range'].stop)
                offset_mask = gt_output_seg[offset_slice]
            else:
                offset_mask = None
            if output_seg['instance_embed'] > 0:
                instance_mask = gt_output_seg[-1:, ...]
            else:
                instance_mask = None
            line_to_mask(obj, gt_output_seg[output_seg_id], left, front, grid_resolution, color=1,
                         thickness=output_seg['thickness'],
                         offset_mask=offset_mask, instance_mask=instance_mask, instance_id=ins_id)
            ins_id += 1

    return gt_semantic_mask, gt_pv_semantic_mask, gt_output_seg
