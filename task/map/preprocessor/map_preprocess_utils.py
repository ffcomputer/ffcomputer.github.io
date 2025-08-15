import logging
import cv2
import math
import numpy as np
from shapely.geometry import LineString
from task.base.util.eval_util import dist_pt2line
from util.misc import decimal_div, decimal_minus


def get_category_id(category, category_dict):
    category_id = -1
    for key, value in category_dict.items():
        if category in value:
            category_id = key
            break
    return category_id


def sample_points(pts, num_pts):
    if len(pts) >= 2:
        pts = np.array(pts)
        seg_length = np.linalg.norm(pts[1:] - pts[:-1], axis=-1)
        cum_length = np.cumsum(seg_length)
        cum_length = np.concatenate([np.zeros(1, dtype=cum_length.dtype), cum_length])
        pts = LineString(pts)
        if not math.isclose(cum_length[-1], pts.length, abs_tol=1e-2):
            logging.warning(f'cum_length and pts.length is not close: '
                            f'cum_length={cum_length[-1]},pts.length={pts.length}')
        distances = np.linspace(0, pts.length, num_pts)
        sampled_pts = np.array([list(pts.interpolate(distance).coords) for distance in distances])
        sampled_pts = sampled_pts.reshape(-1, 2)
        # 20,1 - 1,N = 20,N
        gap = np.abs(distances[:, None] - cum_length[None, :])
        nearest_idx_min = np.argmin(gap, axis=-1)
        nearest_idx_max = gap.shape[-1] - 1 - np.argmin(gap[..., ::-1], axis=-1)
        nearest_idx = np.where(distances <= cum_length[nearest_idx_min], nearest_idx_min, nearest_idx_max)
    else:
        sampled_pts = None
        nearest_idx = None
    return sampled_pts, nearest_idx


def dialate_mask(mask, kernel_size, idx):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    cur_mask = (mask == idx).astype(np.uint8)
    dilated_mask = cv2.dilate(cur_mask, kernel, iterations=1)
    mask = mask.copy()
    mask[dilated_mask == 1] = idx
    return mask


def crop(raw_data, raw_range, crop_range, return_resolution=False):
    # range: [left, front, right, back]
    h, w = raw_data.shape
    raw_resolution = (
        decimal_div(abs(decimal_minus(raw_range[0], raw_range[2])), w),
        decimal_div(abs(decimal_minus(raw_range[1], raw_range[3])), h))  # (y, x)

    top = int(decimal_div(decimal_minus(raw_range[1], crop_range[1]), raw_resolution[1]))
    left = int(decimal_div(decimal_minus(raw_range[0], crop_range[0]), raw_resolution[0]))
    crop_h = int(decimal_div(decimal_minus(crop_range[1], crop_range[3]), raw_resolution[1]))
    crop_w = int(decimal_div(decimal_minus(crop_range[0], crop_range[2]), raw_resolution[0]))

    if return_resolution:
        return raw_data[top: top + crop_h, left: left + crop_w], raw_resolution
    else:
        return raw_data[top: top + crop_h, left: left + crop_w]


def get_visibilty_by_vismask(pts, mask, range, resolution):
    # 0 for visible, 1 for invisible, 255 for ignore
    h, w = mask.shape
    pts_x = ((range[0] - resolution[0] / 2 - pts[:, 1]) / resolution[0]).astype(np.int32).clip(0, w - 1)
    pts_y = ((range[1] - resolution[1] / 2 - pts[:, 0]) / resolution[1]).astype(np.int32).clip(0, h - 1)
    visibility = mask[pts_y, pts_x].astype(np.float32)
    visibility[visibility == 255] = 2
    visibility = 1 - visibility
    return visibility


def is_clockwise(polygon):
    """
    Check if the points in the polygon are ordered in a clockwise manner.
    """
    # https://web.archive.org/web/20080209143651/http://cgafaq.info:80/wiki/Polygon_Area
    coords = polygon[:, :2]
    xs, ys = np.vstack([coords, coords[1]]).T
    area = np.sum(xs[1:-1] * (ys[:-2] - ys[2:]))
    return area > 0


def douglas_peucker(points, epsilon):
    if len(points) < 3:
        return points

    start, end = points[:1], points[-1:]
    distances = dist_pt2line(points[1:-1], start, end)
    distances = np.squeeze(distances, axis=-1)
    max_distance_index = np.argmax(distances)
    max_distance = distances[max_distance_index]

    if max_distance > epsilon:
        index = max_distance_index + 1
        left_segment = douglas_peucker(points[:index + 1], epsilon)
        right_segment = douglas_peucker(points[index:], epsilon)
        return np.vstack((left_segment[:-1], right_segment))

    return np.vstack([start, end])


def ccw(A, B, C):
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])
