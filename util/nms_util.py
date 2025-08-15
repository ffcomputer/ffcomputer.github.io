import numpy as np
from math import sin, cos
from shapely.geometry import Polygon
from task.base.util.eval_util import chamfer_distance
from util.projection_util import project_bev_to_image


class Box3d:
    def __init__(self, X, Y, Z, L, W, H, yaw, pitch=0, roll=0):
        self.X = X
        self.Y = Y
        self.Z = Z
        self.L = L
        self.W = W
        self.H = H
        self.yaw = yaw
        self.pitch = pitch
        self.roll = roll
        self.corners = self.get_corners()

    def get_corners(self):
        x_corners = self.L / 2 * np.array([1, 1, 1, 1, -1, -1, -1, -1])
        y_corners = self.W / 2 * np.array([1, -1, -1, 1, 1, -1, -1, 1])
        z_corners = self.H / 2 * np.array([1, 1, -1, -1, 1, 1, -1, -1])
        corners = np.vstack((x_corners, y_corners, z_corners))

        rotation_matrix = self.euler_to_rot(self.yaw, self.pitch, self.roll)
        corners = np.dot(rotation_matrix, corners)

        corners[0, :] = corners[0, :] + self.X
        corners[1, :] = corners[1, :] + self.Y
        corners[2, :] = corners[2, :] + self.Z

        return corners

    @staticmethod
    def euler_to_rot(yaw, pitch, roll):
        P = np.array([[cos(pitch), 0, sin(pitch)],
                      [0, 1, 0],
                      [-sin(pitch), 0, cos(pitch)]])
        R = np.array([[1, 0, 0],
                      [0, cos(roll), -sin(roll)],
                      [0, sin(roll), cos(roll)]])
        Y = np.array([[cos(yaw), -sin(yaw), 0],
                      [sin(yaw), cos(yaw), 0],
                      [0, 0, 1]])
        return np.dot(Y, np.dot(P, R))

    def bottom_corners(self):
        return self.corners[:, [2, 3, 7, 6]]


def parse_obj_preprocess(obj):
    X, Y = obj['location'][:2]
    H, W, L = obj['dimension']
    yaw = np.remainder(obj['yaw'], np.pi * 2)
    return X, Y, L, W, H, yaw


def parse_obj_postprocess(obj):
    X, Y, L, W, H, yaw = obj['X'], obj['Y'], obj['L'], obj['W'], obj['H'], obj['yaw']
    return X, Y, L, W, H, yaw


def bev_nms(obj_list, front, right, bev_h_resolution, bev_w_resolution, iou_threshold,
            conf_score_key, parse_obj_func):
    obj_list = sorted(obj_list, key=lambda i: i[conf_score_key], reverse=True)
    polygons = []
    for obj in obj_list:
        X, Y, L, W, H, yaw = parse_obj_func(obj)
        box = Box3d(X, Y, H / 2, L, W, H, yaw)
        pts = box.bottom_corners()[:2].T
        pts[:, 0] = int(front / bev_h_resolution) - pts[:, 0] / bev_h_resolution
        pts[:, 1] = int(right / bev_w_resolution) - pts[:, 1] / bev_w_resolution
        pts[:, [1, 0]] = pts[:, [0, 1]]
        polygons.append(
            Polygon([tuple(pts[0][:2]), tuple(pts[1][:2]), tuple(pts[2][:2]), tuple(pts[3][:2])]))

    selected_polygons = []
    selected_obj = []
    while polygons:
        next_polygon = polygons.pop(0)
        selected_polygons.append(next_polygon)
        next_obj = obj_list.pop(0)
        selected_obj.append(next_obj)
        remaining_polygons = []
        remaining_obj = []
        for idx, (rest_polygon, rest_obj) in enumerate(zip(polygons, obj_list)):
            next_polygon_union_area = next_polygon.union(rest_polygon).area
            if next_polygon_union_area == 0:
                iou = 0
            else:
                iou = next_polygon.intersection(rest_polygon).area / next_polygon_union_area
            if iou < iou_threshold:
                remaining_polygons.append(rest_polygon)
                remaining_obj.append(rest_obj)
        polygons = remaining_polygons
        obj_list = remaining_obj
    return selected_obj


def sat_nms(obj_list, conf_score_key, parse_obj_func, obj_scale=1.0):
    obj_list = sorted(obj_list, key=lambda i: i[conf_score_key], reverse=True)
    if len(obj_list) < 2:
        return obj_list
    boxes = []
    for obj in obj_list:
        X, Y, L, W, _, yaw = parse_obj_func(obj)
        box = [X, Y, L, W, yaw]
        boxes.append(box)

    selected_boxes = []
    selected_obj = []
    while boxes:
        next_box = boxes.pop(0)
        selected_boxes.append(next_box)
        next_obj = obj_list.pop(0)
        selected_obj.append(next_obj)
        remain_boxes = []
        remaining_obj = []
        for rest_box, rest_obj in zip(boxes, obj_list):
            if not sat_intersection(next_box, rest_box, obj_scale):
                remain_boxes.append(rest_box)
                remaining_obj.append(rest_obj)
        boxes = remain_boxes
        obj_list = remaining_obj
    return selected_obj


def get_area(obj, camera_name):
    return (obj['2d_bbox'][camera_name]['ymax'] - obj['2d_bbox'][camera_name]['ymin']) * \
        (obj['2d_bbox'][camera_name]['xmax'] - obj['2d_bbox'][camera_name]['xmin'])


def get_iou(obj1, obj2, camera_name):
    left = max(obj1['2d_bbox'][camera_name]['xmin'], obj2['2d_bbox'][camera_name]['xmin'])
    right = min(obj1['2d_bbox'][camera_name]['xmax'], obj2['2d_bbox'][camera_name]['xmax'])
    top = min(obj1['2d_bbox'][camera_name]['ymax'], obj2['2d_bbox'][camera_name]['ymax'])
    down = max(obj1['2d_bbox'][camera_name]['ymin'], obj2['2d_bbox'][camera_name]['ymin'])
    union = get_area(obj1, camera_name) + get_area(obj2, camera_name)
    if left < right and down < top:
        inter = (right - left) * (top - down)
    else:
        inter = 0
    return inter / (union - inter)


def add_2d_bbox_info(obj_list, cameras, input_size, calib, conf_score_key, parse_obj_func):
    for obj in obj_list:
        obj['2d_bbox'] = {}
        X, Y, L, W, H, yaw = parse_obj_func(obj)
        box3d = Box3d(X, Y, H / 2, L, W, H, yaw)
        box_pts = box3d.corners.transpose(1, 0)
        box_pts_pad = np.ones((box_pts.shape[0], 1), dtype=box_pts.dtype)
        box_pts = np.concatenate([box_pts, box_pts_pad], axis=-1).T

        for camera_name in cameras:
            extrinsic = calib[camera_name]['extrinsic']
            intrinsic = calib[camera_name]['intrinsic']
            distCoeffs = calib[camera_name]['distCoeffs']
            img_h, img_w = input_size[camera_name]
            is_fisheye = 'fisheye' in camera_name
            dist_cam_pts, valid = project_bev_to_image(box_pts, intrinsic, extrinsic,
                                                       distCoeffs, img_h, img_w,
                                                       is_fisheye, is_grid=False)
            if valid.sum() <= 5:
                continue

            xmin = dist_cam_pts[valid][:, 0].min()
            xmax = dist_cam_pts[valid][:, 0].max()
            ymin = dist_cam_pts[valid][:, 1].min()
            ymax = dist_cam_pts[valid][:, 1].max()
            cur_2d_bbox_info = {
                'xmin': xmin,
                'xmax': xmax,
                'ymin': ymin,
                'ymax': ymax,
                'conf': obj[conf_score_key],
                'keep': True
            }
            obj['2d_bbox'][camera_name] = cur_2d_bbox_info


def vru_perspective_nms(obj_list, cameras, input_size, calib, filter_distance,
                        vru_nms_threshold, conf_score_key, category_ids, parse_obj_func):
    add_2d_bbox_info(obj_list, cameras, input_size, calib, conf_score_key, parse_obj_func)
    for category in category_ids:
        for camera_name in cameras:
            bboxes = []
            for obj in obj_list:
                obj_dist = (obj['X'] ** 2 + obj['Y'] ** 2) ** .5
                if obj['category'] == category and camera_name in obj['2d_bbox'] and obj_dist > filter_distance:
                    bboxes.append(obj)
            if len(bboxes) <= 1:
                continue
            bboxes.sort(key=lambda x: x['2d_bbox'][camera_name]['conf'], reverse=True)
            for i in range(len(bboxes) - 1):
                if not bboxes[i]['2d_bbox'][camera_name]['keep']:
                    continue
                for j in range(i + 1, len(bboxes)):
                    if bboxes[j]['2d_bbox'][camera_name]['keep'] and \
                            get_iou(bboxes[i], bboxes[j], camera_name) >= vru_nms_threshold:
                        bboxes[j]['2d_bbox'][camera_name]['keep'] = False

    new_objects = []
    for obj in obj_list:
        all_camera_keep = True
        for camera_name in obj['2d_bbox']:
            if not obj['2d_bbox'][camera_name]['keep']:
                all_camera_keep = False
                break
        if all_camera_keep:
            new_objects.append(obj)
    return new_objects


def box_match_with_ct_nms(
        gt_bboxes,
        pred_bboxes,
        scale_l=1.0,
        scale_w=1.0,
        use_yaw_filter=False,
        yaw_threshold=3.15,
        use_mutual_ctnms=False
):
    r"""Do bbox match by use ct-nms.

    For more detail, please refer to this link:
    https://horizonrobotics.feishu.cn/wiki/WkkmwjgudiNvbJkECCwcycJ5nlh

    Args:
        gt_boxes: GT vcs 2d boxes on bev.
            shape:[num_gt, 5], num_gt is the number of boxes.
            [x, y, l, w, yaw]
            _w_                 yaw (x-axis to box direction, Counterclockwise is positive) # noqa
            \  \                \  | (x-axis)
             \  \  l             \ |
              \__\    (y-axis)____\| (vcs Coordinate System)
        pred_boxes: Predict vcs 2d boxes on bev.
            shape:[num_pred, 5], num_pred is the number of boxes.
            [x, y, l, w, yaw]
        scale_l: Matching threshold in the l direction. If ct_dist_l <
            box_dim_l * scale_l, represents matching in the l direction.
        scale_w: Matching threshold in the w direction. If ct_dist_w <
            box_dim_w * scale_w, represents matching in the w direction.
        use_yaw_filter: Whether use yaw when match two boxes. If
            use_yaw_filter = True, only when the error in yaw between
            two boxes is less than a certain threshold can be matched.
        yaw_threshold: The threshold of yaw error.
        use_mutual_ctnms: If use_mutual_ctnms = False, only compare
            the ct distance with the gt bbox dim. Else, compare the ct
            distance with both gt bbox dim and pred dim.

    Returns:
        array of shape [num_gt, num_pred] and bool dtype .
        return[i][j] express whether the i-th gt bbox and the j-th pred
        bbox is matched.
    """
    num_gt = gt_bboxes.shape[0]
    num_pred = pred_bboxes.shape[0]
    gt_bboxes = np.repeat(gt_bboxes, num_pred, axis=0)
    pred_bboxes = np.tile(pred_bboxes, [num_gt, 1])

    gt_ct = gt_bboxes[:, :2]
    gt_lw = gt_bboxes[:, 2:4]
    gt_yaw = gt_bboxes[:, -1:]
    gt_cos_yaw = np.cos(gt_yaw)
    gt_sin_yaw = np.sin(gt_yaw)

    pred_ct = pred_bboxes[:, :2]
    pred_lw = pred_bboxes[:, 2:4]
    pred_yaw = pred_bboxes[:, -1:]
    pred_cos_yaw = np.cos(pred_yaw)
    pred_sin_yaw = np.sin(pred_yaw)

    gt_unit_vector_l = np.hstack([gt_cos_yaw, gt_sin_yaw])
    gt_unit_vector_w = np.hstack([-gt_sin_yaw, gt_cos_yaw])
    gt_ct_dist_l = ((pred_ct - gt_ct) * gt_unit_vector_l).sum(axis=-1)[
        ..., None
    ]
    gt_ct_dist_w = ((pred_ct - gt_ct) * gt_unit_vector_w).sum(axis=-1)[
        ..., None
    ]
    gt_thresh_l = gt_lw[:, :1] * scale_l
    gt_thresh_w = gt_lw[:, 1:2] * scale_w
    gt_ct_dist = np.abs(np.hstack([gt_ct_dist_l, gt_ct_dist_w]))
    gt_thresh = np.abs(np.hstack([gt_thresh_l, gt_thresh_w]))

    if use_mutual_ctnms:
        pred_unit_vector_l = np.hstack([pred_cos_yaw, pred_sin_yaw])
        pred_unit_vector_w = np.hstack([-pred_sin_yaw, pred_cos_yaw])

        pred_ct_dist_l = ((gt_ct - pred_ct) * pred_unit_vector_l).sum(axis=-1)[
            ..., None
        ]
        pred_ct_dist_w = ((gt_ct - pred_ct) * pred_unit_vector_w).sum(axis=-1)[
            ..., None
        ]
        pred_thresh_l = pred_lw[:, :1] * scale_l
        pred_thresh_w = pred_lw[:, 1:2] * scale_w
        pred_ct_dist = np.abs(np.hstack([pred_ct_dist_l, pred_ct_dist_w]))
        pred_thresh = np.abs(np.hstack([pred_thresh_l, pred_thresh_w]))

    match = (gt_ct_dist < gt_thresh).all(axis=-1)
    if use_mutual_ctnms:
        match = np.logical_or(match, (pred_ct_dist < pred_thresh).all(axis=-1))
    if use_yaw_filter:
        yaw_error = np.abs((gt_yaw - pred_yaw)) % (2 * np.pi)
        yaw_error_standard = yaw_error > np.pi
        yaw_error[yaw_error_standard] = (
                2 * np.pi - yaw_error[yaw_error_standard]
        )

        match = np.logical_and(match, yaw_error.squeeze() < yaw_threshold)
    match = match.reshape(num_gt, num_pred)

    return match


def let_nms(
        gt_bboxes,
        pred_bboxes,
        p_t,
        min_t,
        max_t,
        e_loc_threshold,
        radius=None,
        angle_threshold=3.15,
        area_threshold=1e-6,
        allow_yaw_opposite=False,
        ct_nms_param=None
):
    """Do nms between GT and pred bboxes by using the way of let-iou.

    This nms function is written based on the following paper:
    `LET-3D-AP: Longitudinal Error Tolerant 3D Average Precision for
    Camera-Only 3D Detection`. For more detail, please refer to this link:
    https://horizonrobotics.feishu.cn/wiki/wikcnNHqbpiTzAPPBVwiEujsMke#

    Args:
        pred_boxes: Predict rotated 2d Boxes,
            shape:[num_pred, 5], num_pred is the number of boxes.
        gt_boxes: GT rotated 2d boxes. shape:[num_gt, 5],
            num_gt is the number of boxes.
        p_t: The percentage of longitudinal error tolerance.
        min_t: The minimum tolerance distance for longitudinal error.
        max_t: The maximum tolerance distance for longitudinal error.
        radius: The radius range with the gt center point as the
            center is used to suppress the FP.
        e_loc_threshold: The threshold of location error.
        angle_threshold: The threshold of angle error, defaults is 3.15,
            which is rounding up pi to 2 decimal places, means no limit
            on angle.
        area_threshold: The threshold of area ratio, which means
            area of small box / area of large box should be large than
            area_threshold, so area_threshold should less than 1,
            defaults is 1e-6.
        allow_yaw_opposite: Whether the yaw angle is allowed to differ
            by 180 degrees, more details refer to this link:
            https://horizonrobotics.feishu.cn/wiki/HHULwkOwIiisCTkyRepcSrusnFf#
        ct_nms_param: If ct_nms_param is None, use the original center
            point distance to match repeating box. Else, use ct nms to
            replace the eloc. Detailed parameters can be found in function
            ct_match.

    Returns:
        keep or not of pred boxes.
    """
    num_pred = pred_bboxes.shape[0]
    num_gt = gt_bboxes.shape[0]
    left = np.ones((num_gt, num_pred))
    for idx_gt in range(num_gt):
        for idx_pred in range(num_pred):
            pred_bbox_center = pred_bboxes[idx_pred][:2][::-1]
            gt_bbox_center = gt_bboxes[idx_gt][:2][::-1]
            # eloc
            e_loc = pred_bbox_center - gt_bbox_center
            g_norm = np.linalg.norm(gt_bbox_center)
            p_norm = np.linalg.norm(pred_bbox_center)
            u_g = gt_bbox_center / g_norm
            u_p = pred_bbox_center / p_norm
            # elon
            e_lon = (e_loc.dot(u_g)) * u_g
            e_lon_norm = np.linalg.norm(e_lon)
            # al
            tl = max(p_t * g_norm, min_t)
            tl = min(tl, max_t)
            al = 1 - min(e_lon_norm / tl, 1.0)
            # eloc norm
            e_loc_norm = np.linalg.norm(e_loc)
            # ct_nms
            if ct_nms_param is not None:
                ct_nms_match = box_match_with_ct_nms(
                    gt_bboxes=gt_bboxes[idx_gt: idx_gt + 1, :],
                    pred_bboxes=pred_bboxes[idx_pred: idx_pred + 1, :],
                    **ct_nms_param,
                )
                if ct_nms_match.all():
                    left[idx_gt][idx_pred] = 0
                    continue
            elif radius is not None:
                if e_loc_norm < radius:
                    left[idx_gt][idx_pred] = 0
                    continue
            if al > 0.0:
                # p aligned
                pred_aligned_center = (gt_bbox_center.dot(u_p)) * u_p
                e_loc_aligned = pred_aligned_center - gt_bbox_center
                e_loc_aligned_norm = np.linalg.norm(e_loc_aligned)
                # angle error
                pred_angle = pred_bboxes[idx_pred][-1]
                gt_angle = gt_bboxes[idx_gt][-1]
                error_angle = (pred_angle - gt_angle) % (np.pi * 2)
                error_angle = (
                    error_angle
                    if error_angle <= np.pi
                    else np.pi * 2 - error_angle
                )
                if allow_yaw_opposite:
                    error_angle = min(
                        abs(abs(pred_angle - gt_angle) - np.pi)
                        % np.pi,  # noqa
                        error_angle,
                    )
                # area ratio
                pred_area = pred_bboxes[idx_pred][2] * pred_bboxes[idx_pred][3]
                gt_area = gt_bboxes[idx_gt][2] * gt_bboxes[idx_gt][3]
                area_ratio = pred_area / (gt_area + 1e-8)
                if (
                        e_loc_aligned_norm < e_loc_threshold
                        and error_angle < angle_threshold
                        and area_threshold < area_ratio < 1 / area_threshold
                ):
                    left[idx_gt][idx_pred] = 0
    return left


def bev_let_nms_impl(boxes, scores, let_nms_param, cls_ids, agnostic):
    assert len(boxes) == len(scores), "len(scores) must be equal to len(boxes)"
    assert len(cls_ids) == len(scores), "len(cls_ids) must be equal to len(scores)"
    if boxes.shape[1] == 7:
        # keep consistent with rotate_2d iou calculation format
        loc_xy = boxes[:, :2]
        dim_lw = boxes[:, 5:3:-1]
        yaw = boxes[:, -1:]
        det_bbox3d = np.concatenate([loc_xy, dim_lw, yaw], axis=1)
    else:
        assert boxes.shape[1] == 5
        det_bbox3d = boxes

    order = np.argsort(scores, kind="stable")
    keep = np.zeros(det_bbox3d.shape[0])

    # picked_boxes = []
    while order.size > 0:
        index = order[-1]
        keep[index] = 1
        # picked_boxes.append(det_bbox3d[index])
        current_box = np.expand_dims(det_bbox3d[index], axis=0)
        left_boxes = det_bbox3d[order[:-1]]
        left = let_nms(
            current_box, left_boxes, **let_nms_param[cls_ids[index]]
        )
        left = np.squeeze(left)
        if agnostic:
            left = np.where(left)
        else:
            current_id = cls_ids[index]
            left_ids = cls_ids[order[:-1]]
            left = np.where(np.logical_or(left, left_ids != current_id))
        order = order[left]
    return keep.astype("bool")


def bev_let_nms(obj_list, conf_score_key, let_nms_params, agnostic, parse_obj_func):
    obj_list = sorted(obj_list, key=lambda i: i[conf_score_key], reverse=True)
    if len(obj_list) == 0:
        return obj_list
    boxes = []
    scores = []
    cls_ids = []
    for obj in obj_list:
        X, Y, L, W, _, yaw = parse_obj_func(obj)
        box = [X, Y, L, W, yaw]
        boxes.append(box)
        scores.append(obj[conf_score_key])
        cls_ids.append(int(obj["category"]))
    boxes = np.array(boxes)
    scores = np.array(scores)
    cls_ids = np.array(cls_ids)
    keep = bev_let_nms_impl(boxes, scores, let_nms_params, cls_ids, agnostic)
    assert len(keep) == len(obj_list)
    keep_objs = [obj for obj, k in zip(obj_list, keep) if k]
    return keep_objs

def map_nms(obj_list, map_nms_param, conf_score_key):
    obj_list = sorted(obj_list, key=lambda i: i[conf_score_key], reverse=True)
    selected_obj = []
    while obj_list:
        cur_obj = obj_list.pop(0)
        selected_obj.append(cur_obj)
        remaining_obj = []
        for rest_obj in obj_list:
            if cur_obj['category'] != rest_obj['category']:
                remaining_obj.append(rest_obj)
                continue
            if map_nms_param[cur_obj['category']]['method'] == 'iou':
                iou_thre = map_nms_param[cur_obj['category']]['thre']
                next_polygon = Polygon(cur_obj['pts'].tolist()).convex_hull
                rest_polygon = Polygon(rest_obj['pts'].tolist()).convex_hull
                iou = next_polygon.intersection(rest_polygon).area / (next_polygon.union(rest_polygon).area + 1e-5)
                if iou < iou_thre:
                    remaining_obj.append(rest_obj)
            elif map_nms_param[cur_obj['category']]['method'] == 'dis':
                chamfer_thre = None
                if 'mix_nms_cfg' in map_nms_param[cur_obj['category']]:
                    for cur_name in map_nms_param[cur_obj['category']]['mix_nms_cfg']:
                        if cur_obj.get(cur_name) is not None and  rest_obj.get(cur_name) is not None:
                            mix_sub_key = f'{cur_obj[cur_name]}_{rest_obj[cur_name]}'
                            chamfer_thre = map_nms_param[cur_obj['category']]['mix_nms_cfg'][cur_name].get(mix_sub_key, {}).get('thre')
                            if chamfer_thre is not None:
                                break
                if chamfer_thre is None:
                    if 'thre' in map_nms_param[cur_obj['category']]:
                        chamfer_thre = map_nms_param[cur_obj['category']]['thre']
                    else:
                        ratio_thre = map_nms_param[cur_obj['category']]['ratio_thre']
                        min_thre = map_nms_param[cur_obj['category']]['min_thre']
                        max_thre = map_nms_param[cur_obj['category']]['max_thre']
                        chamfer_thre = ratio_thre * min(get_length(cur_obj['pts']), get_length(rest_obj['pts']))
                        chamfer_thre = max(min_thre, min(chamfer_thre, max_thre))
                dis = chamfer_distance(cur_obj['pts'], rest_obj['pts'], method='min')
                if dis > chamfer_thre:
                    remaining_obj.append(rest_obj)
            else:
                raise NotImplementedError(f'{map_nms_param[cur_obj["category"]]["method"]} is not supported')
        obj_list = remaining_obj
    return selected_obj


def get_length(pts):
    assert pts.shape[-1] == 2
    segments = np.diff(pts, axis=0)
    segments_length = np.linalg.norm(segments, axis=1)
    total_length = segments_length.sum()
    return total_length


def clip_segment(pts, min_length, max_length):
    segment = pts[1] - pts[0]
    current_length = np.linalg.norm(segment)
    center = (pts[0] + pts[1]) / 2

    if min_length <= current_length <= max_length:
        return pts

    direction = segment / current_length
    half_length = min(max(min_length, current_length), max_length) / 2

    new_pts = np.array([
        center - direction * half_length,
        center + direction * half_length
    ])

    return new_pts


def remove_duplicated_point(pts):
    _, indices = np.unique(pts, axis=0, return_index=True)
    sorted_indices = np.sort(indices)
    ordered_unique_pts = pts[sorted_indices]
    return ordered_unique_pts


def calculate_corners(P1, P2, L):
    x1, y1 = P1
    x2, y2 = P2
    d_x = x2 - x1
    d_y = y2 - y1
    edge_length = np.sqrt(d_x ** 2 + d_y ** 2)
    u_x = d_x / edge_length
    u_y = d_y / edge_length
    v_x = -u_y
    v_y = u_x
    C0 = [x1 + L * v_x / 2, y1 + L * v_y / 2]
    C1 = [x2 + L * v_x / 2, y2 + L * v_y / 2]
    C3 = [x1 - L * v_x / 2, y1 - L * v_y / 2]
    C2 = [x2 - L * v_x / 2, y2 - L * v_y / 2]
    return C0, C1, C2, C3


def calculate_center_line(box):
    assert box.shape[0] == 4
    start = (box[0] + box[3]) / 2
    end = (box[1] + box[2]) / 2
    return np.vstack([start, end])


def is_parallel(vectors1, vectors2, angle_thres):
    thres = np.cos(np.deg2rad(angle_thres))
    vectors1 = vectors1.astype(np.float64)
    vectors2 = vectors2.astype(np.float64)
    cos = (vectors1 @ vectors2.T) / \
          (np.linalg.norm(vectors1, axis=-1)[:, None] * np.linalg.norm(vectors2, axis=-1)[None] + 1e-5)
    return np.abs(cos) > thres


def rotate_point(x, y, cx, cy, angle_rad):
    cos_a, sin_a = cos(angle_rad), sin(angle_rad)
    rx = cx + (x - cx) * cos_a - (y - cy) * sin_a
    ry = cy + (x - cx) * sin_a + (y - cy) * cos_a
    return rx, ry


def get_rotated_bbox_vertices(cx, cy, w, h, angle, scale=1.0):
    w = w * scale
    h = h * scale
    half_w, half_h = w / 2, h / 2
    vertices = [(cx - half_w, cy - half_h), (cx + half_w, cy - half_h), (cx + half_w, cy + half_h),
                (cx - half_w, cy + half_h)]
    return [rotate_point(x, y, cx, cy, angle) for x, y in vertices]


def get_edges(vertices):
    return [(vertices[i], vertices[(i + 1) % len(vertices)]) for i in range(len(vertices))]


def get_axis(edge):
    x1, y1 = edge[0]
    x2, y2 = edge[1]
    return y2 - y1, x1 - x2


def project(vertices, axis):
    dots = [vertex[0] * axis[0] + vertex[1] * axis[1] for vertex in vertices]
    return min(dots), max(dots)


def overlap(projection1, projection2):
    return min(projection1[1], projection2[1]) >= max(projection1[0], projection2[0])


def sat_intersection(bbox1, bbox2, scale=1.0):
    vertices1 = get_rotated_bbox_vertices(*bbox1, scale)
    vertices2 = get_rotated_bbox_vertices(*bbox2, scale)
    edges = get_edges(vertices1) + get_edges(vertices2)
    for edge in edges:
        axis = get_axis(edge)
        projection1 = project(vertices1, axis)
        projection2 = project(vertices2, axis)
        if not overlap(projection1, projection2):
            return False  # Separating axis found, no intersection
    return True  # No separating axis found, boxes intersect
