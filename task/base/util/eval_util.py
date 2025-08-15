import copy
import math
import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from collections import defaultdict

EPS = 1e-6


def cal_extra_attr_property_instance_level(pred_attr, gt_attr):
    if gt_attr == -999:
        return 'ignore'
    if gt_attr == pred_attr:
        return 'true'
    else:
        return 'false'


def cal_extra_attr_property_point_level(pred_attr, gt_attr):
    assert len(pred_attr) == len(gt_attr)
    result_dict = {
        'ignore': 0,
        'true': 0,
        'false': 0
    }
    for i in range(len(pred_attr)):
        if gt_attr[i] == -999:
            result_dict['ignore'] += 1
            continue

        if gt_attr[i] == pred_attr[i]:
            result_dict['true'] += 1
        else:
            result_dict['false'] += 1
    return 'ignore%d_true%d_false%d' % (result_dict['ignore'], result_dict['true'], result_dict['false'])


def cal_extra_attr_property_instance_level_special_class(pred_id, pred_attr, gt_id, gt_attr, class_ids):
    if (class_ids is not None and (pred_id not in class_ids or gt_id not in class_ids)) or gt_attr == -999:
        return 'ignore'
    if gt_attr == pred_attr:
        return 'true'
    else:
        return 'false'


def chamfer_distance(array1, array2, method):
    _, num_features1 = array1.shape
    _, num_features2 = array2.shape
    assert num_features1 == num_features2

    dist1 = dist_pt2line(array1, array2[:-1], array2[1:])
    dist2 = dist_pt2line(array2, array1[:-1], array1[1:])
    av_dist1 = dist1.min(axis=-1).mean()
    av_dist2 = dist2.min(axis=-1).mean()
    if method == 'mean':
        dist = 0.5 * (av_dist1 + av_dist2)
    elif method == 'min':
        dist = min(av_dist1, av_dist2)
    else:
        raise not NotImplementedError(f'{method} is not supported')
    return dist


def polygone_iou(pts1, pts2):
    polygon1 = Polygon(pts1).convex_hull
    polygon2 = Polygon(pts2).convex_hull
    iou = polygon1.intersection(polygon2).area / (polygon1.union(polygon2).area + 1e-5)
    return iou


def _array2samples_distance(array1, array2):
    num_point, num_features = array1.shape
    # repeat format: ab, ab, ab,...
    expanded_array1 = np.tile(array1, (num_point, 1))  # num_pts*num_pts, 2
    # repeat format: aaa..., bbb...
    expanded_array2 = np.expand_dims(array2, 1)  # num_pts,2 --> num_pts,1,2
    expanded_array2 = np.tile(expanded_array2, (1, num_point, 1))  # num_pts,1,2 --> num_pts,num_pts,2
    expanded_array2 = np.reshape(expanded_array2, (-1, num_features))  # num_pts,num_pts,2-->1600,2
    distances = np.linalg.norm(expanded_array1 - expanded_array2, axis=1)  # 1600
    distances = np.reshape(distances, (num_point, num_point))  # num_pts,num_pts
    distances = np.min(distances, axis=1)
    distances = np.mean(distances)
    return distances


def generate_permuted_pts(poly_pts):
    num_pts, num_coords = poly_pts.shape
    start_pts = poly_pts[0, :]  # num_pts,2
    end_pts = poly_pts[-1, :]
    is_poly = np.equal(start_pts, end_pts).all()
    permuted_pts = []
    if is_poly:
        for shift_i in range(num_pts - 1):
            rolled_pts = np.roll(poly_pts[:-1, :], shift=-shift_i, axis=0)
            rolled_pts_to_concat = rolled_pts[0, :]
            rolled_pts_to_concat = rolled_pts_to_concat[None, :]
            rolled_pts = np.concatenate([rolled_pts, rolled_pts_to_concat], axis=0)
            permuted_pts.append(rolled_pts)
            permuted_pts.append(np.flip(rolled_pts, axis=0))

    else:
        permuted_pts.append(poly_pts)
        permuted_pts.append(np.flip(poly_pts, axis=0))

    permuted_pts = np.stack(permuted_pts, axis=0)  # permute_count,num_pts,2
    return permuted_pts


def ordered_angle_distance(gt, pred):
    # cal pred angles
    pred_deltas = np.diff(pred, axis=0)  # num_pts, 2
    angles_pred = np.arctan2(pred_deltas[:, 1], pred_deltas[:, 0]) * 180 / np.pi

    # get permuted targets
    permuted_gt = generate_permuted_pts(gt)  # permute_count,pts,2
    num_orders, num_pts, num_coords = permuted_gt.shape

    # one-to-one vertex-level matching
    pred = pred.reshape(1, -1)  # 1, num_pts*2
    permuted_gt = permuted_gt.reshape(num_orders, -1)  # num_orders, num_pts*2
    cost = np.sum(np.abs(pred - permuted_gt), axis=1)
    opt_index = np.argmin(cost, axis=0)
    matched_gt = permuted_gt[opt_index]
    matched_gt = matched_gt.reshape(num_pts, num_coords)  # num_pts, 2

    # cal gt angles
    gt_deltas = np.diff(matched_gt, axis=0)
    angles_gt = np.arctan2(gt_deltas[:, 1], gt_deltas[:, 0]) * 180 / np.pi

    # cal average angle distance
    angle_error = np.abs(angles_gt - angles_pred)
    angle_error_normed = (angle_error + 180) % 360 - 180
    dist = np.abs(angle_error_normed).mean()
    return dist


def cal_prediction_ADE_FDE(pred_X, pred_Y, gt_X, gt_Y):
    # sanity check
    pred_len = len(pred_X)
    assert len(pred_Y) == pred_len
    assert len(gt_X) == pred_len
    assert len(gt_Y) == pred_len

    # compute ADE
    sum_d = 0
    sum_count = 0
    for i in range(pred_len):
        if gt_X[i] == -999 and gt_Y[i] == -999:
            continue
        d2 = (pred_X[i] - gt_X[i]) ** 2 + (pred_Y[i] - gt_Y[i]) ** 2
        d = d2 ** 0.5
        sum_d += d
        sum_count += 1
    ade = sum_d / sum_count if sum_count != 0 else 0

    # compute FDE
    fde = 0
    for i in range(pred_len - 1, -1, -1):
        if gt_X[i] == -999 and gt_Y[i] == -999:
            continue
        d2 = (pred_X[i] - gt_X[i]) ** 2 + (pred_Y[i] - gt_Y[i]) ** 2
        fde = d2 ** 0.5
        break

    return ade, fde


def cal_relative_dist_error(pred_center, gt_center):
    assert len(pred_center) == len(gt_center)
    err = 0.0
    dist = 0.0
    for i in range(len(gt_center)):
        err += (gt_center[i] - pred_center[i]) ** 2.0
        dist += gt_center[i] ** 2.0
    relative_err = (err ** 0.5) / ((dist ** 0.5) + EPS)
    return relative_err


def cal_specific_class_error(pred_id, pred_pts, gt_id, gt_pts, class_ids):
    if class_ids is not None and (pred_id not in class_ids or gt_id not in class_ids):
        return float("naN")
    return np.mean(np.abs(pred_pts - gt_pts))


def cal_yaw_error(pred_yaw, gt_yaw):
    yaw_error = math.acos(math.cos(pred_yaw - gt_yaw)) / math.pi * 180.0
    return yaw_error


def cal_relative_error(pred_val, gt_val):
    return abs(pred_val - gt_val) / (abs(gt_val) + EPS)


def cal_relative_size_error(pred_size, gt_size):
    assert len(gt_size) == len(pred_size)
    relative_err = 0.0
    for i in range(len(gt_size)):
        relative_err += abs(pred_size[i] - gt_size[i]) / (abs(gt_size[i]) + EPS)
    relative_err /= len(gt_size)
    return relative_err


def compute_extra_attr_acc_instance_level(df, k):
    if df.empty or k not in df:
        df_true_false = {"ignore": 0, "true": 0, "false": 0}
    else:
        df_true_false = (df[k].value_counts(normalize=False).to_dict(into=defaultdict(int)))

    true_count, false_count = df_true_false['true'], df_true_false['false']
    total = true_count + false_count
    if total == 0:
        return float("naN")
    return true_count / total


def compute_extra_attr_acc_point_level(df, k):
    if df.empty or k not in df:
        df_true_false = {"ignore": 0, "true": 0, "false": 0}
    else:
        new_df = df[k].dropna()
        if len(new_df) == 0:
            df_true_false = {"ignore": 0, "true": 0, "false": 0}
        else:
            ignore_count = 0
            true_count = 0
            false_count = 0
            for result_dict in new_df:
                result_dict_split = result_dict.split('_')
                ignore_count += int(result_dict_split[0].replace('ignore', ''))
                true_count += int(result_dict_split[1].replace('true', ''))
                false_count += int(result_dict_split[2].replace('false', ''))
            df_true_false = {"ignore": ignore_count, "true": true_count, "false": false_count}

    true_count, false_count = df_true_false['true'], df_true_false['false']
    total = true_count + false_count
    if total == 0:
        return float("naN")
    return true_count / total


def compute_yaw_error(df, k):
    if df.empty:
        return float("naN"), float("naN"), float("naN")
    df = df.dropna(subset=[k]) if k in df else df
    if k in df:
        return df[k].mean(), df[k].std(ddof=0), df[k].quantile(q=0.95)
    else:
        return float("naN"), float("naN"), float("naN")

def compute_error2(df, k, del_value=-1):
    if df.empty:
        return 0.0, 0.0, 0.0
    df = df.dropna(subset=[k]) if k in df else df
    if k in df.columns:
        df = df[df[k] != del_value]
        return df[k].mean(), df[k].std(ddof=0), df[k].quantile(q=0.95)
    else:
        return 0.0, 0.0, 0.0

def compute_error(df, k):
    if df.empty:
        return 0.0, 0.0, 0.0
    df = df.dropna(subset=[k]) if k in df else df
    if k in df:
        return df[k].mean(), df[k].std(ddof=0), df[k].quantile(q=0.95)
    else:
        return 0.0, 0.0, 0.0


def compute_f1(pred_tp, pred_fp, gt_tp, gt_fn):
    precision = pred_tp / (pred_tp + pred_fp) if (pred_tp + pred_fp) != 0 else float("naN")
    recall = gt_tp / (gt_tp + gt_fn) if (gt_tp + gt_fn) != 0 else float("naN")
    f1 = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) != 0
        else float("naN")
    )
    return precision, recall, f1


def compute_tp_fp_fn(pred_df, gt_df, cal_rate=None):
    if pred_df.empty:
        pred_df_tp_fp = {"FP": 0, "TP": 0}
    else:
        pred_df_tp_fp = (
            pred_df["property"].value_counts(normalize=cal_rate).to_dict(into=defaultdict(int))
        )

    if gt_df.empty:
        gt_df_tp_fn = {"TP": 0, "FN": 0}
    else:
        gt_df_tp_fn = (
            gt_df["property"].value_counts(normalize=cal_rate).to_dict(into=defaultdict(int))
        )

    return pred_df_tp_fp["TP"], pred_df_tp_fp["FP"], gt_df_tp_fn["TP"], gt_df_tp_fn["FN"]


def select_dataframe_by_yaw(df, k, v):
    filtered_df = df
    if filtered_df.empty:
        return filtered_df
    assert isinstance(v, (list, tuple))
    assert len(v) == 2 or len(v) == 3

    all_f_idx = []
    for v_range in v:
        assert len(v_range) == 2
        v_min = v_range[0] / 180.0 * np.pi
        v_max = v_range[1] / 180.0 * np.pi
        f_idx = (filtered_df[k] > v_min) & (filtered_df[k] <= v_max)
        all_f_idx.append(f_idx)

    idx = all_f_idx[0]
    for i in range(1, len(v)):
        idx |= all_f_idx[i]
    filtered_df = filtered_df[idx]
    return filtered_df


def select_dataframe_by_distance(df, value):
    filtered_df = df
    if filtered_df.empty:
        return filtered_df
    assert isinstance(value, (list, tuple)) and len(value) == 2
    dists_X = filtered_df['X'] ** 2
    dists_Y = filtered_df['Y'] ** 2
    for i in range(len(dists_X)):
        dists_X[i] += dists_Y[i]
    dist = [d ** 0.5 for d in dists_X]
    idx = [value[0] <= d < value[1] for d in dist]
    idx = pd.array(idx, dtype="boolean")
    filtered_df = filtered_df[idx]
    return filtered_df


def select_dataframe(df, keyword, value):
    if df.empty:
        return df
    filtered_df = df[df[keyword] == value]
    return filtered_df


def filter_low_conf(pred_df, gt_df, conf_thres):
    filtered_pred_df = copy.deepcopy(pred_df)
    if not pred_df.empty:
        filtered_pred_df = pred_df[pred_df["conf"] >= conf_thres]
    filtered_gt_df = copy.deepcopy(gt_df)
    if not gt_df.empty and "matched_conf" in gt_df:
        filtered_gt_df = copy.deepcopy(gt_df)
        idx = filtered_gt_df["matched_conf"] < conf_thres
        filtered_gt_df.loc[idx, "property"] = "FN"
    return filtered_pred_df, filtered_gt_df


def dist_pt2line(p, starts, ends, return_direction=False, return_offset=False):
    """Compute the distance between a point and multi line segments.

    Args:
        p: numpy with shape [..., N, 2], the candinate point.
        starts: numpy with shape [..., M, 2], the start point of line segments.
        ends: numpy with shape [..., M, 2], the end point of line segments.

    Returns:
        dist: numpy with shape [..., N, M], the distance from point p to
            segment.
    """
    p = p[..., None, :]
    starts = starts[..., None, :, :]
    ends = ends[..., None, :, :]
    ab = ends - starts
    ap = p - starts

    # Compute dot products
    ab_ab = np.sum(ab * ab, axis=-1)
    ap_ab = np.sum(ap * ab, axis=-1)
    t = np.clip(ap_ab / (ab_ab + 1e-8), 0, 1)
    pt = starts + t[..., None] * ab
    direct = pt - p
    dist = np.linalg.norm(direct, axis=-1)
    if return_direction:
        direct = direct / dist[..., None].clip(min=1e-6)
        return dist, direct
    elif return_offset:
        return dist, direct
    else:
        return dist


class InstanceInfo:
    def __init__(self, obj, is_gt, extra_args):
        self.is_gt = is_gt
        for key, value in obj.items():
            setattr(self, key, value)
        self.frame_id = extra_args['frame_id']

    def to_dict(self, idx):
        box_dict = copy.deepcopy(self.__dict__)
        box_dict["idx"] = idx
        if self.is_gt:
            box_dict["property"] = 'FN'
        else:
            box_dict["property"] = 'FP'
        return box_dict
