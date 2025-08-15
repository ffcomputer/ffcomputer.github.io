import torch
import numpy as np
from typing import List
from collections import defaultdict


def reformat_pred_dict(pred_dict, config):
    pred_dict_new = {}
    all_attr_name = []
    all_res_list = []
    for task_name in pred_dict:
        if not isinstance(pred_dict[task_name], List):
            all_res_list.extend([pred_dict[task_name]])
        else:
            all_res_list.extend(pred_dict[task_name])
        if task_name == "map_seg":
            all_attr_name.extend(["MapSeg_Classification", "MapSeg_Offset", "MapSeg_InstanceEmbed"])
            continue
        attr_name_list = list(config["Task"][task_name]["attribute"].keys())
        if task_name in ["obstacle", "map", "logic", "planning"]:
            attr_name_list.insert(0, f"{task_name}_ref")
        elif task_name == "freespace":
            if config["Task"][task_name]["head"]["head_output_multitype"]:
                attr_name_list.append("FreespaceMultiCategory")
            if config["Task"][task_name]["head"]["head_output_height"]:
                attr_name_list.append("FreespaceHeightCategory")
            if config["Task"][task_name]["head"]["height_out_with_reg"]:
                attr_name_list.append("FreespaceHeightReg")
            if config["Task"][task_name]["head"]["head_output_vismask"]:
                attr_name_list.append("FreespaceVismask")
        all_attr_name.extend(attr_name_list)
    assert len(all_attr_name) == len(all_res_list)
    for attr_name, pred in zip(all_attr_name, all_res_list):
        pred_dict_new[attr_name] = pred
    return pred_dict_new


def unflatten_sequential_data(data, bs, ts):
    if isinstance(data, dict):
        for key, val in data.items():
            data[key] = unflatten_sequential_data(val, bs, ts)
    elif isinstance(data, torch.Tensor):
        _, *feature_dimensions = data.shape
        data = data.reshape(bs, ts, *feature_dimensions)
    else:
        raise TypeError(f"[unflatten_sequential_data] unsupported type {type(data)}")
    return data


def flatten_sequential_data(data):
    if isinstance(data, dict):
        for key, val in data.items():
            data[key] = flatten_sequential_data(val)
    elif isinstance(data, torch.Tensor):
        batch, time, *feature_dimensions = data.shape
        data = data.reshape(batch * time, *feature_dimensions)
    else:
        raise TypeError(f"[flatten_sequential_data] unsupported type {type(data)}")

    return data


def flatten_calibration(calibration):
    # calibration: {'cam_id': {'intrinsic': bs,t,3x3}, 'ego_id': [bs,t]}
    ego_id = calibration.pop('ego_id')  # numpy array of string, shape=[bs,t]
    bs, t = ego_id.shape
    ego_id = np.reshape(ego_id, bs * t)
    calibration = flatten_sequential_data(calibration)  # {'cam_id': {'intrinsic': bs*t,3x3}}
    calibration = repack_calibration(calibration, ego_id, bs * t)
    # [{'cam_id': {'intrinsic': 3x3}, 'ego_id': string}], len=bs*t
    return calibration


def repack_calibration(calibration, ego_id, total_bs):
    new_calib = []
    for bs_idx in range(total_bs):
        curr_new_calib = {'ego_id': ego_id[bs_idx]}
        for cam_id, calib_dict in calibration.items():
            curr_new_calib[cam_id] = {}
            for mat_k, mat_v in calib_dict.items():
                curr_new_calib[cam_id][mat_k] = mat_v[bs_idx]

        new_calib.append(curr_new_calib)
    return new_calib


def select_calibration(calibration, t_idx):
    new_calibration = defaultdict(dict)
    ego_id = calibration['ego_id'][:, t_idx]
    bs = len(ego_id)
    for cam_id, value in calibration.items():
        if cam_id == 'ego_id':
            continue
        for calib_name, calib_value in value.items():
            new_calibration[cam_id][calib_name] = calib_value[:, t_idx, ...]
    new_calibration = repack_calibration(new_calibration, ego_id, bs)
    return new_calibration

def select_calib_by_idx(calib, idx):
    cur_calib = calib[idx]  # {'cam_id': {'intrinsic': 3x3}, 'ego_id': string}
    new_calib = {}
    for name, data in cur_calib.items():
        if name == 'ego_id':
            continue
        new_calib[name] = {}
        for cur_cam_calib_name, cur_cam_calib_value in data.items():
            new_calib[name][cur_cam_calib_name] = cur_cam_calib_value.detach().cpu().numpy()
    return new_calib
