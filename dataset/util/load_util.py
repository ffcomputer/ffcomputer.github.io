import hashlib
import json
import pickle
import os
import copy
import numpy as np
from PIL import Image
from uuid import UUID, uuid5
from dataset.util.lmdb_wrapper import LmdbReadList
from util.radar_util import EmptyRadarReader
from util.version_util import get_np_float
from pytorch_lightning.utilities import rank_zero_info
from dataset.util.map_prior_enum_dict import (
    map_prior_line_type_dict,
    map_prior_lane_marking_type_dict,
    map_prior_category_dict,
    map_prior_map_key_word_projection,
    map_prior_line_subtype_projection,
    map_prior_roadedge_list,
    map_prior_roadedge_subtype,
    map_prior_gt_color_dict
)

OBSTACLE_CATEGORY_MAPPING = {
    0: 'Car',
    1: 'Cyclist',
    2: 'Pedestrian',
    3: 'Truck',
    4: 'Tricycle',
    5: 'Bus',
    6: 'Construction',
    7: 'Blur',
    8: 'Other',
    9: 'Van',
    10: 'BigMot'
}

SOD3D_CATEGORY_MAPPING = {
    0: 'TrafficCone',
    1: 'TrafficBollard',
    2: 'AFrameSign',
    3: 'WarningTriangle',
    4: 'CrashBarrel'
}

def get_key(frame, camera_view_name='camera_front'):
    ts = frame[camera_view_name]
    pack_dir = frame['pack_dir']
    site_id = pack_dir.split("/")[0]
    key = f'{site_id}_{ts}'
    return key


def get_frame_uuid(frame_sync_info):
    frame_sync_info2 = copy.deepcopy(frame_sync_info)
    if 'clip_idx' in frame_sync_info2:
        frame_sync_info2.pop('clip_idx')
    if 'frame_idx' in frame_sync_info2:
        frame_sync_info2.pop('frame_idx')
    json_string = json.dumps(frame_sync_info2, sort_keys=True)
    hash_value = hashlib.md5(json_string.encode()).hexdigest()
    uuid = uuid5(UUID(int=0), hash_value)
    return uuid


def get_timestamp(frame_sync_info):
    if 'camera_front' in frame_sync_info:
        view_name = 'camera_front'
    elif 'fisheye_front' in frame_sync_info:
        view_name = 'fisheye_front'
    elif 'camera_front_left' in frame_sync_info:
        view_name = 'camera_front_left'
    else:
        view_name = None
        for k in frame_sync_info:
            if 'camera' in k or 'fisheye' in k:
                view_name = k
                break
        if view_name is None:
            raise ValueError('no valid view_name in frame_sync_info')

    timestamp = frame_sync_info[view_name]
    return timestamp


def get_occlusion_category(raw_anno, camera_view_names):
    category_mapping_to_id = {
        'full_visible': 0,
        'occluded': 1,
        'heavily_occluded': 2,
        'invisible': 3,
        'unknown': 4,
    }
    occlusion_list = []
    for camera_view_name in camera_view_names:
        camera_info = raw_anno['camera_info'][camera_view_name]
        if isinstance(camera_info, dict):
            if 'occlusion' in camera_info:
                occlusion_list.append(category_mapping_to_id.get(camera_info['occlusion']))
    if len(occlusion_list) > 0:
        return min(occlusion_list)
    return -1


def cal_view_angle(yaw, x, y):
    view_angle = np.arctan2(y, x)
    view_angle = yaw - view_angle
    view_angle = (view_angle + np.pi) % (2 * np.pi) - np.pi
    return view_angle


def load_map_labels(map_key, map_lmdb):
    target = {}
    label = map_lmdb.read(map_key).decode()
    label_dict = json.loads(label)
    for k, v in label_dict.items():
        if len(v) == 0 or len(v[0]) == 0:
            continue
        res = []
        for ins in label_dict[k]:
            if ins is None or 'pts' not in ins:
                continue
            res.append(ins)
        target[k] = res
    return target


class ObstacleReader:
    def __init__(self, obstacle_lmdb, map_lmdb, sod3d_lmdb, obstacle_extra_task, extra_args={}):
        self.obstacle_lmdb = obstacle_lmdb
        self.map_lmdb = map_lmdb
        self.sod3d_lmdb = sod3d_lmdb
        self.extra_args = extra_args
        if sod3d_lmdb is not None:
            self.sod3d_reader = Sod3dReader(sod3d_lmdb)
        else:
            self.sod3d_reader = None
        self.obstacle_extra_task = obstacle_extra_task

    def load(self, frames, camera_view_names):
        results = []
        for frame in frames:
            if frame.get('num_site_frames'):
                key = get_key(frame)
            else:
                ts = frame['camera_front']
                pack_dir = frame['pack_dir']
                site_id = '_'.join(pack_dir.split('/'))
                key = f'{site_id}_{ts}'
            obj = self.load_per_frame(key, camera_view_names)
            for extra_task_name, extra_task_config in self.obstacle_extra_task.items():
                if extra_task_config['from_file'] == 'map' and self.map_lmdb is not None:
                    obj += self.load_extra_per_frame(frame, extra_task_name)
                if extra_task_config['from_file'] == 'sod3d' and self.sod3d_reader is not None:
                    obj += self.sod3d_reader.load_per_frame(key)

            results.append({'obstacle_label': obj})

        obstacle_valid = 0
        for idx, (key, extra_task_config) in enumerate(self.obstacle_extra_task.items()):
            if eval(f"self.{extra_task_config['from_file']}_lmdb") is None or self.extra_args.get(f'ignore_{key}',
                                                                                                  False):
                obstacle_valid += 2 ** idx
        if obstacle_valid == 0:
            obstacle_valids = [1] * len(frames)
        else:
            obstacle_valids = [-obstacle_valid] * len(frames)
        return results, obstacle_valids

    def load_per_frame(self, data_key, camera_view_names):
        data = self.obstacle_lmdb.read(data_key).decode()
        data = json.loads(data)
        # wlh单位都是m，score是gt生成的置信度
        # vx,vy,vz是旋转到vcs下的绝对速度
        # ignore=1表示被mask
        label_keys = ['track_id', 'classification', 'Y', 'X', 'W', 'L', 'cos_yaw', 'sin_yaw', 'Z', 'H', 'score',
                      'ignore', 'vx', 'vy', 'vz', 'camera_info']
        if len(data) > 0 and len(data[0]) >= 17:
            label_keys.insert(12, 'motion_state')
            if len(data[0]) >= 18:
                label_keys.insert(13, 'dead_alive_state')
            if len(data[0]) >= 19:
                label_keys.insert(14, 'door_state')
            if len(data[0]) == 22:
                label_keys.insert(15, 'emergency_vehicle')
                label_keys.insert(16, 'vcs2world')
                label_keys.insert(17, 'timestamp')

        static_dict = {'dynamic': 0, 'static': 1}
        annos = []
        for obs in data:
            raw_anno = {}
            processed_anno = {}
            for i in range(len(label_keys)):
                raw_anno[label_keys[i]] = obs[i]

            processed_anno['score'] = raw_anno['score']
            ignore = True
            for camera_view_name in camera_view_names:
                camera_info = raw_anno['camera_info'][camera_view_name]
                if isinstance(camera_info, dict):
                    if not camera_info['ignore']:
                        assert len(camera_info) > 1
                        ignore = False
                        break
                    else:
                        assert len(camera_info) == 1
                else:
                    assert raw_anno['camera_info'][camera_view_name] == 0

            processed_anno['ignore'] = ignore
            processed_anno['occlusion'] = get_occlusion_category(raw_anno, camera_view_names)
            processed_anno['track_id'] = int(raw_anno['track_id'])
            processed_anno['category'] = OBSTACLE_CATEGORY_MAPPING.get(int(raw_anno['classification']), 'Other')
            processed_anno['dimension'] = [raw_anno['H'], raw_anno['W'], raw_anno['L']]
            processed_anno['yaw'] = np.arctan2(raw_anno['sin_yaw'], raw_anno['cos_yaw'])
            processed_anno['view_angle'] = cal_view_angle(processed_anno['yaw'], raw_anno['X'], raw_anno['Y'])
            processed_anno['location'] = [raw_anno['X'], raw_anno['Y'], raw_anno['Z']]
            processed_anno['velocity'] = [raw_anno['vx'], raw_anno['vy']]
            processed_anno['static'] = static_dict.get(raw_anno.get('motion_state'), -1)
            processed_anno['valid_yaw'] = True
            processed_anno['timestamp'] = data_key
            annos.append(processed_anno)
        return annos

    def load_extra_per_frame(self, cur_frame, extra_task_name):
        if cur_frame.get('num_site_frames'):
            key = get_key(cur_frame)
        else:
            key = cur_frame['camera_front']
        anno = load_map_labels(key, self.map_lmdb)
        objs = []
        for name in anno:
            for obj in anno[name]:
                obj_dict = {}
                if 'ignore' not in obj:
                    obj['ignore'] = False

                if extra_task_name == 'column':
                    if name == 'cement_column':
                        self.fill_extra_attr("Column", obj_dict, obj, cur_frame, 3.0, 1.5, True)
                    else:
                        continue

                if extra_task_name == 'cone':
                    if name == "trafficbollard":
                        self.fill_extra_attr("TrafficBollard", obj_dict, obj, cur_frame, 0.8, 0.4)
                    elif name == "trafficcone":
                        self.fill_extra_attr("TrafficCone", obj_dict, obj, cur_frame, 0.8, 0.4)
                    elif name == "aframesign":
                        self.fill_extra_attr("AFrameSign", obj_dict, obj, cur_frame, 0.8, 0.4)
                    elif name == "crashbarrel":
                        self.fill_extra_attr("CrashBarrel", obj_dict, obj, cur_frame, 1.0, 0.6)
                    elif name == "warningtriangle":
                        self.fill_extra_attr("WarningTriangle", obj_dict, obj, cur_frame, 0.5, 0.3)
                    else:
                        continue

                if obj_dict['ignore']:
                    continue
                if abs(obj_dict['location'][0]) > 50:
                    continue
                obj_dict['occlusion'] = -1
                obj_dict['static'] = -1
                obj_dict['view_angle'] = cal_view_angle(obj_dict['yaw'],
                                                        obj_dict['location'][0],
                                                        obj_dict['location'][1])
                objs.append(obj_dict)
        return objs

    @staticmethod
    def fill_extra_attr(class_name, obj_dict, obj, cur_frame, H, Z, need_cal_yaw=False):
        pts_np = np.array(obj['pts'])
        obj_dict['pts'] = pts_np
        obj_dict['category'] = class_name
        obj_dict['ignore'] = obj['ignore']
        obj_dict['score'] = 0.9
        obj_dict['track_id'] = -999
        X = (pts_np[:, 0].max() + pts_np[:, 0].min()) / 2
        Y = (pts_np[:, 1].max() + pts_np[:, 1].min()) / 2
        W = pts_np[:, 1].max() - pts_np[:, 1].min()
        L = pts_np[:, 0].max() - pts_np[:, 0].min()
        obj_dict['location'] = [X, Y, Z]
        obj_dict['velocity'] = [0, 0]
        obj_dict['timestamp'] = cur_frame["camera_front"]

        if need_cal_yaw:
            edge1 = pts_np[1][:2] - pts_np[0][:2]
            edge2 = pts_np[2][:2] - pts_np[1][:2]
            l1 = np.linalg.norm(edge1)
            l2 = np.linalg.norm(edge2)
            if l1 >= l2:
                main_edge = edge1
                L = l1
                W = l2
            else:
                main_edge = edge2
                L = l2
                W = l1
            yaw = np.arctan2(main_edge[1], main_edge[0])
            obj_dict['valid_yaw'] = True
        else:
            yaw = 0
            obj_dict['valid_yaw'] = False

        obj_dict['dimension'] = [H, W, L]
        obj_dict['yaw'] = yaw


class MapReader:
    def __init__(self, map_lmdb):
        self.map_lmdb = map_lmdb

    def load(self, frames):
        results = [{'map_label': self.load_per_frame(frame)} for frame in frames]
        if self.map_lmdb is not None:
            map_valids = [1] * len(frames)
        else:
            map_valids = [0] * len(frames)
        return results, map_valids

    def load_per_frame(self, cur_frame):
        if self.map_lmdb is None:
            return []
        if cur_frame.get('num_site_frames'):
            key = get_key(cur_frame)
        else:
            key = cur_frame['camera_front']
        anno = load_map_labels(key, self.map_lmdb)
        objs = []
        obj_info_template = {'category': 'unknown', 'type': 'unknown', 'pts': None, 'color': 'unknown',
                             'yaw': 0.0, 'wide': 0.0, 'curve_status': 'unknown', 'func': 'unknown', 'flag': 'unknown',
                             'occ': 'N', 'enable': 'N', 'rod': 'N', 'rod_pt': np.full((2, 2), np.inf, dtype=np.float32),
                             'lock': 'N', 'lock_pt': np.full(2, np.inf, dtype=np.float32), 'lock_open': 'N'}
        for name in anno:
            for obj in anno[name]:
                if name == 'solid_lanes':
                    cur_obj_info = {
                        'category': 'lane',
                        'type': obj['lane_type'],
                        'color': obj['lane_color'],
                        'func': obj['lane_properties'],
                        'wide': obj.get('lane_width', 'unknown'),
                        'flag': obj.get('lane_flag', 'unknown'),
                        'lane_old': obj.get('lane_old', 'unknown')
                    }
                elif name == 'roadedges':
                    cur_obj_info = {
                        'category': 'roadedge',
                        'type': obj['curb_category'],
                        'curve_status': obj.get('curb_status', 'unknown')
                    }
                elif name == 'crosswalks':
                    cur_obj_info = {
                        'category': 'crosswalk',
                    }
                elif name == 'stoplines':
                    cur_obj_info = {
                        'category': 'stopline',
                    }
                elif name == 'arrows':
                    pt_0 = obj['pts'][0]
                    pt_1 = obj['pts'][1]
                    yaw = np.arctan2(pt_1[1] - pt_0[1], pt_1[0] - pt_0[0])
                    cur_obj_info = {
                        'category': 'arrow',
                        'type': obj['type'],
                        'yaw': yaw
                    }
                elif name == 'crosspoints':
                    cur_obj_info = {
                        'category': 'crosspoint',
                        'type': obj['crosspoint_category']
                    }
                elif name == 'diversion':
                    cur_obj_info = {
                        'category': 'diversion',
                    }
                elif name == 'speedbumps':
                    cur_obj_info = {
                        'category': 'speedbump',
                    }
                elif name == 'slots':
                    if 'ignore' in obj['attrs']:
                        if obj['attrs']['ignore'] == 'Y':
                            continue
                    elif obj['attrs']['reliable'] == 'False':
                        continue
                    pts = np.array(obj["pts"], get_np_float())[..., :2]
                    vector = pts[2] + pts[3] - pts[1] - pts[0]
                    yaw = np.arctan2(vector[1], vector[0])
                    cur_obj_info = {
                        'category': 'slot',
                        'type': obj['attrs']['Slot_type'],
                        'occ': obj['attrs']['Occupancy'],
                        'enable': obj['attrs']['Enable'],
                        'yaw': yaw
                    }
                elif name == 'parking_rods':
                    if 'ignore' in obj['attrs']:
                        if obj['attrs']['ignore'] == 'Y':
                            continue
                    elif obj['attrs']['reliable'] == 'False':
                        continue
                    cur_obj_info = {
                        'category': 'rod',
                    }
                elif name == 'noparking_lines':
                    cur_obj_info = {
                        'category': 'noparking',
                    }
                elif name == 'parking_lock':
                    cur_obj_info = {
                        'category': 'lock',
                    }
                    if obj['type'] == 'Open':
                        type = 'Y'
                    elif obj['type'] == 'Close':
                        type = 'N'
                    else:
                        raise ValueError(f'Unknown parking lock type: {obj["type"]}')
                    cur_obj_info['type'] = type
                else:
                    continue
                # label format: [vcs_x,vcs_y,vcs_z]
                pts = np.array(obj['pts'], get_np_float())[..., :2]
                if pts.ndim == 1:
                    pts = pts[None]
                cur_obj_info['pts'] = pts
                objs.append({**obj_info_template, **cur_obj_info})
        return objs


class FreespaceReader:
    def __init__(self, freespace_lmdb):
        self.freespace_lmdb = freespace_lmdb

    def load(self, frames):
        results = []
        for frame in frames:
            if frame.get('num_site_frames'):
                key = get_key(frame)
            else:
                freespace_key = 'bev_freespace' if 'bev_freespace' in frame else 'camera_front'
                key = os.path.join(frame['pack_dir'], frame[freespace_key] + '.png')
            freespace_img_np = self.freespace_lmdb.read(key)
            freespace_gt = Image.fromarray(freespace_img_np).convert('RGB')
            freespace_gt_dict = {'gt_bev_freespace': freespace_gt}
            results.append({'freespace_label': freespace_gt_dict})
        return results


class RadarReader:
    def __init__(self, dataset_info, radar_view_names):
        radar_lmdb_dict = {}
        if "radar_lmdb_path" in dataset_info:
            radar_lmdb_path = {p.split("/")[-1]: p for p in dataset_info["radar_lmdb_path"]}
            for radar_view in radar_view_names:
                radar_lmdb_dict[radar_view] = LmdbReadList(
                    uris=radar_lmdb_path[radar_view],
                    file_type="gt"
                )
        else:
            rank_zero_info(
                f"{dataset_info['sync_file_lmdb']} radar_lmdb_path not found in dataset_info, using EmptyRadarReader")
            radar_lmdb_dict = {radar_view: EmptyRadarReader() for radar_view in radar_view_names}
        self.radar_lmdb_dict = radar_lmdb_dict

    def load(self, frames):
        result = []
        for frame in frames:
            ts = frame["camera_front"]
            radar_result = {}
            for k, v in self.radar_lmdb_dict.items():
                radar_result[k] = json.loads(v.read(ts))
            result.append(radar_result)
        return result


class MapPriorReader:
    def __init__(self, map_prior_lmdb):
        self.map_prior_lmdb = map_prior_lmdb

    def load(self, frames):
        results = [{'map_prior_label': self.load_per_frame(frame)} for frame in frames]
        return results

    def load_per_frame(self, cur_frame):
        if self.map_prior_lmdb is None:
            return []
        if cur_frame.get('num_site_frames'):
            key = get_key(cur_frame)
        else:
            key = cur_frame['camera_front']
        anno = self.read_map_prior(key)
        objs = []
        if anno is None:
            return objs
        obj_info_template = {'category': 'unknown', 'type': 'unknown', 'pts': None, 'color': 'unknown',
                             'yaw': 0.0, 'wide': 0.0, 'curve_status': 'unknown', 'func': 'unknown', 'flag': 'unknown',
                             'occ': 'N', 'enable': 'N', 'rod': 'N', 'rod_pt': np.full((2, 2), np.inf, dtype=np.float32),
                             'lock': 'N', 'lock_pt': np.full((2), np.inf, dtype=np.float32), 'lock_open': 'N',
                             'lane_old': 'N'}
        objects = anno.get('objects', {}).get('objects', [])
        lines = anno.get('lines', {}).get('lines', [])
        for data in lines:
            type_id = data.get('type', -1)
            ori_category = map_prior_line_type_dict[type_id]['english']
            if ori_category in map_prior_roadedge_list:
                sub_category = map_prior_roadedge_subtype.get(ori_category, 'other')
                cur_obj_info = {
                    'category': 'roadedge',
                    'type': sub_category,
                    'curve_status': 'unknown'
                }
            elif ori_category in ['LineType_Center']:
                continue
            else:
                sub_category = map_prior_line_subtype_projection.get(ori_category, 'other')
                cur_obj_info = {
                    'category': 'lane',
                    'type': sub_category,
                    'color': 'unknown',
                    'func': 'unknown',
                    'wide': 'unknown',
                    'flag': 'unknown',
                    'lane_old': 'unknown',
                }

            if 'lines3d' in data:
                points = data['lines3d'][0]
                color = points.get('color', -1)
                gt_color = map_prior_gt_color_dict[color]
                pts = []
                for point in points['points']:
                    pts.append([point['x'], point['y']])
                pts = np.array(pts, get_np_float())[..., :2]
                if pts.ndim == 1:
                    pts = pts[None]
                cur_obj_info['pts'] = pts
                cur_obj_info['color'] = gt_color
                objs.append({**obj_info_template, **cur_obj_info})

        for data in objects:
            border = data['border']
            if data['type'] in map_prior_category_dict:
                name = map_prior_category_dict[data['type']]
            else:
                name = 'unknown'
            if name in ['CrossWalk', 'LaneMarking', 'StopLine', 'SpeedBump', 'Zone']:
                sub_type = "unknown"
                if name in map_prior_map_key_word_projection:
                    category = map_prior_map_key_word_projection[name]
                else:
                    category = 'unknown'
                if name == 'LaneMarking':
                    sub_type_idx = data.get('subType', -1)
                    if sub_type_idx in map_prior_lane_marking_type_dict:
                        sub_type = map_prior_lane_marking_type_dict[sub_type_idx]['project']
                pts = []
                if sub_type == 'none':
                    continue
                for point in border['points']:
                    pts.append([point['x'], point['y']])

                cur_obj_info = {'category': category, 'pts': np.array(pts, dtype=np.float32)[..., :2], 'type': sub_type}
                objs.append({**obj_info_template, **cur_obj_info})
        return objs

    def read_map_prior(self, map_prior_key, data_key='physicalLayer'):
        label = self.map_prior_lmdb.read(map_prior_key)
        if label is None:
            return None
        label_dict = json.loads(label.decode())[data_key]
        return label_dict

class OdoReader:
    def __init__(self, dataset_info):
        odo_lmdb_path = dataset_info.get('odo_lmdb_path')
        assert odo_lmdb_path is not None, "odo_lmdb_path not found in dataset_info"
        self.odo_lmdb = LmdbReadList(odo_lmdb_path, file_type='gt')

    def load(self, frames):
        results = []
        for frame in frames:
            if frame.get('num_site_frames'):
                key = get_key(frame)
            else:
                key = frame['camera_front']
            label = self.odo_lmdb.read(key).decode()
            label_dict = json.loads(label)
            results.append(label_dict)
        return results

class Sod3dReader:
    def __init__(self, sod3d_lmdb):
        self.sod3d_lmdb = sod3d_lmdb

    def load(self, frames):
        results = []
        for frame in frames:
            if frame.get('num_site_frames'):
                key = get_key(frame)
            else:
                ts = frame['camera_front']
                pack_dir = frame['pack_dir']
                site_id = '_'.join(pack_dir.split('/'))
                key = f'{site_id}_{ts}'
            obj = self.load_per_frame(key)
            results.append({'sod3d_label': obj})

        return results

    def load_per_frame(self, data_key):
        data = self.sod3d_lmdb.read(data_key).decode()
        data = json.loads(data)
        label_keys = ['track_id', 'classification', 'Y', 'X', 'W', 'L', 'cos_yaw', 'sin_yaw', 'Z', 'H', 'score',
                      'ignore', 'vx', 'vy', 'vz', 'camera_info']
        if len(data) > 0 and len(data[0]) == 17:
            label_keys.insert(12, 'motion_state')
        annos = []
        for obs in data:
            raw_anno = {}
            processed_anno = {}
            for i in range(len(label_keys)):
                raw_anno[label_keys[i]] = obs[i]
            processed_anno['score'] = raw_anno['score']
            # ignore is meaningless for sod3d
            processed_anno['ignore'] = False
            processed_anno['occlusion'] = -1
            processed_anno['track_id'] = -999
            processed_anno['category'] = SOD3D_CATEGORY_MAPPING[int(raw_anno['classification'])]
            processed_anno['dimension'] = [raw_anno['H'], raw_anno['W'], raw_anno['L']]
            processed_anno['yaw'] = np.arctan2(raw_anno['sin_yaw'], raw_anno['cos_yaw'])
            processed_anno['view_angle'] = cal_view_angle(processed_anno['yaw'], raw_anno['X'], raw_anno['Y'])
            processed_anno['location'] = [raw_anno['X'], raw_anno['Y'], raw_anno['Z']]
            processed_anno['velocity'] = [0, 0]
            processed_anno['static'] = -1
            processed_anno['valid_yaw'] = False
            processed_anno['timestamp'] = data_key
            processed_anno['pts'] = np.array([[raw_anno['X'], raw_anno['Y']]])
            if raw_anno['X'] < -50 or raw_anno['X'] > 70 or raw_anno['Y'] < -50 or raw_anno['Y'] > 50:
                continue
            annos.append(processed_anno)
        return annos


class TrajectoryReader:
    def __init__(self, dataset_info):
        obstacle_lmdb_path = dataset_info.get('obstacle_lmdb_path')
        assert obstacle_lmdb_path is not None
        obstacle_lmdb = LmdbReadList(obstacle_lmdb_path, file_type='gt')
        self.obstacle_lmdb = obstacle_lmdb

    def load(self, frames):
        results = []
        for frame in frames:
            if frame.get('num_site_frames'):
                key = get_key(frame)
            else:
                ts = frame['camera_front']
                pack_dir = frame['pack_dir']
                site_id = '_'.join(pack_dir.split('/'))
                key = f'{site_id}_{ts}'
            obj = self.load_per_frame(key)
            results.append({'obstacle_label': obj})
        return results

    def load_per_frame(self, data_key):
        data = self.obstacle_lmdb.read(data_key).decode()
        data = json.loads(data)
        # wlh单位都是m，score是gt生成的置信度
        # vx,vy,vz是旋转到vcs下的绝对速度
        # ignore=1表示被mask
        label_keys = ['track_id', 'classification', 'Y', 'X', 'W', 'L', 'cos_yaw', 'sin_yaw', 'Z', 'H', 'score',
                      'ignore', 'vx', 'vy', 'vz', 'camera_info']
        if len(data) > 0 and len(data[0]) >= 17:
            label_keys.insert(12, 'motion_state')
            if len(data[0]) >= 18:
                label_keys.insert(13, 'dead_alive_state')
            if len(data[0]) >= 19:
                label_keys.insert(14, 'door_state')
            if len(data[0]) == 22:
                label_keys.insert(15, 'emergency_vehicle')
                label_keys.insert(16, 'vcs2world')
                label_keys.insert(17, 'timestamp')

        annos = []
        for obs in data:
            raw_anno = {}
            processed_anno = {}
            for i in range(len(label_keys)):
                raw_anno[label_keys[i]] = obs[i]

            processed_anno['track_id'] = int(raw_anno['track_id'])
            processed_anno['location'] = [raw_anno['X'], raw_anno['Y'], raw_anno['Z']]
            processed_anno['yaw'] = np.arctan2(raw_anno['sin_yaw'], raw_anno['cos_yaw'])
            processed_anno['speed'] = np.sqrt(raw_anno['vx'] ** 2 + raw_anno['vy'] ** 2)
            annos.append(processed_anno)
        return annos


class INSNAVIReader(object):
    def __init__(self, dataset_info, use_navi_resample=False):
        self.use_navi_resample = use_navi_resample
        if self.use_navi_resample:
            navi_lmdb_key = "navigation2_lmdb_path"
        else:
            navi_lmdb_key = "navigation_lmdb_path"
        navi_lmdb_path = dataset_info.get(navi_lmdb_key)
        if navi_lmdb_path is not None:
            self.navi_lmdb = LmdbReadList(navi_lmdb_path, file_type='navi')
        else:
            self.navi_lmdb = None
        if self.use_navi_resample:
            if 'pnp_label_lmdb_path' not in dataset_info:
                self.pnp_label_lmdb = None
            else:
                pnp_label_lmdb_path = dataset_info.get("pnp_label_lmdb_path")
                if pnp_label_lmdb_path is not None:
                    self.pnp_label_lmdb = LmdbReadList(pnp_label_lmdb_path, file_type='pnp_label')
                else:
                    self.pnp_label_lmdb = None

    def load(self, frames):
        results = []
        for frame in frames:
            if frame.get('num_site_frames'):
                key = get_key(frame)
            else:
                key = frame['camera_front']
            label_dict = {'invalid': 0}
            if self.navi_lmdb is not None:
                label = self.navi_lmdb.read(key)
                if label is not None:
                    label  = label.decode()
                    if label is not None and label != '' and label != 'null':
                        label = json.loads(label)
                        if label is not None:
                            label_dict = label

            if self.use_navi_resample:
                if self.pnp_label_lmdb is None:
                    navi_check_code = 1
                    valid_navi_in_future = 0
                    valid_guideline = 0
                    valid = 0
                else:
                    if frame.get('num_site_frames'):
                        key = get_key(frame)
                    else:
                        key = frame['camera_front']
                    try:
                        pnp_label = self.pnp_label_lmdb.read(key)
                        pnp_label = pnp_label.decode()
                        pnp_label = json.loads(pnp_label)
                        # 0 表示有效， 其他数字表示异常情况的编码
                        navi_check_code = pnp_label['quality_check']['NaviChecker'][0]
                        valid_navi_in_future = pnp_label['valid_navi_in_future']
                        valid_guideline = pnp_label['valid_guideline']
                        valid = pnp_label['valid']
                    except:
                        navi_check_code = 1
                        valid_navi_in_future = 0
                        valid_guideline = 0
                        valid = 0

                label_dict.update({"navi_check_code" : navi_check_code})
                # 一个整数，表示后面连续几帧有效，包含当前帧
                label_dict.update({"valid_navi_in_future" : valid_navi_in_future})
                label_dict.update({"valid_guideline" : valid_guideline})
                label_dict.update({"valid" : valid})
            results.append(label_dict)
        return results


def parse_map_prior(anno):
    objs = []
    if anno is None:
        return objs
    obj_info_template = {'category': 'unknown', 'type': 'unknown', 'pts': None, 'color': 'unknown',
                         'yaw': 0.0, 'wide': 0.0, 'curve_status': 'unknown', 'func': 'unknown', 'flag': 'unknown',
                         'occ': 'N', 'enable': 'N', 'rod': 'N', 'rod_pt': np.full((2, 2), np.inf, dtype=np.float32),
                         'lock': 'N', 'lock_pt': np.full((2), np.inf, dtype=np.float32), 'lock_open': 'N',
                         'lane_old': 'N'}
    objects = anno.get('objects', {}).get('objects', [])
    lines = anno.get('lines', {}).get('lines', [])
    for data in lines:
        type_id = data.get('type', -1)
        ori_category = map_prior_line_type_dict[type_id]['english']
        if ori_category in map_prior_roadedge_list:
            sub_category = map_prior_roadedge_subtype.get(ori_category, 'other')
            cur_obj_info = {
                'category': 'roadedge',
                'type': sub_category,
                'curve_status': 'unknown'
            }
        elif ori_category in ['LineType_Center']:
            continue
        else:
            sub_category = map_prior_line_subtype_projection.get(ori_category, 'other')
            cur_obj_info = {
                'category': 'lane',
                'type': sub_category,
                'color': 'unknown',
                'func': 'unknown',
                'wide': 'unknown',
                'flag': 'unknown',
                'lane_old': 'unknown',
            }

        if 'lines_3d' in data:
            points = data['lines_3d'][0]
            color = points.get('color', -1)
            gt_color = map_prior_gt_color_dict[color]
            pts = []
            for point in points['points']:
                pts.append([point['x'], point['y']])
            pts = np.array(pts, get_np_float())[..., :2]
            if pts.ndim == 1:
                pts = pts[None]
            cur_obj_info['pts'] = pts
            cur_obj_info['color'] = gt_color
            objs.append({**obj_info_template, **cur_obj_info})

    for data in objects:
        border = data['border']
        if data['type'] in map_prior_category_dict:
            name = map_prior_category_dict[data['type']]
        else:
            name = 'unknown'
        if name in ['CrossWalk', 'LaneMarking', 'StopLine', 'SpeedBump', 'Zone']:
            sub_type = "unknown"
            if name in map_prior_map_key_word_projection:
                category = map_prior_map_key_word_projection[name]
            else:
                category = 'unknown'
            if name == 'LaneMarking':
                sub_type_idx = data.get('subType', -1)
                if sub_type_idx in map_prior_lane_marking_type_dict:
                    sub_type = map_prior_lane_marking_type_dict[sub_type_idx]['project']
            pts = []
            if sub_type == 'none':
                continue
            for point in border['points']:
                pts.append([point['x'], point['y']])

            cur_obj_info = {'category': category, 'pts': np.array(pts, dtype=np.float32)[..., :2], 'type': sub_type}
            objs.append({**obj_info_template, **cur_obj_info})

    return objs


class LogicReader:
    def __init__(self, dataset_info):
        logic_lmdb_path = dataset_info.get('reference_line_lmdb_path')
        assert logic_lmdb_path is not None
        logic_lmdb = LmdbReadList(logic_lmdb_path, file_type='gt')
        self.logic_lmdb = logic_lmdb

    def load(self, frames):
        logic_labels, valids = [], []
        for frame in frames:
            logic_label, valid = self.load_per_frame(frame)
            logic_labels.append({'logic_label': logic_label})
            valids.append(valid)
        return logic_labels, valids


    def load_per_frame(self, cur_frame):
        valid = False
        if self.logic_lmdb is None:
            return {}, valid
        if cur_frame.get('num_site_frames'):
            key = get_key(cur_frame)
        else:
            key = cur_frame['camera_front']
        anno = self.read_logic(key)
        logic_objs = []
        if anno is None:
            return {}, valid
        obj_info_template = {'pts': None, 'pose_origin': None, 'gen_type': None,
                             'scen': None, 'target_category': None}
        assert len(anno['pre_reference_line']) <= 1
        if len(anno['pre_reference_line']) == 0:
            gen_type = None
            scen = None
            target_category = None
            pts = None
            pose_origin = None
            guide_line_tag = None
        else:
            obj = anno['pre_reference_line'][0]
            gen_type = obj['gen_type']
            scen = obj['scen']
            target_category = obj['target_category']
            pts = np.array(obj['pts'], get_np_float())[..., :2]
            pose_origin = np.array(obj["pose_origin"])
            guide_line_tag = obj['guide_line_tag']
        cur_obj_info = {
            'gen_type': gen_type,
            'scen': scen,
            'target_category': target_category,
            'pts': pts,
            'pose_origin': pose_origin,
            'guide_line_tag': guide_line_tag
        }
        logic_objs.append({**obj_info_template, **cur_obj_info})

        valid = True
        return logic_objs, valid

    def read_logic(self, logic_key):
        label = self.logic_lmdb.read(logic_key)
        if label is None:
            return None
        label_dict = json.loads(label.decode())
        return label_dict
