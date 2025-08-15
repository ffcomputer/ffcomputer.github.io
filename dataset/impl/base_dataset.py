import copy
import os
import hashlib
import random
from uuid import UUID, uuid5
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from util.misc import as_list
from dataset.util.auto3dv import EgoPoseReader
from dataset.util.lmdb_wrapper import ImgLmdbDataset
from dataset.util.lmdb_wrapper import LmdbReadList
from dataset.util.calibration import Calibration
from dataset.util.load_util import get_frame_uuid
from dataset.util.load_util import get_timestamp
from dataset.util.load_util import get_key
from dataset.util.load_util import ObstacleReader
from dataset.util.load_util import MapReader
from dataset.util.load_util import FreespaceReader
from dataset.util.load_util import RadarReader
from dataset.util.load_util import MapPriorReader


class BaseDataset(Dataset):
    def __init__(
            self,
            camera_view_names,
            radar_view_names,
            per_view_shape,
            img_load_size,
            dataset_info,
            transforms,
            preprocessors,
            sync_info,
            random_camera_setting
    ):
        super().__init__()

        self.camera_view_names = camera_view_names
        self.radar_view_names = radar_view_names
        assert len(img_load_size) == len(camera_view_names)
        assert camera_view_names == list(per_view_shape.keys())
        self.per_view_shape = list(per_view_shape.values())
        self.dataset_info = dataset_info
        self.transforms = transforms
        self.preprocessors = preprocessors
        self.sync_info = sync_info
        self.random_camera_setting = random_camera_setting
        self.all_camera_view_names = self.camera_view_names
        self.camera_remap = {}
        if self.random_camera_setting:
            filtered_camera_view_names = []
            extra_camera_view_names = []
            for camera_view_name in self.camera_view_names:
                if camera_view_name in self.random_camera_setting:
                    replace_setting = self.random_camera_setting[camera_view_name]
                    extra_camera_view_names.extend(replace_setting.keys())
                    for key in replace_setting:
                        if key != camera_view_name:
                            self.camera_remap[key] = camera_view_name
                else:
                    filtered_camera_view_names.append(camera_view_name)
            self.all_camera_view_names = filtered_camera_view_names + extra_camera_view_names

        self.merge_image_lmdb_path_list = as_list(dataset_info.get('merge_image_lmdb_path'))

        self.calib = Calibration(
            calib_path=dataset_info.get('calib_path'),
        )
        self.ego_pose_reader = EgoPoseReader(dataset_info.get('ego_pose_lmdb_path'))
        self.image_reader = {}

        # init map
        if self.need_load_map:
            self.map_lmdb_path = dataset_info.get('map_lmdb_path')
            self.map_reader = None
        self.map_lmdb = None
        self.ignore_column = dataset_info.get('ignore_column', False)

        # init map prior
        if self.need_load_map_prior:
            self.map_prior_lmdb_path = dataset_info.get('drive_memo_lmdb')
            self.map_prior_reader = None

        # init sod3d
        self.sod3d_lmdb = None
        if self.need_load_sod3d:
            self.sod3d_lmdb_path = dataset_info.get('sod3d_lmdb_path')

        # init obstacle
        if self.need_load_obstacle:
            self.obstacle_lmdb_path = dataset_info.get('obstacle_lmdb_path')
            assert self.obstacle_lmdb_path is not None
            self.obstacle_reader = None

        # init freespace
        if self.need_load_freespace:
            assert 'freespace_auto_label_lmdb_path' in dataset_info
            freespace_lmdb_path = dataset_info.get('freespace_auto_label_lmdb_path')
            self.freespace_lmdb_path_list = as_list(freespace_lmdb_path)
            self.freespace_reader = None
            self.ignore_freespace = dataset_info.get('ignore_freespace', False)
            self.move_downwards_freespace = dataset_info.get('move_downwards_freespace', False)

        # init radar
        if self.need_load_radar:
            self.radar_reader = RadarReader(dataset_info, radar_view_names)

    @property
    def cur_camera_view_names(self):
        if self.random_camera_setting:
            cur_camera_view_names = copy.deepcopy(self.camera_view_names)
            for i, camera_view_name in enumerate(self.camera_view_names):
                if camera_view_name in self.random_camera_setting:
                    names = list(self.random_camera_setting[camera_view_name].keys())
                    probabilities = list(self.random_camera_setting[camera_view_name].values())
                    selected_camera_view_name = random.choices(names, weights=probabilities)[0]
                    cur_camera_view_names[i] = selected_camera_view_name
        else:
            cur_camera_view_names = self.camera_view_names
        return cur_camera_view_names

    def init_reader(self):
        if len(self.image_reader) == 0:
            for camera_view_name in self.all_camera_view_names:
                cur_view_lmdb_path_list = []
                for cur_lmdb_path in self.merge_image_lmdb_path_list:
                    if cur_lmdb_path.split('/')[-1] == camera_view_name or cur_lmdb_path.split('/')[-1] == f'{camera_view_name}_new':
                        cur_view_lmdb_path_list.append(cur_lmdb_path)
                self.image_reader[camera_view_name] = ImgLmdbDataset(cur_view_lmdb_path_list,
                                                                     file_type='image')

        if self.need_load_map and self.map_reader is None:
            if self.map_lmdb_path is not None:
                self.map_lmdb = LmdbReadList(self.map_lmdb_path, file_type='gt')
            self.map_reader = MapReader(self.map_lmdb)

        if self.need_load_map_prior and self.map_prior_reader is None:
            if self.map_prior_lmdb_path is not None:
                map_prior_lmdb = LmdbReadList(self.map_prior_lmdb_path, file_type='gt')
            else:
                map_prior_lmdb = None
            self.map_prior_reader = MapPriorReader(map_prior_lmdb)

        if self.need_load_sod3d and self.sod3d_lmdb is None:
            if self.sod3d_lmdb_path is not None:
                self.sod3d_lmdb = LmdbReadList(self.sod3d_lmdb_path, file_type='gt')

        if self.need_load_obstacle and self.obstacle_reader is None:
            obstacle_lmdb = LmdbReadList(self.obstacle_lmdb_path, file_type='gt')
            self.obstacle_reader = ObstacleReader(obstacle_lmdb, self.map_lmdb,
                                                  self.sod3d_lmdb,
                                                  self.obstacle_extra_task,
                                                  extra_args={'ignore_column': self.ignore_column})

        if self.need_load_freespace and self.freespace_reader is None:
            freespace_lmdb = ImgLmdbDataset(self.freespace_lmdb_path_list, rgb=False,
                                            file_type='image')
            self.freespace_reader = FreespaceReader(freespace_lmdb)

    @staticmethod
    def load_metadata(frames):
        info_list, uuid_list = [], []
        for frame in frames:
            frame_uuid = str(get_frame_uuid(frame))
            timestamp = get_timestamp(frame)
            uuid_list.append(frame_uuid)
            info_list.append({'frame_id': frame_uuid, 'timestamp': timestamp,
                              'pack_dir': frame['pack_dir']})
        uuid_string = ''.join(uuid for uuid in uuid_list)
        hash_value = hashlib.md5(uuid_string.encode()).hexdigest()
        clip_uuid = str(uuid5(UUID(int=0), hash_value))
        for info in info_list:
            info['clip_id'] = clip_uuid
        return info_list

    def load_pose(self, frames):
        return [self.ego_pose_reader.read_pose(frame['pack_dir'], frame['camera_front'], frame.get('num_site_frames')) for frame in frames]

    def load_img(self, frames, camera_view_names):
        pil_imgs = []
        for frame_sync_info in frames:
            imgs = []
            for view_name in camera_view_names:
                if 'num_site_frames' in frame_sync_info:
                    img_key = get_key(frame_sync_info, view_name)
                else:
                    img_key = os.path.join(frame_sync_info["pack_dir"], view_name, frame_sync_info[view_name]) + ".jpg"
                img_np = self.image_reader[view_name].read(img_key)
                img = Image.fromarray(img_np).convert("RGB")
                imgs.append(img)
            pil_imgs.append(imgs)
        return pil_imgs

    def get_data_info(self, data_dict):
        frames = data_dict['frames']
        cur_camera_view_names = self.cur_camera_view_names
        data_dict['pil_imgs'] = self.load_img(frames, cur_camera_view_names)
        calibration = self.calib.get_meta_info(cur_camera_view_names, self.per_view_shape, frames)
        data_dict['calibration'] = copy.deepcopy(calibration)
        data_dict['adjusted_calibration'] = copy.deepcopy(data_dict['calibration'])
        data_dict['camera_view_names'] = cur_camera_view_names
        data_dict['pose'] = self.load_pose(frames)
        data_dict['metadata'] = {'frame_metadata': self.load_metadata(frames)}

        # pack obstacle
        if self.need_load_obstacle:
            data_dict['obstacle_labels'], data_dict['obstacle_valids'] = self.obstacle_reader.load(frames,
                                                                                                   cur_camera_view_names)

        # pack map
        if self.need_load_map:
            data_dict['map_labels'], data_dict['map_valids'] = self.map_reader.load(frames)

        if self.need_load_map_prior:
            data_dict['map_prior_labels'] = self.map_prior_reader.load(frames)

        # pack freespace
        if self.need_load_freespace:
            data_dict['freespace_labels'] = self.freespace_reader.load(frames)
            data_dict['ignore_freespace'] = self.ignore_freespace
            data_dict['move_downwards_freespace'] = self.move_downwards_freespace

        # load radar
        if self.need_load_radar:
            data_dict["radar"] = self.radar_reader.load(frames)

        if self.camera_remap:
            data_dict = self.replace_camera_name(data_dict, self.camera_remap)

        return data_dict

    def replace_camera_name(self, data, name_dict):
        if isinstance(data, dict):
            new_dict = {}
            for key, value in data.items():
                new_key = name_dict.get(key, key) if isinstance(key, str) else key
                new_dict[new_key] = self.replace_camera_name(value, name_dict)
            return new_dict
        elif isinstance(data, list):
            return [self.replace_camera_name(d, name_dict) for d in data]
        elif isinstance(data, tuple):
            return tuple(self.replace_camera_name(d, name_dict) for d in data)
        elif isinstance(data, str):
            return name_dict.get(data, data)
        else:
            return data

    def adapt_target(self, data_dict):
        data_dict['label'] = {}
        data_dict['mask'] = {}
        data_dict['valid'] = {}

        for task_name in self.preprocessors:
            self.preprocessors[task_name].adapt_target(data_dict)

        for task_name in self.preprocessors:
            if task_name == 'map' and 'map_prior_labels' in data_dict:
                data_dict.pop('map_prior_labels')
            data_dict.pop(f'{task_name}_labels')

        if 'all_pose' in data_dict:
            data_dict.pop('all_pose')

        if 'all_frames' in data_dict:
            data_dict.pop('all_frames')

        if 'flow' in data_dict:
            data_dict.pop('flow')

        if 'prediction_labels' in data_dict:
            data_dict.pop('prediction_labels')

        if 'future_frames' in data_dict:
            data_dict.pop('future_frames')

        # support obstacle(with cone) single task
        if 'map' not in self.preprocessors and self.need_load_map:
            data_dict.pop('map_labels')

        return data_dict

    @property
    def need_load_obstacle(self):
        map_need_visibility = 'map' in self.preprocessors and self.preprocessors['map'].enable_visibility and \
                              'obstacle' in self.preprocessors['map'].method_visibility
        has_freespace = 'freespace' in self.preprocessors
        return 'obstacle' in self.preprocessors or map_need_visibility or has_freespace

    @property
    def need_load_map(self):
        obstacle_need_map = False
        if 'obstacle' in self.preprocessors:
            for _, extra_task_config in self.preprocessors['obstacle'].extra_task.items():
                if extra_task_config['from_file'] == 'map':
                    obstacle_need_map = True
                    break
        return 'map' in self.preprocessors or obstacle_need_map

    @property
    def need_load_freespace(self):
        obstacle_need_freespace = 'obstacle' in self.preprocessors and self.preprocessors['obstacle'].extra_task and \
                                  self.preprocessors['obstacle'].filter_static_obstacle_by_vismask
        map_need_freespace = 'map' in self.preprocessors and self.preprocessors['map'].enable_visibility and \
                             'vismask' in self.preprocessors['map'].method_visibility
        return 'freespace' in self.preprocessors or obstacle_need_freespace or map_need_freespace

    @property
    def obstacle_extra_task(self):
        if 'obstacle' in self.preprocessors:
            return self.preprocessors['obstacle'].extra_task
        else:
            return {}

    @property
    def need_load_sod3d(self):
        need_sod3d = False
        if 'obstacle' in self.preprocessors:
            for _, extra_task_config in self.preprocessors['obstacle'].extra_task.items():
                if extra_task_config['from_file'] == 'sod3d':
                    need_sod3d = True
                    break
        return need_sod3d

    @property
    def need_load_radar(self):
        return 'obstacle' in self.preprocessors and self.preprocessors['obstacle'].with_radar_prior

    @property
    def need_load_map_prior(self):
        return 'map' in self.preprocessors and self.preprocessors['map'].with_map_prior

