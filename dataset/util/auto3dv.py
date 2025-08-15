import json
import logging
import math
import os
import yaml
from typing import Optional, Sequence, Union
import numpy as np
from dataset.util.lmdb_wrapper import LmdbWrapper
from util.misc import as_list, find_index
from pytorch_lightning.utilities import rank_zero_info

logger = logging.getLogger(__name__)
BUCKET_ROOT = "/horizon-bucket"
HOMO_PAD_VALUE = 65535


def read_dataset_config_yaml(dataset_config):
    with open(dataset_config['data_yaml']) as f:
        data_info_yaml = yaml.safe_load(f)
    with open(dataset_config['version_yaml']) as f:
        data_version_yaml = yaml.safe_load(f)
    return data_info_yaml, data_version_yaml[dataset_config['data_version']]


def init_dataset_infos(data_info_yaml, data_version_yaml):
    dataset_infos = []
    for loc in data_version_yaml:  # BEIJING_7v
        for plate in data_version_yaml[loc]:  # BYD18
            for date in data_version_yaml[loc][plate]:  # BYD18_20221109
                dataset_info = data_info_yaml[loc][plate][date]
                dataset_info["sample_interval"] = data_version_yaml[loc][plate][date]["sample_interval"]
                dataset_infos.append(dataset_info)
    return dataset_infos


def init_sync_infos(dataset_infos, dataset_name, sync_file_lmdb_key='sync_file_lmdb'):
    sync_infos = []
    total_clips = 0
    for dataset_info in dataset_infos:
        sync_info = SyncInfo(
            dataset_info.get('root'),
            dataset_info.get('sync_file'),
            dataset_info.get(sync_file_lmdb_key),
            dataset_info.get('sample_interval')
        )
        num_clips = len(sync_info)
        total_clips += num_clips
        sync_infos.append(sync_info)
    rank_zero_info(f'********** [{dataset_name} dataset]: {total_clips} clips **********')
    return sync_infos


class SyncInfo(object):
    """
    A SyncInfo object desribes all sample`s sync info of a dataset.

    It can extract sync infomation from a text file or a lmdb file.
    The format of one sample`s sync infomation is explain in __getitem__ func.

    num_max_frames: 时序数据打包过程中，每个sync_info会打包一定数目的冗余帧数，在实际
        读取数据时，希望只使用特定数目的帧数。默认为None，不对数据进行额外处理。
    num_frames_per_iter: 时序数据长度往往较大，希望将每个sample的时序数据进行拆分，
        每个iter只输出特定数目的帧数，需要和num_max_frames配合使用。默认为None，
        不对数据进行额外处理。
        num_max_frames与num_frames_per_iter适用于端到端等时序任务训练：
        e.g.
            dataset 一个sample中SyncInfo的长度是12，dataset共有50个sample，
            sample_interval = 2，
            num_max_frames = 9，
            num_frames_per_iter = 3，
            此时SyncInfo的长度为 (9 / 3) * (50 / 2) = 75.
            SyncInfo[0]返回第一个iter，它包含了第一个sample中1-3帧的数据，
            SyncInfo[1]返回第二个iter，它包含了第一个sample中4-6帧的数据，
            SyncInfo[2]返回第三个iter，它包含了第一个sample中7-9帧的数据，
            SyncInfo[3]返回第四个iter，它包含了第三个sample中1-3帧的数据。
        默认情况下，num_max_frames和num_frames_per_iter都为None，适用于单帧数据格式的
        情况，此时不对数据进行额外处理。
        e.g.:
            sample_interval = 2，
            num_max_frames = None，
            num_frames_per_iter = None，
            SyncInfo[0]返回第一个iter，它包含了第一个sample的数据，
            SyncInfo[1]返回第二个iter，它包含了第三个sample的数据，
            SyncInfo[2]返回第三个iter，它包含了第五个sample的数据。
    """

    def __init__(
            self,
            root: str,
            sync_file: Optional[Sequence[str]] = None,
            sync_file_lmdb: Optional[Sequence[str]] = None,
            sample_interval: Union[int, Sequence[int]] = 1
    ):
        self.root = root
        assert (
                sync_file is not None or sync_file_lmdb is not None
        ), "please provede sync_file or sync_file_lmdb!"

        self.sync_file_lmdb = as_list(sync_file_lmdb)
        self.sync_file = as_list(sync_file)
        if isinstance(sample_interval, list):
            self.sample_interval = sample_interval
        else:
            self.sample_interval = [sample_interval] * len(self.sync_file_lmdb)

        self.num_samples = []
        self.resample_num_samples = []

        assert len(self.sample_interval) == len(self.sync_file_lmdb)
        self.lmdb = []
        for file in self.sync_file_lmdb:
            cur_lmdb = LmdbWrapper(file, file_type='sync_file')
            self.lmdb.append(cur_lmdb)
            self.num_samples.append(len(cur_lmdb))

        for num, interval in zip(self.num_samples, self.sample_interval):
            self.resample_num_samples.append(math.ceil(num / interval))

    def readlines(self, filename):
        """Read all the lines in a text file and return as a list."""
        with open(filename, "r") as f:
            lines = f.read().splitlines()
        return lines

    def __len__(self):
        return sum(self.resample_num_samples)

    def __getitem__(self, idx):
        # calculate true index before repeating.
        part_idx, offset = find_index(self.resample_num_samples, idx)
        # 如果self.split_num_per_sample 不为None，根据该值计算当时offset所在的
        # sample index 以及 split sample index。
        sample_split_index = None
        sample_info = self._getitem(
            part_idx, offset * self.sample_interval[part_idx]
        )
        return sample_info, sample_split_index

    def _getitem(self, part_index, offset):
        one_item = self.lmdb[part_index].read(offset).decode()
        cur_sample = json.loads(one_item)
        if "clip_det" in cur_sample:
            assert "clip_pred" in cur_sample
            skip_key = ['num_site_frames', 'valid', 'navigation_valid', 'frame_scene_tag']
            clip_det = cur_sample.pop("clip_det")
            clip_pred = cur_sample.pop("clip_pred")
            for key in clip_det:
                if key in skip_key:
                    continue
                cur_sample[key] = clip_det[key] + clip_pred[key]

        sync_infos = []
        pack_dir = cur_sample.pop("pack_dir")
        root = self.root
        if "root" in cur_sample:
            root = cur_sample.pop("root")
        if "GPS" in cur_sample:
            gps = cur_sample.pop("GPS")
        else:
            gps = None
        root = os.path.join(BUCKET_ROOT, as_list(root)[0])
        if 'camera_front' in cur_sample:
            key_id = 'camera_front'
        else:
            key_id = list(cur_sample.keys())[0]
        for i in range(len(cur_sample[key_id])):
            sync_info = {"pack_dir": pack_dir, "root": root}#"GPS": gps
            for key in cur_sample:
                if isinstance(cur_sample[key], (list, tuple)):
                    if i >= len(cur_sample[key]):
                        # logging.warning(f"{key} : {i} : {key_id}")
                        sync_info[key] = cur_sample[key][0]
                    else:
                        sync_info[key] = cur_sample[key][i]
                elif isinstance(cur_sample[key], (str, bool)):
                    sync_info[key] = cur_sample[key]
                elif isinstance(cur_sample[key], (int)):
                    sync_info[key] = cur_sample[key]
                else:
                    raise NotImplementedError(
                        f"SyncInfo cannot support type: \
                        {type(cur_sample[key])}..."
                    )
            sync_infos.append(sync_info)
        return sync_infos


class EgoPoseReader(object):
    def __init__(self, ego_pose_lmdb_path):
        assert ego_pose_lmdb_path is not None
        self.ego_pose_reader = LmdbWrapper(ego_pose_lmdb_path, file_type='ego_pose')

    def read_pose(self, pack_dir, timestamp, new_key=None):
        if new_key:
            site_id = pack_dir.split("/")[0]
            img_key = f'{site_id}_{timestamp}'
        else:
            img_key = os.path.join(pack_dir, "camera_front", timestamp)
        pose_byte = self.ego_pose_reader.read(img_key)
        if pose_byte is None:
            raise IndexError(f"{img_key} not exist!")
        vcs_pose = np.frombuffer(pose_byte, "float32").reshape((4, 4))
        return vcs_pose
