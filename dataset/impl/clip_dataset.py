import bisect
from itertools import accumulate
import random
import logging
import traceback
from util.misc import generate_sequence
from dataset.impl.builder import TASKDATASET
from dataset.impl.base_dataset import BaseDataset
import numpy as np
from dataset.util.load_util import TrajectoryReader
from dataset.util.load_util import OdoReader
from dataset.util.load_util import INSNAVIReader
from dataset.util.load_util import LogicReader

@TASKDATASET.register()
class ClipDataset(BaseDataset):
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
            random_camera_setting,
            temporal_config
    ):
        super().__init__(
            camera_view_names=camera_view_names,
            radar_view_names=radar_view_names,
            per_view_shape=per_view_shape,
            img_load_size=img_load_size,
            dataset_info=dataset_info,
            transforms=transforms,
            preprocessors=preprocessors,
            sync_info=sync_info,
            random_camera_setting=random_camera_setting,
        )

        self.temporal_len = temporal_config['temporal_len']
        self.clip_total_len = temporal_config['clip_total_len']
        self.sample_stride = temporal_config['sample_stride']
        self.num_future_frames = temporal_config['num_future_frames']
        self.ignore_future = dataset_info.get('ignore_future', False)
        self.use_navi_resample = True
        if self.ignore_future:
            self.num_real_future_frames = 0
        else:
            self.num_real_future_frames = self.num_future_frames
        self.total_clips = len(self.sync_info)

        if self.need_load_trajectory:
            self.traj_reader = TrajectoryReader(dataset_info)

        if self.need_load_planning:
            self.odo_reader = OdoReader(dataset_info)
            self.navi_reader = INSNAVIReader(dataset_info, self.use_navi_resample)

        if self.need_load_logic:
            self.logic_reader = LogicReader(dataset_info)
            if not hasattr(self, 'navi_reader_logic'):
                self.navi_reader_logic = INSNAVIReader(dataset_info, self.use_navi_resample)

        if self.clip_total_len is None:
            clip_num_frames = [len(self.sync_info[clip_idx][0]) for clip_idx in range(len(self.sync_info))]
            clip_num_fragments = [(clip_num_frame - self.num_real_future_frames - self.temporal_len) // self.sample_stride + 1 for clip_num_frame in clip_num_frames]
            self.cumsum_clip_num_fragments = list(accumulate([0] + clip_num_fragments))
            self.total_fragments = self.cumsum_clip_num_fragments[-1]
        else:
            self.clip_num_fragments = (self.clip_total_len - self.num_real_future_frames - self.temporal_len) // self.sample_stride + 1
            self.total_fragments = self.total_clips * self.clip_num_fragments

    def get_data_info(self, data_dict):
        data_dict = super().get_data_info(data_dict)

        # pack prediction
        if self.need_load_trajectory:
            # assert self.need_load_map and self.need_load_obstacle
            if self.ignore_future:
                data_dict["prediction_labels"] = []
                data_dict['all_pose'] = []
                data_dict["flows"] = []
            else:
                future_frames = data_dict["future_frames"]
                data_dict["prediction_labels"] = self.traj_reader.load(future_frames)

                # pack all flows of adjacent frame
                future_pose = self.load_pose(future_frames)
                pose = data_dict["pose"]
                all_pose = [pose[0]] + future_pose
                all_pose = np.array(all_pose)
                flows = np.linalg.inv(all_pose[:-1]) @ all_pose[1:]
                data_dict["flows"] = flows
                data_dict['all_pose'] = all_pose

        if self.need_load_planning:
            assert self.need_load_trajectory
            frames = data_dict['frames']
            odo = self.odo_reader.load(frames)
            future_odo = self.odo_reader.load(future_frames)
            all_odo = [odo[0]] + future_odo
            data_dict['all_odo'] = all_odo
            navi_info = self.navi_reader.load(frames)
            data_dict['navi_info'] = navi_info

        if self.need_load_logic:
            frames = data_dict['frames']
            data_dict['logic_labels'], data_dict['logic_valids'] = self.logic_reader.load(frames)
            navi_info = self.navi_reader_logic.load(frames)
            data_dict['navi_info_resample'] = navi_info

        return data_dict

    def __getitem__(self, idx):
        super().init_reader()
        max_retry_count = 100
        retry_count = 0
        while retry_count < max_retry_count:
            try:
                data_dict = {}
                if self.clip_total_len is None:
                    clip_idx = bisect.bisect_right(self.cumsum_clip_num_fragments, idx) - 1
                    frame_idx = (idx - self.cumsum_clip_num_fragments[clip_idx]) * self.sample_stride
                else:
                    clip_idx = idx // self.clip_num_fragments
                    frame_idx = (idx % self.clip_num_fragments) * self.sample_stride

                multi_frame_sync_info, _ = self.sync_info[clip_idx]

                data_dict["frames"] = []
                for i in range(frame_idx, frame_idx + self.temporal_len):
                    data_dict["frames"].append({**multi_frame_sync_info[i],
                                                'clip_idx': clip_idx,
                                                'frame_idx': i})
                if self.need_load_trajectory:
                    future_frames = [multi_frame_sync_info[i] for i in range(frame_idx + 1, frame_idx + self.temporal_len + self.num_real_future_frames)]
                    data_dict["future_frames"] = future_frames

                data_dict = self.get_data_info(data_dict)
                if self.transforms:
                    data_dict = self.transforms(data_dict)
                if self.preprocessors:
                    data_dict = self.adapt_target(data_dict)
                return data_dict
            except Exception as error:
                retry_count += 1
                logging.warning("resample warning: %s", error)
                traceback.print_exc()
                idx = random.randint(0, len(self) - 1)

        raise Exception('read data error')

    def __len__(self):
        return self.total_fragments

    @property
    def need_load_trajectory(self):
        return self.num_future_frames > 0

    @property
    def need_load_planning(self):
        return 'planning' in self.preprocessors

    @property
    def need_load_logic(self):
        return 'logic' in self.preprocessors
