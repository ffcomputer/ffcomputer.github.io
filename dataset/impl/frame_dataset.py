import bisect
import random
import logging
import traceback
from itertools import accumulate
from dataset.impl.builder import TASKDATASET
from dataset.impl.base_dataset import BaseDataset
import numpy as np

@TASKDATASET.register()
class FrameDataset(BaseDataset):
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
            clip_total_len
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
        self.clip_total_len = clip_total_len
        self.total_clips = len(self.sync_info)
        if self.clip_total_len is None:
            clip_num_frames = [len(self.sync_info[clip_idx][0]) for clip_idx in range(len(self.sync_info))]
            self.cumsum_clip_num_frames = list(accumulate([0] + clip_num_frames))
            self.total_frames = self.cumsum_clip_num_frames[-1]
        else:
            self.total_frames = self.total_clips * self.clip_total_len

    def __getitem__(self, idx):
        super().init_reader()
        max_retry_count = 100
        retry_count = 0
        while retry_count < max_retry_count:
            try:
                data_dict = {}
                if self.clip_total_len is None:
                    clip_idx = bisect.bisect_right(self.cumsum_clip_num_frames, idx) - 1
                    frame_idx = idx - self.cumsum_clip_num_frames[clip_idx]
                else:
                    clip_idx = idx // self.clip_total_len
                    frame_idx = idx % self.clip_total_len
                multi_frame_sync_info, _ = self.sync_info[clip_idx]
                if self.clip_total_len is not None:
                    assert len(multi_frame_sync_info) >= self.clip_total_len
                frames = [multi_frame_sync_info[frame_idx]]
                data_dict["frames"] = frames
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
        return self.total_frames
