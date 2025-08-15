import random
import numpy as np
from functools import partial
from torch.utils.data import Dataset
from torchvision.transforms import Compose
from dataset.impl.builder import TASKDATASET
from dataset.transform.builder import build_transform
from dataset.util.auto3dv import read_dataset_config_yaml
from dataset.util.auto3dv import init_dataset_infos
from dataset.util.auto3dv import init_sync_infos
from tqdm import tqdm
import concurrent.futures

class BevConcatDataset(Dataset):
    def __init__(self, dataset_name, config, preprocessors, shuffle):
        self.dataset_config = config['Dataset'][dataset_name]
        self.preprocessors = preprocessors
        self.shuffle = shuffle
        self.dataset_class = TASKDATASET.get(self.dataset_config['dataset_type'])
        # init config
        global_config = config['Global']
        self.camera_views = list(global_config['raw_size'].keys())
        self.radar_view_names = global_config.get('radar_view_names')
        self.raw_size = global_config['raw_size']
        self.load_size = [size[::-1] for size in global_config['load_size'].values()]
        self.clip_total_len = self.dataset_config.get('clip_total_len')
        self.sample_stride = self.dataset_config.get('sample_stride', 1)
        self.temporal_len = self.dataset_config['temporal_len']
        self.num_future_frames = global_config.get('num_future_frames', 0)
        self.random_camera_setting = self.dataset_config.get('random_camera_setting', {})
        self.use_30s_clip = self.dataset_config.get('use_30s_clip', False)
        transform_config = self.dataset_config['transform']
        self.transforms = Compose([build_transform(config) for config in transform_config.values()])
        # don't modify the order
        self.data_info_yaml, self.data_version_yaml = read_dataset_config_yaml(self.dataset_config)
        self.dataset_infos = init_dataset_infos(self.data_info_yaml, self.data_version_yaml)
        sync_file_lmdb_key = 'sync_30s_file_lmdb' if self.use_30s_clip else 'sync_file_lmdb'
        self.sync_infos = init_sync_infos(self.dataset_infos,
            self.dataset_config['data_version'], sync_file_lmdb_key=sync_file_lmdb_key)
        # init dataset
        if self.temporal_len > 1:
            self.datasets = self.get_clip_datasets()
        else:
            self.datasets = self.get_frame_datasets()
        self.cumulative_lengths = np.cumsum([0] + [len(dataset) for dataset in self.datasets])
        self.total_length = self.cumulative_lengths[-1]
        self.set_epoch(0)
        print(f"Initialized {self.__class__.__name__} with {len(self.dataset_infos)} datasets")

    def set_epoch(self, epoch):
        self.epoch = epoch
        if self.shuffle:
            random.seed(self.epoch)
            indices = list(range(len(self.dataset_infos)))
            random.shuffle(indices)
            self.dataset_infos = [self.dataset_infos[i] for i in indices]
            self.sync_infos = [self.sync_infos[i] for i in indices]
            self.datasets = [self.datasets[i] for i in indices]
            self.cumulative_lengths = np.cumsum([0] + [len(dataset) for dataset in self.datasets])

    def __getitem__(self, idx):
        dataset_idx = np.searchsorted(self.cumulative_lengths, idx, side='right') - 1
        local_idx = idx - self.cumulative_lengths[dataset_idx]
        return self.datasets[dataset_idx][local_idx]

    def __len__(self):
        return self.total_length

    def init_single_dataset(self, args):
        dataset_class, camera_views, radar_view_names, raw_size, load_size, dataset_info, transforms, preprocessors, sync_info, random_camera_setting = args

        dataset = dataset_class(
            camera_view_names=camera_views,
            radar_view_names=radar_view_names,
            per_view_shape=raw_size,
            img_load_size=load_size,
            dataset_info=dataset_info,
            transforms=transforms,
            preprocessors=preprocessors,
            sync_info=sync_info,
            random_camera_setting=random_camera_setting
        )
        return dataset

    def get_datasets(self, dataset_class, num_workers=32):
        if num_workers == 1:
            datasets = []
            for i, dataset_info in tqdm(enumerate(self.dataset_infos), total=len(self.dataset_infos)):
                dataset = dataset_class(
                    camera_view_names=self.camera_views,
                    radar_view_names=self.radar_view_names,
                    per_view_shape=self.raw_size,
                    img_load_size=self.load_size,
                    dataset_info=dataset_info,
                    transforms=self.transforms,
                    preprocessors=self.preprocessors,
                    sync_info=self.sync_infos[i],
                    random_camera_setting=self.random_camera_setting
                )
                datasets.append(dataset)
            return datasets
        else:
            datasets = [None] * len(self.dataset_infos)
            max_workers = min(len(self.dataset_infos), num_workers)
            args_list = []
            for i in range(len(self.dataset_infos)):
                args = (
                    dataset_class,
                    self.camera_views,
                    self.radar_view_names,
                    self.raw_size,
                    self.load_size,
                    self.dataset_infos[i],
                    self.transforms,
                    self.preprocessors,
                    self.sync_infos[i],
                    self.random_camera_setting
                )
                args_list.append(args)

            with tqdm(total=len(self.dataset_infos), desc="Loading datasets") as pbar:
                # 使用ProcessPoolExecutor进行并行处理
                with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
                    # 提交所有任务
                    future_to_idx = {
                        executor.submit(self.init_single_dataset, args): i
                        for i, args in enumerate(args_list)
                    }

                    # 处理完成的任务
                    for future in concurrent.futures.as_completed(future_to_idx):
                        idx = future_to_idx[future]
                        try:
                            dataset = future.result()
                            datasets[idx] = dataset
                        except Exception as e:
                            print(f"Error processing dataset {idx}: {e}")
                        pbar.update(1)

            # 过滤掉可能初始化失败的数据集
            datasets = [d for d in datasets if d is not None]
            return datasets

    def get_clip_datasets(self):
        temporal_config = {
            'temporal_len': self.temporal_len,
            'num_future_frames': self.num_future_frames,
            'clip_total_len': self.clip_total_len,
            'sample_stride': self.sample_stride
        }
        dataset_class = partial(self.dataset_class, temporal_config=temporal_config)
        datasets = self.get_datasets(dataset_class)
        return datasets

    def get_frame_datasets(self):
        dataset_class = partial(self.dataset_class, clip_total_len=self.clip_total_len)
        datasets = self.get_datasets(dataset_class)
        return datasets
