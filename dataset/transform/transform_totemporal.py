from typing import Mapping
import numpy as np
import torch
from dataset.transform.builder import TRANSFORM


@TRANSFORM.register()
class ToTemporal3DV(object):
    """Build input temporal data for BEV task.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

    def _stack_temporal_data(self, data):
        return [torch.stack(view_data) for view_data in zip(*data)]

    def _repeat(self, data, temporal_len, ignore_keys=[]):
        if isinstance(data, dict):
            result = {}
            for key, value in data.items():
                if key in ignore_keys:
                    result[key] = value
                else:
                    result[key] = self._repeat(value, temporal_len, ignore_keys=ignore_keys)
            return result
        elif isinstance(data, torch.Tensor):
            return data.repeat(temporal_len, 1, 1)
        elif isinstance(data, str):
            return np.array([data] * temporal_len, dtype=str)

    def __call__(self, data: Mapping):
        temporal_len = len(data["imgs"])
        imgs = self._stack_temporal_data(data["imgs"])
        data["image"] = dict(zip(data["camera_view_names"], imgs))
        data.pop("imgs")

        data['ego_pose'] = torch.stack(data['pose'])
        data.pop("pose")

        if "calibration" in data:
            data["calibration"] = self._repeat(data["calibration"], temporal_len, ignore_keys=['img_shape'])

        if "adjusted_calibration" in data:
            data["adjusted_calibration"] = self._repeat(data["adjusted_calibration"], temporal_len,
                                                        ignore_keys=['img_shape'])

        data.pop("camera_view_names")
        if "size" in data:
            data.pop("size")

        return data
