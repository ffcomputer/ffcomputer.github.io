from typing import Mapping, Sequence, Union
import numpy as np
import torch
import torchvision
from PIL import Image
from dataset.transform.builder import TRANSFORM


@TRANSFORM.register()
class ToTensor3DV(object):
    """Convert a ``PIL Image`` or ``numpy.ndarray`` to torch.tensor.
    """

    def __init__(self):
        self.pil2tensor = torchvision.transforms.PILToTensor()

    def _array_to_tensor(self, data: np.ndarray, normalize=True):
        """Convert a ``numpy.ndarray`` to torch.tensor."""
        default_float_dtype = torch.get_default_dtype()
        if data.ndim == 2:
            data = data[:, :, None]
        data = torch.from_numpy(data.transpose((2, 0, 1))).contiguous()
        if normalize:
            assert isinstance(data, torch.ByteTensor)
            data.to(dtype=default_float_dtype).div(255)
        return data

    def _pil_to_tensor(self, data: Image.Image, normalize=True):
        """Convert a ``PIL Image`` to torch.tensor."""
        default_float_dtype = torch.get_default_dtype()

        img = self.pil2tensor(data)
        if normalize:
            assert isinstance(img, torch.ByteTensor)
            return img.to(dtype=default_float_dtype).div(255)
        else:
            return img

    def _map_to_tensor(
            self, data: Union[Image.Image, Sequence], normalize=True
    ):
        # convert map to tensor
        # step1. data = data.transpose(2, 0, 1)
        # step2. if normalize, normalize data to [0,1]
        if isinstance(data, (list, tuple)):
            return [self._map_to_tensor(_, normalize) for _ in data]
        elif isinstance(data, dict):
            return {
                key: self._map_to_tensor(data[key], normalize)
                for key in data
            }
        elif isinstance(data, np.ndarray):
            return self._array_to_tensor(data, normalize)
        elif isinstance(data, Image.Image):
            return self._pil_to_tensor(data, normalize)
        else:
            raise TypeError

    @staticmethod
    def _meta_to_tensor(data: Union[str, np.ndarray, Sequence]):
        if isinstance(data, (list, tuple)):
            return [ToTensor3DV._meta_to_tensor(_) for _ in data]
        elif isinstance(data, dict):
            return {
                key: ToTensor3DV._meta_to_tensor(data[key])
                for key in data
            }
        elif isinstance(data, np.ndarray):
            return torch.from_numpy(np.array(data))
        elif isinstance(data, (str, int, float, torch.Tensor)):
            return data
        else:
            raise TypeError

    def __call__(self, data: Mapping):
        data["imgs"] = self._map_to_tensor(data["pil_imgs"], normalize=False)
        if "calibration" in data:
            for name, value in data["calibration"].items():
                data["calibration"][
                    name
                ] = ToTensor3DV._meta_to_tensor(value)

        if "adjusted_calibration" in data:
            for name, value in data["adjusted_calibration"].items():
                data["adjusted_calibration"][
                    name
                ] = ToTensor3DV._meta_to_tensor(value)

        if 'pose' in data:
            data['pose'] = ToTensor3DV._meta_to_tensor(data['pose'])

        if "flows" in data:
            data["flows"] = ToTensor3DV._meta_to_tensor(data["flows"])

        if "gt_multi_view" in data and data["gt_multi_view"]:
            for multi_view_info in data["gt_multi_view"]:
                if multi_view_info:
                    ignore_mask_2d = multi_view_info["meta"]["ignore_mask"][
                        "ignore_mask_2d"
                    ]
                    ignore_mask_2d = self._map_to_tensor(ignore_mask_2d)
                    ignore_mask_2d = ignore_mask_2d.squeeze(0)
                    ignore_mask_2d = ignore_mask_2d > 0
                    multi_view_info["meta"]["ignore_mask"][
                        "ignore_mask_2d"
                    ] = ignore_mask_2d
        data.pop("pil_imgs")
        return data

    def __repr__(self):
        return "ToTensor3DV"
