import copy
from typing import Mapping, Sequence, Union
import numpy as np
import torchvision.transforms.functional as F
from PIL import Image
from dataset.transform.builder import TRANSFORM

PIL_INTERP_CODES = {
    "nearest": F.InterpolationMode.NEAREST,
    "bilinear": F.InterpolationMode.BILINEAR,
}


@TRANSFORM.register()
class Resize3DV(object):
    """Resize PIL Images to the given size and modify intrinsics.

    Args:
        size (sequence): Desired output size. If size is a sequence like
            (h, w), output size will be matched to this.
    interpolation (str, optional):Desired interpolation. Default is 'bilinear'.
    resize_depth (bool): whether resize gt depth.
    """

    def __init__(
            self,
            size: Union[Sequence, Sequence[Sequence]],
            interpolation: str = "bilinear",
            resize_depth=True,
    ):
        self.size = size if isinstance(size[0], Sequence) else [size]
        assert interpolation in PIL_INTERP_CODES
        self.interpolation = interpolation
        self.resize_depth = resize_depth

    def _resize(self, data: Union[Image.Image, Sequence], size, interpolation):
        if isinstance(data, Sequence):
            assert len(data) == len(size)
            return [
                self._resize(data_i, size, interpolation)
                for data_i, size in zip(data, size)
            ]
        else:
            return F.resize(data, size, interpolation)

    def __call__(self, data: Mapping):
        if len(data["pil_imgs"][0]) != len(self.size):
            duplicate = len(data["pil_imgs"][0]) / len(self.size)
            self.size = self.size * int(duplicate)

        data["pil_imgs"] = [
            self._resize(
                pil_img, self.size, PIL_INTERP_CODES[self.interpolation]
            )
            for pil_img in data["pil_imgs"]
        ]
        # in-place modify on data['size'] will affect self.size,
        # use copy.deepcopy fix it
        data["size"] = copy.deepcopy(self.size)

        if 'adjusted_calibration' in data:
            # scale intrinsics matrix
            img_shape = data['adjusted_calibration']['img_shape']
            for idx, view_name in enumerate(data['adjusted_calibration']['intrinsic']):
                data['adjusted_calibration']["intrinsic"][view_name][..., 0, :] *= self.size[idx][1] / \
                                                                                   img_shape[view_name][1]
                data['adjusted_calibration']["intrinsic"][view_name][..., 1, :] *= self.size[idx][0] / \
                                                                                   img_shape[view_name][0]
                data['adjusted_calibration']['img_shape'][view_name] = np.array(self.size[idx], dtype=np.float64)

        if "gt_multi_view" in data and data["gt_multi_view"]:
            for idx, multi_view_info in enumerate(data["gt_multi_view"]):
                if multi_view_info:
                    ignore_mask_2d = multi_view_info["meta"]["ignore_mask"][
                        "ignore_mask_2d"
                    ]
                    ignore_mask_2d = self._resize(
                        ignore_mask_2d,
                        self.size[idx],
                        PIL_INTERP_CODES["nearest"],
                    )
                    multi_view_info["meta"]["ignore_mask"][
                        "ignore_mask_2d"
                    ] = ignore_mask_2d

        return data

    def __repr__(self):
        return "Resize3DV"
