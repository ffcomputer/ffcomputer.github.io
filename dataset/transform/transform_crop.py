from typing import Mapping, Sequence, Union
import numpy as np
import torchvision.transforms.functional as F
from PIL import Image
from dataset.transform.builder import TRANSFORM


@TRANSFORM.register()
class Crop3DV(object):  # noqa: D205,D400
    """Crop the given list of image at specified location/output size
     and modify intrinsics/homography matrix. \

     The image can be a PIL Image or a Tensor,
     in which case it is expected to have [..., H, W] shape,
     where ... means an arbitrary number of leading dimensions.

    Args:
    heights (sequence,int): Height of the crop boxs in each view.
    widths (sequence,int): Width of the crop boxs in each view.
    top (sequence, int): Vertical component of the top left corner \
        of the crop box in each view. Setting None means random crop.
    left (sequence, int): Horizontal component of the top left corner \
        of the crop box in each view. Setting None means random crop.
    """

    def __init__(
            self,
            height: Union[Sequence, int],
            width: Union[Sequence, int],
            top: Union[Sequence, int],
            left: Union[Sequence, int],
    ):

        self.top = top if isinstance(top, Sequence) else [top]
        self.left = left if isinstance(left, Sequence) else [left]
        self.height = height if isinstance(height, Sequence) else [height]
        self.width = width if isinstance(width, Sequence) else [width]

    def _crop(
            self, data: Union[Image.Image, Sequence], top, left, height, width
    ):
        if isinstance(data, Sequence):
            assert (
                    len(data) == len(top) == len(left) == len(height) == len(width)
            ), "please check length of data and length of argument, must be same"  # noqa
            return [
                self._crop(_, t, l, h, w)
                for _, t, l, h, w in zip(data, top, left, height, width)
            ]
        else:
            return F.crop(data, top, left, height, width)

    def __call__(self, data: Mapping):
        nums = len(data["size"])
        assert (
                len(data["pil_imgs"][0])
                == len(self.top)
                == len(self.left)
                == len(self.height)
                == len(self.width)
        )

        for i in range(nums):
            assert data["size"][i][0] >= self.height[i]
            assert data["size"][i][1] >= self.width[i]

        # generate a random integer if self.top is None
        top = [
            np.random.randint(data["size"][i][0] - self.height[i] + 1)
            if self.top[i] is None
            else self.top[i]
            for i in range(nums)
        ]
        left = [
            np.random.randint(data["size"][i][1] - self.width[i] + 1)
            if self.left[i] is None
            else self.left[i]
            for i in range(nums)
        ]

        data["pil_imgs"] = [
            self._crop(pil_img, top, left, self.height, self.width)
            for pil_img in data["pil_imgs"]
        ]

        if 'adjusted_calibration' in data:
            # modify intrinsics matrix
            for idx, view_name in enumerate(data['adjusted_calibration']['intrinsic']):
                data['adjusted_calibration']["intrinsic"][view_name][..., 0, 2] -= self.left[idx]
                data['adjusted_calibration']["intrinsic"][view_name][..., 1, 2] -= self.top[idx]
                data['adjusted_calibration']['img_shape'][view_name] = np.array([self.height[idx], self.width[idx]],
                                                                                dtype=np.float64)

        if "gt_multi_view" in data and data["gt_multi_view"]:
            for idx, multi_view_info in enumerate(data["gt_multi_view"]):
                if multi_view_info:
                    ignore_mask_2d = multi_view_info["meta"]["ignore_mask"][
                        "ignore_mask_2d"
                    ]
                    ignore_mask_2d = self._crop(
                        ignore_mask_2d,
                        top[idx],
                        left[idx],
                        self.height[idx],
                        self.width[idx],
                    )
                    multi_view_info["meta"]["ignore_mask"][
                        "ignore_mask_2d"
                    ] = ignore_mask_2d

        return data

    def __repr__(self):
        return "Crop3DV"
