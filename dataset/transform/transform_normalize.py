from typing import Mapping, Sequence, Union
import torch
import torchvision.transforms.functional as F
from PIL import Image
from dataset.transform.builder import TRANSFORM


@TRANSFORM.register()
class Normalize3DV(object):  # noqa: D205,D400
    """Normalize a tensor image with mean and standard deviation,and
       scale gt depth with a specified coefficient if need.

    Args:
    mean (float or sequence of float): Sequence of means for each channel.
    std (float or sequence of float): Sequence of std for each channel.
    depth_scale (float): coefficient to scale depth.
    """

    def __init__(self, mean, std, depth_scale=1.0):
        self.mean = mean
        self.std = std
        self.depth_scale = depth_scale

    def _normalize(self, data: Union[Image.Image, Sequence], mean, std):
        if isinstance(data, Sequence):
            return [self._normalize(_, mean, std) for _ in data]
        else:
            return F.normalize(data.type(torch.float32), mean, std)

    def __call__(self, data: Mapping):
        data["imgs"] = [self._normalize(view_imgs, self.mean, self.std) for view_imgs in data["imgs"]]
        return data

    def __repr__(self):
        return "Normalize3DV"
