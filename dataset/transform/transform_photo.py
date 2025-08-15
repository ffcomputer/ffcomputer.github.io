import random
from typing import Mapping
import torchvision.transforms.functional as F
from dataset.transform.builder import TRANSFORM


@TRANSFORM.register()
class PhotoAugment(object):
    def __init__(
            self,
            brightness_range=(0.875, 1.125),  # 32/255
            contrast_range=(0.5, 1.5),
            saturation_range=(0.5, 1.5),
            hue_delta=0.05,  # 18 / 360
            ratio=0.2
    ):

        self.brightness_lower, self.brightness_upper = brightness_range
        self.contrast_lower, self.contrast_upper = contrast_range
        self.saturation_lower, self.saturation_upper = saturation_range
        self.hue_delta = hue_delta
        self.ratio = ratio

    def __call__(self, data: Mapping):
        data['pil_imgs'] = [[self._augment(img) for img in pil_img] for pil_img in data["pil_imgs"]]
        return data

    def _augment(self, pil_img):
        if random.random() < self.ratio:
            pil_img = F.adjust_brightness(pil_img, random.uniform(self.brightness_lower, self.brightness_upper))

        # mode == 0 --> do random contrast first
        # mode == 1 --> do random contrast last
        mode = random.randint(0, 1)
        if mode == 1 and random.random() < self.ratio:
            pil_img = F.adjust_contrast(pil_img, random.uniform(self.contrast_lower, self.contrast_upper))

        if random.random() < self.ratio:
            pil_img = F.adjust_saturation(pil_img, random.uniform(self.saturation_lower, self.saturation_upper))

        if random.random() < self.ratio:
            pil_img = F.adjust_hue(pil_img, random.uniform(-self.hue_delta, self.hue_delta))

        if mode == 0 and random.random() < self.ratio:
            pil_img = F.adjust_contrast(pil_img, random.uniform(self.contrast_lower, self.contrast_upper))

        return pil_img

    def __repr__(self):
        return "PhotoAugment"
