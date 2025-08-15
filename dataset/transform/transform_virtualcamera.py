import copy
import torch.nn as nn
from dataset.transform.builder import TRANSFORM
from typing import Mapping


@TRANSFORM.register()
class VirtualCamera(nn.Module):
    def __init__(self, apply_virtual_camera: bool = False):
        super(VirtualCamera, self).__init__()
        self.apply_virtual_camera = apply_virtual_camera

    @staticmethod
    def replace_30fov_with_front(data_dict):
        cali = data_dict['adjusted_calibration']
        for key in cali:
            if key != 'ego_id':
                cali[key]['camera_front_30fov'] = copy.deepcopy(cali[key]['camera_front'])
        imgs_list = data_dict['pil_imgs']
        for imgs in imgs_list:
            imgs[1] = copy.deepcopy(imgs[0])

    def __call__(self, data: Mapping):
        assert 'adjusted_calibration' in data
        if self.apply_virtual_camera:
            self.replace_30fov_with_front(data)
        return data
