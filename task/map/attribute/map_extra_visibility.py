import numpy as np
from task.base.builder import ATTRIBUTE
from util.misc import sigmoid
from task.map.attribute.base_map_extra import BaseMapExtraAttribute


@ATTRIBUTE.register()
class MapExtraVisibilityAttribute(BaseMapExtraAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)
        self.loss_type = 'bce'

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        num_pts_per_polyline = self.num_pts_per_polyline[-1]
        if self.extra_label_key in label:
            visibility = label[self.extra_label_key]
        else:
            visibility = [1.0] * num_pts_per_polyline
        for i in range(num_pts_per_polyline):
            if visibility[i] != -1:
                vector[obj_idx, i, self.hm_range] = visibility[i]
                mask[obj_idx, i, self.hm_range] = 1.0

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        extra_attr_output = vector[:, self.hm_range]  # 20,c
        extra_attr_output = np.squeeze(extra_attr_output, axis=-1)  # 20,

        if not is_gt:
            probability = sigmoid(extra_attr_output)
            probability = np.where(probability >= 0.5, 1, 0)
        else:
            probability = np.array(extra_attr_output)
            probability[probability == -1] = -999
        output[self.extra_attr_name] = probability
