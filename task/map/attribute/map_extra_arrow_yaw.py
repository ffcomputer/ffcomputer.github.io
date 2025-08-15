import numpy as np
from task.map.attribute.base_map_extra import BaseMapExtraAttribute
from task.base.builder import ATTRIBUTE


@ATTRIBUTE.register()
class MapExtraArrowYawAttribute(BaseMapExtraAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)

        self.task_config = config['Task']['map']
        self.loss_type = 'l1'

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        cur_category_id = -1
        for key, value in self.task_config['category_dict'].items():
            if label['category'] in value:
                cur_category_id = key
                break
        if cur_category_id != self.for_category_id:
            return

        arrow_yaws = label[self.extra_label_key]
        for i in range(self.num_pts_per_polyline[-1]):
            encoded_yaw = np.stack([np.sin(arrow_yaws[i]), np.cos(arrow_yaws[i])], axis=-1)
            vector[obj_idx, i, self.hm_range] = encoded_yaw
            mask[obj_idx, i, self.hm_range] = 1.0

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        extra_attr_output = vector[:, self.hm_range]  # 20,c
        N = extra_attr_output.shape[0]
        yaws = []
        yaw_count = 0
        for i in range(N):
            if is_gt and np.all(extra_attr_output[i, :] == -1):
                yaw = 0
            else:
                yaw = np.arctan2(extra_attr_output[i, 0], extra_attr_output[i, 1])
                yaw_count += 1
            yaws.append(yaw)

        if yaw_count == 0:
            output[self.extra_attr_name] = 0
        else:
            output[self.extra_attr_name] = sum(yaws) / yaw_count
