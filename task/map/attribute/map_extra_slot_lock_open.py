import numpy as np
from collections import Counter
from task.base.builder import ATTRIBUTE
from task.map.attribute.base_map_extra import BaseMapExtraAttribute


@ATTRIBUTE.register()
class MapExtraSlotLockOpenAttribute(BaseMapExtraAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)
        self.task_config = config['Task']['map']

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        cur_category_id = -1
        for key, value in self.task_config['category_dict'].items():
            if label['category'] in value:
                cur_category_id = key
                break
        if cur_category_id != self.for_category_id:
            return

        extra_category_conf = np.zeros(shape=(self.num_pts_per_polyline[-1], self.hm_number))
        extra_category_ids = np.vectorize(self.category_to_id)(label[self.extra_label_key])
        for i, extra_category_id in enumerate(extra_category_ids):
            if extra_category_id != -1:
                extra_category_conf[i, extra_category_id] = 1.0
                mask[obj_idx, i, self.hm_range] = 1.0

        # in this case, numpy will transpose the vector when select by self.hm_range
        vector[obj_idx, :, self.hm_range] = np.transpose(extra_category_conf)

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        super().vector_to_output(vector, output, is_gt, extra_args)
        counter = Counter(output[self.extra_attr_name])
        most_common = counter.most_common(1)  # top 1
        output[self.extra_attr_name] = most_common[0][0]
