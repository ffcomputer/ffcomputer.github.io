from collections import Counter
from task.base.builder import ATTRIBUTE
from task.map.attribute.base_map_extra import BaseMapExtraAttribute


@ATTRIBUTE.register()
class MapExtraLanelineFlagAttribute(BaseMapExtraAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        super().vector_to_output(vector, output, is_gt, extra_args)
        counter = Counter(output[self.extra_attr_name])
        most_common = counter.most_common(1)  # top 1
        output[self.extra_attr_name] = most_common[0][0]
