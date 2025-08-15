from task.base.builder import ATTRIBUTE
from task.map.attribute.base_map_extra import BaseMapExtraAttribute


@ATTRIBUTE.register()
class MapExtraLanelineColorAttribute(BaseMapExtraAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)
