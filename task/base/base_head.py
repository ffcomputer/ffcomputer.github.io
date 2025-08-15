from model.base_module import BaseModule


class BaseHead(BaseModule):
    def __init__(self, vcs_range, attributes, config):
        super().__init__()
