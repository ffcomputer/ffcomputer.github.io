class BasePreprocessor:
    def __init__(self, attributes, config):
        self.attributes = attributes
        self.config = config
        self.global_config = config['Global']

        self.total_hm_numbers = 0
        for _, attr_obj in self.attributes.items():
            self.total_hm_numbers += attr_obj.hm_number

        grid_conf = self.global_config['grid_conf']
        self.seg_raw_range = self.global_config['seg_raw_range']
        self.left, self.right = grid_conf['ybound'][1], grid_conf['ybound'][0]
        self.back, self.front = grid_conf['xbound'][0], grid_conf['xbound'][1]
        self.bev_w_resolution, self.bev_h_resolution = grid_conf['ybound'][2], grid_conf['xbound'][2]

    def process(self, label_json, extra_args: dict):
        raise NotImplementedError

    def adapt_target(self, data_dict):
        raise NotImplementedError
