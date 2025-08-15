class BasePostprocessor:
    def __init__(self, attributes, config):
        self.attributes = attributes
        self.config = config
        self.global_config = config['Global']
        self.phase = self.global_config['phase']
        self.total_hm_numbers = 0
        for _, attr_obj in self.attributes.items():
            self.total_hm_numbers += attr_obj.hm_number

        grid_conf = self.global_config['grid_conf']
        self.left, self.right = grid_conf['ybound'][1], grid_conf['ybound'][0]
        self.back, self.front = grid_conf['xbound'][0], grid_conf['xbound'][1]
        self.bev_w_resolution, self.bev_h_resolution = grid_conf['ybound'][2], grid_conf['xbound'][2]

    def process(self, vector, mask, is_gt, extra_args: dict):
        raise NotImplementedError
