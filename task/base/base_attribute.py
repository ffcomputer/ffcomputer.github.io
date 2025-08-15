class BaseAttribute:
    def __init__(self, config, attr_config):
        self.config = config
        self.attr_config = attr_config

        self.hm_number = attr_config['hm_number']
        self.hm_range = attr_config['hm_range']
        self.loss_weight = attr_config['loss_weight']
        self.vcs_range = attr_config['vcs_range']

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        raise NotImplementedError

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        raise NotImplementedError

    def loss(self, preds, trues, masks, indices, num_instance, extra_args: dict):
        raise NotImplementedError
