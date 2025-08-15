from collections import defaultdict
from dataset.transform.builder import TRANSFORM


@TRANSFORM.register()
class ReformatCalibration(object):
    def __init__(self):
        super(ReformatCalibration, self).__init__()

    def __call__(self, data):
        if "calibration" in data:
            data = self.reformat_calibration(data, 'calibration')
        if "adjusted_calibration" in data:
            data = self.reformat_calibration(data, 'adjusted_calibration')
        return data

    @staticmethod
    def reformat_calibration(data, data_name):
        ego_id = data[data_name].pop('ego_id')
        tmp_dict = defaultdict(dict)
        for param in data[data_name]:
            if param == 'img_shape':
                continue
            for view_name in data[data_name][param]:
                tmp_dict[view_name][param] = data[data_name][param][view_name]
        tmp_dict['ego_id'] = ego_id
        data[data_name] = tmp_dict
        return data

    def __repr__(self):
        return "ReformatCalibration"
