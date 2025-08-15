import numpy as np
from task.base.builder import POSTPROCESSOR
from task.base.base_postprocessor import BasePostprocessor


@POSTPROCESSOR.register()
class FreespacePostprocessor(BasePostprocessor):
    def __init__(self, attributes, config):
        super().__init__(attributes, config)

        self.task_config = config['Task']['freespace']
        self.head_output_vismask = self.task_config['head']['head_output_vismask']
        self.head_output_height = self.task_config['head']['head_output_height']
        self.post_output_multitype = self.task_config['head']['post_output_multitype']
        self.fs_out_channel = self.task_config['head']['out_c'][0]
        self.fs_output_probability = self.task_config['head']['fs_output_probability']
        if self.head_output_vismask:
            self.vismask_out_channel = self.task_config['head']['vismask_out_c'][0]
        if self.head_output_height:
            self.height_out_channel = 0
            self.height_out_with_reg = self.task_config['head']['height_out_with_reg']
            if self.height_out_with_reg:
                assert len(self.task_config['head']['height_out_c']) == 2
                for i in range(len(self.task_config['head']['height_out_c'])):
                    self.height_out_channel += self.task_config['head']['height_out_c'][i]
        self.general_category_name_to_id = {}
        for key, value in self.task_config['general_category_dict'].items():
            self.general_category_name_to_id[value] = key

    def process(self, vector, mask, is_gt, extra_args):
        if not is_gt:
            output = {}
            fs_c = self.fs_out_channel
            height_c = self.height_out_channel if self.head_output_height else 0
            vismask_c = self.vismask_out_channel if self.head_output_vismask else 0

            #convert 5 type output to 2 type output [freespace_yes or freespace_no]
            fs_output = np.argmax(vector[0:fs_c, :, :], axis=0)
            fs_output[fs_output != self.general_category_name_to_id['freespace_yes']
                        ] = self.general_category_name_to_id['freespace_no']
            output['freespace'] = fs_output
            if self.fs_output_probability:
                exp_logits = np.exp(
                    vector[:fs_c, :, :] - np.max(vector[:fs_c, :, :], axis=0, keepdims=True))  # for numerical stability
                probabilities = exp_logits / np.sum(exp_logits, axis=0, keepdims=True)
                fs_probability_output = np.max(probabilities, axis=0)
                output['freespace_probability'] = fs_probability_output

            if self.post_output_multitype:
                fs_multitype_output = np.argmax(vector[0:fs_c, :, :], axis=0)
                output['freespace_multitype'] = fs_multitype_output

            if height_c != 0:
                if self.height_out_with_reg:
                    height_output_cls = np.argmax(vector[fs_c:fs_c + height_c - 1, :, :],
                                                  axis=0)
                    height_output_reg = vector[fs_c + height_c - 1:fs_c + height_c, :,
                                        :].squeeze(0)
                    output['freespace_height_cls'] = height_output_cls
                    output['freespace_height_reg'] = height_output_reg
                else:
                    height_output_cls = np.argmax(vector[fs_c:fs_c + height_c, :, :],
                                                  axis=0)
                    output['freespace_height_cls'] = height_output_cls

            if vismask_c != 0:
                vismask_output = np.argmax(vector[fs_c + height_c:, :, :], axis=0)
                output['freespace_vismask'] = vismask_output
            return output
        else:
            return vector
