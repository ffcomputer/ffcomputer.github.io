from task.base.builder import POSTPROCESSOR
from task.base.base_postprocessor import BasePostprocessor


@POSTPROCESSOR.register()
class PlanningPostprocessor(BasePostprocessor):
    def __init__(self, attributes, task_config):
        super().__init__(attributes, task_config)

    def process(self, vector, mask, is_gt, extra_args=None):
        results = []
        obj = {}
        for attr_name, attr_obj in self.attributes.items():
            if extra_args is None:
                extra_args = {'mask': mask}
            else:
                extra_args.update({'mask': mask})
            attr_obj.vector_to_output(vector, obj, is_gt, extra_args=extra_args)
        results.append(obj)
        return results

