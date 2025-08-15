class MatchedInstance:
    # for single frame
    def __init__(self, uuid, matched_pred, matched_gt):
        self.uuid = uuid
        self.matched_pred = matched_pred
        self.matched_gt = matched_gt


class MetricInstance:
    # for single frame
    def __init__(self, uuid, cur_metric):
        self.uuid = uuid
        self.cur_metric = cur_metric


class MultiTaskMatchedInstance:
    def __init__(self, task_names):
        self.task_names = task_names
        self.cache = {}
        for task_name in task_names:
            self.cache[task_name] = []

    def add_element(self, task_name, uuid, matched_pred, matched_gt):
        self.cache[task_name].append(MatchedInstance(uuid, matched_pred, matched_gt))

    def add_metric_element(self, task_name, uuid, cur_metric):
        self.cache[task_name].append(MetricInstance(uuid, cur_metric))

    def get_task_names(self):
        return self.task_names

    def get_matched_instance(self, task_name):
        return self.cache[task_name]


class EvaluationStepOutput:
    def __init__(self, losses, matched_instances):
        self.losses = losses
        self.matched_instances = matched_instances
