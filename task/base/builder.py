from util.registry import Registry

ATTRIBUTE = Registry('Attribute')
HEAD = Registry("Head")
LOSS = Registry("Loss")
PREPROCESSOR = Registry("Preprocessor")
POSTPROCESSOR = Registry("Postprocessor")
EVALUATOR = Registry("Evaluator")


def build_attribute(attr_name, attr_config, config):
    obj_name = attr_name + ATTRIBUTE.name
    obj = ATTRIBUTE.get(obj_name)
    return obj(config, attr_config)


def build_preprocessor(attributes, config, task_name):
    obj_name = task_name.capitalize() + PREPROCESSOR.name
    obj = PREPROCESSOR.get(obj_name)
    return obj(attributes, config)


def build_postprocessor(attributes, config, task_name):
    obj_name = task_name.replace('_', ' ').title().replace(' ', '') + POSTPROCESSOR.name
    obj = POSTPROCESSOR.get(obj_name)
    return obj(attributes, config)


def build_loss(attributes, config, task_name):
    obj_name = task_name.capitalize() + LOSS.name
    obj = LOSS.get(obj_name)
    return obj(attributes, config)


def build_head(vcs_range, attributes, config, head_type):
    obj = HEAD.get(head_type)
    return obj(vcs_range, attributes, config)


def build_evaluator(config, task_name):
    obj_name = task_name.capitalize() + EVALUATOR.name
    obj = EVALUATOR.get(obj_name)
    return obj(config, task_name)
