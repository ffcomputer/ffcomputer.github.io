from util.registry import Registry

TRANSFORM = Registry("transform")


def build_transform(transform_config: dict):
    obj = TRANSFORM.get(transform_config.pop('type'))
    return obj(**transform_config)
