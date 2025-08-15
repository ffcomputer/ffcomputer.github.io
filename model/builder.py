from util.registry import Registry

BACKBONE = Registry("backbone")
NECK = Registry("neck")
TEMPORAL = Registry("temporal")
VIEWTRANSFORMATION = Registry("view_transformation")
BEVUPSAMPLE = Registry("bev_upsample")
BEVENCODER = Registry("bev_encoder")


def build_backbone(config, group):
    backbone_type = config['Backbone'][group]['type']
    cls = BACKBONE.get(backbone_type)
    return cls(config, group)


def build_neck(config, group):
    neck_type = config['Neck'][group]['type']
    cls = NECK.get(neck_type)
    return cls(config, group)


def build_view_transformation(config):
    view_transformation_type = config['ViewTransformation']['type']
    cls = VIEWTRANSFORMATION.get(view_transformation_type)
    return cls(config)


def build_temporal(config):
    temporal_type = config['Temporal']['type']
    cls = TEMPORAL.get(temporal_type)
    return cls(config)


def build_bev_upsample(config):
    bev_upsample_type = config['BevUpsample']['type']
    cls = BEVUPSAMPLE.get(bev_upsample_type)
    return cls(config)


def build_bev_encoder(config):
    bev_encoder_type = config['BevEncoder']['type']
    cls = BEVENCODER.get(bev_encoder_type)
    return cls(config)


BACKBONE_OUT_CHANNELS_DICT = {
    'RegNetX200MF': [56, 152, 368],
    'RegNetX400MF': [64, 160, 384],
    'RegNetX600MF': [96, 240, 528],
    'RegNetX800MF': [128, 288, 672],
    'RegNetX1.6GF': [168, 408, 912],
    'HeNetT2M': [128, 192, 384]
}
