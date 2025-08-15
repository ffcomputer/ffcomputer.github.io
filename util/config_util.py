import copy
import os
import requests
import yaml


def load_config(args, phase, stage):
    if phase == 'training':
        config_path = args.config
    else:
        if os.path.exists(args.config):
            config_path = args.config
        else:
            config_path = os.path.join(args.ckpt_path, 'config.yaml')

    config = load_yaml(config_path)
    check_and_update_config(config, phase, stage, config_path, args)

    if phase == 'training' and is_rank_zero:
        save_path = config['Global']['save_path']
        os.makedirs(save_path, exist_ok=True)
        with open(os.path.join(save_path, 'config.yaml'), "w") as f:
            yaml.dump(config, f, default_flow_style=None, sort_keys=False)
    return config


def check_and_update_config(config, phase, stage, config_path, args):
    # check group of backbone and fpn
    assert len(config['Backbone']) == len(config['Neck'])
    for group in config['Backbone']:
        assert group in config['Neck']

    # update phase and stage info
    config['Global']['phase'] = phase
    config['Global']['stage'] = stage

    # set backbone type to neck for channel auto-setting
    for group in config['Backbone']:
        backbone_type = config['Backbone'][group]['type']
        backbone_subtype = config['Backbone'][group]['sub_type']
        config['Neck'][group]['backbone_type'] = backbone_type + backbone_subtype

    # update config: adjust some items
    if phase == 'training' and args.stage != 'float' and os.path.exists("/running_package"):
        config['Global']['load_from'] = args.ckpt_path
    if phase == 'training':
        config['Global']['dump_evaluation'] = False
    else:
        if 'dump_evaluation' not in config['Global']:
            config['Global']['dump_evaluation'] = True
        config['Global']['load_from'] = args.ckpt_path
        if not config_path.startswith('http') and not os.path.exists("/running_package"):
            # overwrite_save_path(args.ckpt_path, config)
            pass
        if 'obstacle' in config['Task']:
            assert args.obstacle_conf is not None
            config['Task']['obstacle']['postprocessor']['conf_threshold'] = args.obstacle_conf
        if 'map' in config['Task']:
            assert args.map_conf is not None
            config['Task']['map']['postprocessor']['conf_threshold'] = args.map_conf
            if 'output_seg' not in config['Task']['map']['head']:
                config['Task']['map']['head']['seg_head_type'] = 'none'

    if 'map' in config['Task'] and config['Task']['map']['head']['with_map_prior']:
        pt_prior_dim = config['Task']['map']['head']['num_pts_per_polyline'][-1] * 2
        category_prior_dim = len(config['Task']['map']['category_dict']) + 1
        type_prior_dim = config['Task']['map']['head']['max_prior_type_num'] + 1
        config['Task']['map']['head']['map_prior_dim'] = pt_prior_dim + category_prior_dim + type_prior_dim

    # add grid resolution and upsample to global config from bevformer
    view_transformation_config = config['ViewTransformation']
    bev_upsample_config = config['BevUpsample']
    grid_conf = config['Global']['grid_conf']
    grid_resolution = view_transformation_config['grid_resolution']
    grid_range = [grid_conf['xbound'][1], grid_conf['xbound'][0],
                  grid_conf['ybound'][1], grid_conf['ybound'][0]]
    grid_shape = [int(round((s - e) / r)) for s, e, r in
                  zip(grid_range[::2], grid_range[1::2], grid_resolution[:2])]
    upsample_ratio = bev_upsample_config['upsample']
    assert upsample_ratio in [1, 2, 4, 8]
    config['Global']['bev_grid_resolution'] = grid_resolution
    config['Global']['bev_upsample'] = upsample_ratio
    config['Global']['bev_size'] = [grid_shape[0] * upsample_ratio, grid_shape[1] * upsample_ratio]

    if phase == 'pack_infer':
        config['debug_infer'] = args.debug_infer


def load_yaml(yaml_file):
    if yaml_file.startswith('http'):
        response = requests.get(yaml_file, allow_redirects=True)
        content = response.content.decode("utf-8")
        config = yaml.safe_load(content)
    else:
        with open(yaml_file, "r") as infile:
            config = yaml.safe_load(infile)
        config["conf_path"] = yaml_file
    return config


def is_rank_zero():
    node_rank = int(os.getenv("RANK", 0))
    if node_rank == 0:
        local_rank = int(os.getenv("LOCAL_RANK", 0))
        return local_rank == 0
    return False


def overwrite_save_path(output_dir, config):
    config['Global']['save_path'] = output_dir


def update_config_for_pack_infer(pack_path, temporal_length, pix_format, interpolated_odometry, input_size, config):
    pack_dataset_config = {
        'pack_path': pack_path,
        'temporal_length': temporal_length,
        'pix_format': pix_format,
        'input_size': input_size,
        'interpolated_odometry': interpolated_odometry
    }
    config['Dataset']['pack_infer_dataset'] = copy.deepcopy(pack_dataset_config)
