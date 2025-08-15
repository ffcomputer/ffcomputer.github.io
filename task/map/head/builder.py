from util.registry import Registry

MAPHEAD = Registry("maphead")


def build_map_head(vcs_range, attributes, config):
    sparse_head_type = config['Task']['map']['head']['sparse_head_type']
    sparse_head_obj = MAPHEAD.get(sparse_head_type)
    sparse_head_ins = sparse_head_obj(vcs_range, attributes, config)

    seg_head_type = config['Task']['map']['head']['seg_head_type']
    if seg_head_type.lower() == 'none':
        seg_head_ins = None
    else:
        seg_head_obj = MAPHEAD.get(seg_head_type)
        seg_head_ins = seg_head_obj(vcs_range, attributes, config)

    return sparse_head_ins, seg_head_ins
