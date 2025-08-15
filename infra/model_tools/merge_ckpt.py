import argparse
import torch
import os

def get_sub_net_name(layer_name):
    sub_net_name = layer_name.split('.')[1]
    return sub_net_name

def compare_params(sub_nets, state_dict1, state_dict2):
    all_same = True
    print("========================================")
    for key, value in state_dict1.items():
        sub_net_name = get_sub_net_name(key)
        if sub_net_name in sub_nets:
            assert(key in state_dict2)
            value2 = state_dict2[key]
            if torch.allclose(value, value2, rtol=1e-03):
                print(f"SAME {key}")
            else:
                print(f"DIFF {key} : {torch.sum(value - value2)}")
                all_same = False
                break
    return all_same


def get_sub_nets(state_dict):
    sub_net = set()
    for layer_name in state_dict:
        sub_net_name = get_sub_net_name(layer_name)
        if sub_net_name not in sub_net:
            sub_net.add(sub_net_name)
    return sub_net

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_model_path', type=str, required=False, default='',
                        help='')
    parser.add_argument('--planning_path', type=str, required=False, default='',
                        help='')
    parser.add_argument('--guideline_path', type=str, required=False, default='',
                        help='')
    parser.add_argument('--save_path', type=str, required=False, default='',
                        help='')
    args = parser.parse_args()
    return args

def merge_two_model(args, log=False):
    base_model = torch.load(args.base_model_path, map_location=torch.device('cpu'))
    model1 = torch.load(args.planning_path, map_location=torch.device('cpu'))
    
    if "state_dict" in base_model:
        base_model = base_model['state_dict']
    if "state_dict" in model1:
        model1 = model1['state_dict']

    base_model_sub_nets = get_sub_nets(base_model)
    model1_sub_nets = get_sub_nets(model1)

    common_sub_nets = base_model_sub_nets & model1_sub_nets
    base_model_unique_nets = base_model_sub_nets - common_sub_nets
    model1_unique_nets = model1_sub_nets - common_sub_nets
    if log:
        print(f"common_sub_nets: {common_sub_nets}")
        print(f"base_model_unique_nets: {base_model_unique_nets}")
        print(f"model1_unique_nets: {model1_unique_nets}")

    new_state_dict = {}
    merge_state_dict = [base_model, model1]
    merge_subnets_config = [
        ['bev_upsample', 'bev_encoder', 'backbone_group0', 'backbone_group2', 'neck_group0', 'backbone_group1', 'temporal', 'view_transformation', 'neck_group2', 'neck_group1', 'freespace_head', 'map_head', 'obstacle_head'],
        ['planning_head']
    ]
    assert(len(merge_state_dict) == len(merge_subnets_config))
    for state_dict, subnet_name in zip(merge_state_dict, merge_subnets_config):
        for layer_name, value in state_dict.items():
            name = get_sub_net_name(layer_name)
            if name in subnet_name:
                new_state_dict.update({layer_name : value})
    merge_sub_nets = get_sub_nets(new_state_dict)
    if log:
        print(f"merge_sub_nets: {merge_sub_nets}")
    # 检查两个方面，
    # 一个是不同模型的共有部分参数是否完全一致，这个是避免训练的时候没有正确冻结参数
    is_same1 = compare_params(common_sub_nets, base_model, model1)
    print(f"common net is all same: {is_same1}")
    # 另外一个是检查拼接之后的模型各个部分和原来的模型参数是否一致，避免拼接错误
    all_is_same = True
    for state_dict, subnet_name in zip(merge_state_dict, merge_subnets_config):
        is_same = compare_params(subnet_name, state_dict, new_state_dict)
        all_is_same = all_is_same and is_same
    print(f"unique net is all same:{all_is_same}")

    torch.save(new_state_dict, args.save_path)

def merge_three_model(args, log=False):
    base_model = torch.load(args.base_model_path, map_location=torch.device('cpu'))
    model1 = torch.load(args.planning_path, map_location=torch.device('cpu'))
    model2 = torch.load(args.guideline_path, map_location=torch.device('cpu'))
    if "state_dict" in base_model:
        base_model = base_model['state_dict']
    if "state_dict" in model1:
        model1 = model1['state_dict']
    if "state_dict" in base_model:
        model2 = model2['state_dict']

    base_model_sub_nets = get_sub_nets(base_model)
    model1_sub_nets = get_sub_nets(model1)
    model2_sub_nets = get_sub_nets(model2)

    common_sub_nets = base_model_sub_nets & model1_sub_nets & model2_sub_nets
    base_model_uqniue_nets = base_model_sub_nets - common_sub_nets
    model1_uqniue_nets = model1_sub_nets - common_sub_nets
    model2_unique_nets = model2_sub_nets - common_sub_nets
    if log:
        print(f"common_sub_nets: {common_sub_nets}")
        print(f"base_model_uqniue_nets: {base_model_uqniue_nets}")
        print(f"model1_uqniue_nets: {model1_uqniue_nets}")
        print(f"model2_unique_nets: {model2_unique_nets}")

    new_state_dict = {}
    merge_state_dict = [base_model, model1, model2]
    merge_subnets_config = [
        [
            'backbone_group0', 
            'backbone_group2', 
            'backbone_group1', 
            'neck_group0', 
            'neck_group2', 
            'neck_group1', 
            'view_transformation', 
            'temporal',
            'bev_upsample', 
            'bev_encoder', 
            'freespace_head', 
            'map_head', 
            'obstacle_head'
        ],
        ['planning_head'],
        ['logic_head'],
    ]
    assert(len(merge_state_dict) == len(merge_subnets_config))
    for state_dict, subnet_name in zip(merge_state_dict, merge_subnets_config):
        for layer_name, value in state_dict.items():
            name = get_sub_net_name(layer_name)
            if name in subnet_name:
                new_state_dict.update({layer_name : value})
    merge_sub_nets = get_sub_nets(new_state_dict)
    if log:
        print(f"merge_sub_nets: {merge_sub_nets}")
    # 检查两个方面，
    # 一个是不同模型的共有部分参数是否完全一致，这个是避免训练的时候没有正确冻结参数
    is_same1 = compare_params(common_sub_nets, base_model, model1)
    is_same2= compare_params(common_sub_nets, base_model, model2)
    all_same = is_same1 and is_same2
    print(f"common net is all same: {all_same}")
    # 另外一个是检查拼接之后的模型各个部分和原来的模型参数是否一致，避免拼接错误
    all_is_same = True
    for state_dict, subnet_name in zip(merge_state_dict, merge_subnets_config):
        is_same = compare_params(subnet_name, state_dict, new_state_dict)
        all_is_same = all_is_same and is_same
    print(f"unique net is all same:{all_is_same}")

    torch.save(new_state_dict, args.save_path)

def main(args, log=True):
    if not os.path.exists(args.guideline_path):
        merge_two_model(args, log=log)
    else:
        merge_three_model(args, log=log)

def set_args(args):
    args.base_model_path='bev_o1_v2_0_0_stage1_release_qat_20250519_135648/models/model/step_012000.ckpt'
    args.planning_path='o1_planning_release_stage2_qat_finetune_20250522_215521/models/model/qat/step-11604.ckpt'
    args.guideline_path = 'o1_logic_release_stage2_qat_20250522_210337/models/model/qat/step-5802.ckpt'
    args.save_path="all_task_release_version_exp1_stage2_qat.ckpt"
    return args

if __name__ == "__main__":
    # guideline_path 不存在的时候合并两个模型，存在时合并三个模型
    args = get_args()
    set_args(args)
    main(args)