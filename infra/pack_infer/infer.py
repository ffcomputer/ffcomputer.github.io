import yaml
import model
import task.obstacle
import task.map
import task.freespace
import task.planning
import task.logic
import cv2
import os
import argparse
from util.config_util import load_config, update_config_for_pack_infer, overwrite_save_path
from engine.runner import Runner
from dataset.pack_item_parser import PackListParser, parse_evalset_config
import json

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
os.environ["NUMEXPR_MAX_THREADS"] = str(os.cpu_count())


def summary_evalset_config(evalset_config, save_dir):
    ret = {}
    for task in evalset_config:
        ret[task] = []
        pack_list = evalset_config[task]['pack_list']
        jira_key_list = evalset_config[task]['jira_key_list']
        for pack_path, jira_key in zip(pack_list, jira_key_list):
            save_prefix = os.path.basename(pack_path).rsplit('_', 1)[0]
            ret[task].append({
                'pack_path': pack_path,
                'jira_key': jira_key,
                'pack_prefix': save_prefix
            })
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    save_path = os.path.join(save_dir, 'evalset_summary.json')
    json.dump(ret, open(save_path, 'w'), ensure_ascii=False, indent=2)

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_path', type=str, help='save path of model')
    parser.add_argument('--save_path', type=str, default='', required=False,
                        help='save ouputs of eval')
    parser.add_argument('--config', type=str, default='', required=False,
                        help='config of eval')
    parser.add_argument('--pack_path', nargs='+', type=str, help='file path of pack')
    parser.add_argument('--pack_infer_config', type=str, default=None,
                        help='')
    parser.add_argument('--evalset_config', type=str,
                        help='pack eval set config, when pack_path is not none, THIS ARG WILL BE INVALID')
    parser.add_argument('--output_dir', type=str, help='pack infer output path(viz and output json)',
                        default='./pack_results')
    parser.add_argument('--stage', type=str, required=True, help='config train stage')
    parser.add_argument('--temporal_length', type=int, default=1, help='temporal length of input')
    parser.add_argument('--pix_format', type=str, default='rgb', help='image format')
    parser.add_argument('--interpolated_odometry', type=float, default=False, required=False,
                        help='interpolated_odometry')
    parser.add_argument('--debug_infer', type=str, default=True, required=False,
                        help='debug mode for pack infer')
    parser.add_argument('--obstacle_conf', type=float, nargs='+', required=False,
                        help='best confidence score searched by evaluation when training')
    parser.add_argument('--map_conf', type=float, nargs='+', required=False,
                        help='best confidence score searched by evaluation when training')
    parser.add_argument('--logic_conf', type=float, nargs='+', required=False,
                        help='best confidence score searched by evaluation when training')
    args = parser.parse_args()
    return args

def main(args):
    model_name = os.path.basename(args.ckpt_path)

    if args.evalset_config == None and args.pack_path == None:
        raise ValueError("Must assign either pack_path (xx.pack) or evalset_config (xx.yaml)")

    phase = 'pack_infer'
    if args.pack_infer_config:
        update_evalset_config = yaml.load(open(args.pack_infer_config), Loader=yaml.FullLoader)
        for task, pack_info in update_evalset_config.items():
            for item in pack_info:
                pack_path, jira_key, pack_prefix = item['pack_path'], item['jira_key'], item['pack_prefix']
                print('Infer pack:', pack_path, ', JIRA key:', jira_key)
                config = load_config(args, phase=phase, stage=args.stage)
                input_size = config['Global']['raw_size']
                update_config_for_pack_infer(pack_path, args.temporal_length, args.pix_format, args.interpolated_odometry,
                                            input_size, config)
                pack_name = pack_path.split('/')[-2]
                save_dir = os.path.join(args.output_dir, model_name, task, pack_name, pack_prefix)
                os.makedirs(save_dir, exist_ok=True)
                print(f"save dir:{save_dir}")
                overwrite_save_path(save_dir, config)
                runner = Runner(config)
                runner.predict()
        return

    if args.pack_path:
        updated_pack_list = PackListParser.parse(args.pack_path)
        update_evalset_config = dict(all_task=updated_pack_list)
    elif args.evalset_config:
        evalset_config = yaml.load(open(args.evalset_config), Loader=yaml.FullLoader)
        update_evalset_config = parse_evalset_config(evalset_config)
    save_dir = os.path.join(args.output_dir, model_name)
    summary_evalset_config(update_evalset_config, save_dir)
    for task, pack_info in update_evalset_config.items():
        for pack_path, jira_key in zip(pack_info['pack_list'], pack_info['jira_key_list']):
            print('Infer pack:', pack_path, ', JIRA key:', jira_key)
            config = load_config(args, phase=phase, stage=args.stage)
            input_size = config['Global']['raw_size']
            update_config_for_pack_infer(pack_path, args.temporal_length, args.pix_format, args.interpolated_odometry,
                                         input_size, config)
            pack_name = pack_path.split('/')[-2]
            save_dir = os.path.join(args.output_dir, model_name, task, pack_name)
            os.makedirs(save_dir, exist_ok=True)
            print(f"save dir:{save_dir}")
            overwrite_save_path(save_dir, config)
            runner = Runner(config)
            runner.predict()

if __name__ == '__main__':
    args = get_args()
    main(args)

