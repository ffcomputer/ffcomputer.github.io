import model
import task.obstacle
import task.map
import task.freespace
import task.planning
import task.logic
import cv2
import os
import argparse
from util.config_util import load_config
from engine.runner import Runner

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
os.environ["NUMEXPR_MAX_THREADS"] = str(os.cpu_count())

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='', required=False,
                        help='config of eval')
    parser.add_argument('--ckpt_path', type=str, required=True,
                        help='save path of model')
    parser.add_argument('--stage', type=str, required=True,
                        help='stage')
    parser.add_argument('--obstacle_conf', type=float, nargs='+', required=False,
                        help='best confidence score searched by evaluation when training')
    parser.add_argument('--map_conf', type=float, nargs='+', required=False,
                        help='best confidence score searched by evaluation when training')
    parser.add_argument('--logic_conf', type=float, nargs='+', required=False,
                        help='best confidence score searched by evaluation when training')
    args = parser.parse_args()

    phase = 'validation'
    config = load_config(args, phase=phase, stage=args.stage)
    runner = Runner(config)
    runner.eval()
