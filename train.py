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

# torch.set_num_threads(1)
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
os.environ["NUMEXPR_MAX_THREADS"] = str(os.cpu_count())

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True,
                        help='config file path')
    parser.add_argument('--stage', default='float', type=str, required=True,
                        help='config train stage')
    parser.add_argument('--ckpt_path', type=str, required=False)
    args = parser.parse_args()

    phase = 'training'
    config = load_config(args, phase=phase, stage=args.stage)
    runner = Runner(config)
    runner.train()
