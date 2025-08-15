#!/bin/bash

export NUM_MACHINES=1
export NUM_GPUS_PER_MACHINE=1
export CUDA_VISIBLE_DEVICES=0

python3 train.py --config ./config/config_dev.yaml --stage float
# python3 eval.py --ckpt_path /home/users/your_name/xxxx --obstacle_conf x x x x x --map_conf x x x x x --stage float
