#!/bin/bash

export NUM_MACHINES=1
export NUM_GPUS_PER_MACHINE=1
export CUDA_VISIBLE_DEVICES=0

export PYTHONPATH=$(dirname "$0"):$PYTHONPATH

ckpt_path="/horizon-bucket/carizon_perception_model/Bev/VW_algorithm/02_perception/03_data_model/yuechao.xie/v8_parking_temporal_20250216_232909/models"
output_dir="../pack_results"
task="obstacle map"
obstacle_conf="0.31 0.28 0.32 0.32 0.28 0.25 0.25 0.25 0.25 0.25 0.25 0.24"
map_conf="0.35 0.34 0.38 0.44 0.4 0.3 0.3"
stage="float"
evalset_config="./dataset/config/parking_badcase_evalset_info.yaml"


python3 infra/pack_infer/infer.py --ckpt_path $ckpt_path \
    --output_dir $output_dir \
    --stage $stage \
    --temporal_length 1 \
    --obstacle_conf $obstacle_conf \
    --evalset_config $evalset_config \
    --map_conf $map_conf
