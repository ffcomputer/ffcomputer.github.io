#!/bin/bash

export PYTHONPATH=`pwd`:$PYTHONPATH
python3 generate_anchor.py --config ./config/experiment/config_single_frame_obstacle_sparse4d_dev.yaml --task obstacle
