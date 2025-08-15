#!/bin/bash

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

if [ -z "$1" ]; then
    name="bev"
else
    name="$1"
fi
echo -e "${GREEN}JOB${NC}     ${RED}$name${NC}"

export NUM_MACHINES=32
export NUM_GPUS_PER_MACHINE=8
export MAX_JOB_TIME_MINUTES=20160
export CLUSTER="carizon-a100-gpu"
# export RUN_QAT=true

export RUN_CMD='python3 train.py --config config/release/xxx.yaml --stage float'
echo -e "${GREEN}RUN_CMD${NC} ${RED}$RUN_CMD${NC}"
python3 engine/k8s_submit/submit.py --config engine/k8s_submit/k8s_config.py --cluster $CLUSTER --job-name $name
