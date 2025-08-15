#!/bin/bash
RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

if [ -z "$1" ]; then
    task_name="bev"
else
    task_name="$1"
fi
echo -e "${GREEN}JOB${NC}     ${RED}$name${NC}"

export NUM_MACHINES=48
export NUM_GPUS_PER_MACHINE=8
export MAX_JOB_TIME_SECONDS=604800
export CLUSTER="mlp-h20-perception"
# export RUN_QAT=true
if [ $CLUSTER == "mlp_bev" ] || [ $CLUSTER == "mlp_e2e" ]; then
    mlp_config_name="mlp_config_a100.py"
elif [ $CLUSTER == "mlp-h20-perception" ] || [ $CLUSTER == "mlp-h20-pnp" ]; then
    mlp_config_name="mlp_config_h20.py"
fi

export RUN_CMD='python3 train.py --config config/release/driving_o1_v2_single_frame.yaml --stage float'
echo -e "${GREEN}RUN_CMD${NC} ${RED}$RUN_CMD${NC}"
python3 engine/mlp_submit/submit.py --config engine/mlp_submit/$mlp_config_name --job-name $task_name