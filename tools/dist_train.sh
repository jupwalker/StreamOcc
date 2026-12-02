#!/bin/bash

CONFIG=$1
GPUS=$2

if [ -z "$CONFIG" ] || [ -z "$GPUS" ]; then
    echo "Usage: bash tools/dist_train.sh <config> <gpu_count>"
    exit 1
fi

MASTER_PORT=29502

export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1

CONFIG_NAME=$(basename "$CONFIG" .py)
WORK_DIR="work_dirs/$CONFIG_NAME"

PYTHONPATH="$(dirname "$0")/..":$PYTHONPATH \
torchrun \
    --nproc_per_node=$GPUS \
    --master_port=$MASTER_PORT \
    "$(dirname "$0")/train.py" \
    "$CONFIG" \
    --work-dir "$WORK_DIR" \
    --launcher pytorch "${@:3}"

STATUS=$?

exit $STATUS
