#!/bin/bash

CONFIG=$1
CKPT=$2

set -o pipefail

if [ -z "$CONFIG" ] || [ -z "$CKPT" ]; then
    echo "Usage: bash tools/dist_test.sh <config> <checkpoint>"
    exit 1
fi

CONFIG_NAME=$(basename "$CONFIG" .py)

mkdir -p logs

LOG_FILE="logs/${CONFIG_NAME}_test.log"

python tools/test.py \
    --config "$CONFIG" \
    --checkpoint "$CKPT" \
    2>&1 | tee "$LOG_FILE"

STATUS=$?

exit $STATUS
