#!/usr/bin/env bash
set -euo pipefail

source ~/anaconda3/etc/profile.d/conda.sh
conda activate auv
cd "$(git rev-parse --show-toplevel)"
export PYTHONUNBUFFERED=1

python algorithms/baseline/train.py \
    --scenario waypoint_nav/default \
    --timesteps 500000 \
    > /tmp/wpnav_train2.log 2>&1

echo "TRAINING_DONE exit=$?" >> /tmp/wpnav_train2.log
