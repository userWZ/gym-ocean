#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate auv
cd /home/wzh/gym-ocean
export PYTHONUNBUFFERED=1
python baseline/evaluate.py --env WaypointNav --viz > /tmp/wpnav_eval.log 2>&1
echo "EVAL_DONE exit=$?" >> /tmp/wpnav_eval.log
