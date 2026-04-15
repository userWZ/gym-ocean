#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate auv
cd /home/wzh/gym-ocean
export PYTHONUNBUFFERED=1
python baseline/train.py --env WaypointNav --timesteps 500000 > /tmp/wpnav_train2.log 2>&1
echo "TRAINING_DONE exit=$?" >> /tmp/wpnav_train2.log
