#!/usr/bin/env bash
set -euo pipefail

source ~/anaconda3/etc/profile.d/conda.sh
conda activate auv
cd "$(git rev-parse --show-toplevel)"
export PYTHONUNBUFFERED=1

MODEL_DIR="$(ls -dt algorithms/baseline/output/waypoint_nav/default_ppo_* 2>/dev/null | head -n 1 || true)"
if [[ -z "${MODEL_DIR}" ]]; then
    echo "未找到 WaypointNav baseline 模型目录，请先运行 _run_train.sh" > /tmp/wpnav_eval.log
    exit 1
fi

python algorithms/baseline/evaluate.py \
    --model-dir "${MODEL_DIR}" \
    --scenario waypoint_nav/default \
    --n-episodes 5 \
    --save-plots \
    --output-dir algorithms/baseline/result/waypoint_nav/latest_eval \
    > /tmp/wpnav_eval.log 2>&1

echo "EVAL_DONE exit=$?" >> /tmp/wpnav_eval.log
