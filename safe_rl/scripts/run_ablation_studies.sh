#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="/home/wzh/anaconda3/envs/auv/bin/python"

cd "${REPO_ROOT}"

echo "Starting ablation studies..."
echo "E6a: no_predictive cost"
nohup "${PYTHON_BIN}" safe_rl/train_tp_spo_ablation.py \
  --ablation-type no_predictive --timesteps 600000 \
  > safe_rl/results/E6a_ablation_no_predictive.log 2>&1 &
echo "PID: $!"
sleep 2

echo "E6b: no_dual_critic"
nohup "${PYTHON_BIN}" safe_rl/train_tp_spo_ablation.py \
  --ablation-type no_dual_critic --timesteps 600000 \
  > safe_rl/results/E6b_ablation_no_dual_critic.log 2>&1 &
echo "PID: $!"
sleep 2

echo "E6c: fixed_clearance"
nohup "${PYTHON_BIN}" safe_rl/train_tp_spo_ablation.py \
  --ablation-type fixed_clearance --timesteps 600000 \
  > safe_rl/results/E6c_ablation_fixed_clearance.log 2>&1 &
echo "PID: $!"
sleep 2

echo "E6d: no_gradient"
nohup "${PYTHON_BIN}" safe_rl/train_tp_spo_ablation.py \
  --ablation-type no_gradient --timesteps 600000 \
  > safe_rl/results/E6d_ablation_no_gradient.log 2>&1 &
echo "PID: $!"

echo ""
echo "All tasks started. Check logs:"
echo "  tail -f safe_rl/results/E6a_ablation_no_predictive.log"
echo "  tail -f safe_rl/results/E6b_ablation_no_dual_critic.log"
echo "  tail -f safe_rl/results/E6c_ablation_fixed_clearance.log"
echo "  tail -f safe_rl/results/E6d_ablation_no_gradient.log"
