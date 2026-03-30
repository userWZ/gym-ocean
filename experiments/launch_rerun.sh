#!/usr/bin/env bash
# Launch rerun of fixed experiments across 3 GPUs in parallel.
# 8 experiments total: 6 TT (reward config fixed) + 2 Residual TF (baseline fixed).
#
# Usage:
#   cd /disk1/all_users_sed/yangwj/gym-ocean
#   bash experiments/launch_rerun.sh
#
# Monitor:
#   tail -f experiments/output/benchmark_rerun/gpu*_log.txt
#
# Quick smoke test:
#   QUICK=1 bash experiments/launch_rerun.sh

set -euo pipefail
cd "$(dirname "$0")/.."

GPUS=(0 1 2)
OUTPUT_DIR="experiments/output/benchmark_rerun"
TIMESTEPS=2000000
SEED=42

EXTRA_FLAGS=""
if [[ "${QUICK:-}" == "1" ]]; then
    EXTRA_FLAGS="--quick"
    echo ">>> QUICK smoke-test mode <<<"
fi

mkdir -p "$OUTPUT_DIR"

echo "================================================================"
echo "  Rerun Fixed Experiments — $(date)"
echo "  GPUs: ${GPUS[*]}"
echo "  Output: $OUTPUT_DIR"
echo "  Timesteps: $TIMESTEPS"
echo "================================================================"

PIDS=()
for g in "${GPUS[@]}"; do
    LOG="$OUTPUT_DIR/gpu${g}_log.txt"
    echo "  Starting GPU $g → $LOG"
    CUDA_VISIBLE_DEVICES=$g nohup python experiments/rerun_fixed_experiments.py \
        --gpu-id "$g" \
        --timesteps "$TIMESTEPS" \
        --seed "$SEED" \
        --output-dir "$OUTPUT_DIR" \
        $EXTRA_FLAGS \
        > "$LOG" 2>&1 &
    PIDS+=($!)
done

echo ""
echo "  PIDs: ${PIDS[*]}"
echo "  Monitor: tail -f $OUTPUT_DIR/gpu*_log.txt"
echo "  Check status: ps -p ${PIDS[*]} -o pid,stat,etime,cmd"
echo "================================================================"
