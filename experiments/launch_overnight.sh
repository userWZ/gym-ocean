#!/bin/bash
# =============================================================================
# Overnight Benchmark — 3-GPU Parallel Launcher (GPU 3 occupied)
# =============================================================================
#
# 18 experiments: PPO/SAC/Residual × PF/TT/TF × calm/moderate
# Each GPU runs its queue sequentially; 3 queues run in parallel on GPUs 0-2.
#
# Usage:
#   conda activate pygpu
#   cd ~/gym-ocean
#   bash experiments/launch_overnight.sh              # Full run (2M steps)
#   bash experiments/launch_overnight.sh --quick       # Smoke test (1k steps)
#   bash experiments/launch_overnight.sh --timesteps 5000000  # Custom steps
#
# Monitor:
#   tail -f results/overnight_benchmark_*/gpu*.log
#   tensorboard --logdir results/overnight_benchmark_* --port 6006
#   watch -n 10 nvidia-smi
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

DATE_STR=$(date +%Y%m%d)
RESULTS_DIR="results/overnight_benchmark_${DATE_STR}"
mkdir -p "$RESULTS_DIR"

EXTRA_ARGS=""
for arg in "$@"; do
    EXTRA_ARGS="$EXTRA_ARGS $arg"
done

echo "============================================================"
echo "  Overnight Benchmark — 3-GPU Parallel (GPUs 0-2)"
echo "  $(date)"
echo "  Results: $RESULTS_DIR"
echo "  Extra args: $EXTRA_ARGS"
echo "============================================================"
echo ""

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "(nvidia-smi not available)"
echo ""

# GPU 3 is occupied (~20GB used). Run on GPUs 0-2 only (6 experiments each).
GPUS=(0 1 2)

PIDS=()
for GPU_ID in "${GPUS[@]}"; do
    LOG_FILE="${RESULTS_DIR}/gpu${GPU_ID}.log"

    echo "[GPU $GPU_ID] Launching..."

    PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$GPU_ID \
        python -u experiments/run_overnight_benchmark.py \
            --gpu-id $GPU_ID \
            --output-dir "$RESULTS_DIR" \
            --seed 42 \
            $EXTRA_ARGS \
        > "$LOG_FILE" 2>&1 &

    PIDS+=($!)
    echo "  PID: ${PIDS[-1]}, log: $LOG_FILE"
done

echo ""
echo "All ${#GPUS[@]} GPU queues launched! (GPU 3 skipped — occupied)"
echo ""
echo "Monitor:"
echo "  tail -f ${RESULTS_DIR}/gpu0.log"
echo "  tail -f ${RESULTS_DIR}/gpu1.log"
echo "  tail -f ${RESULTS_DIR}/gpu2.log"
echo ""
echo "  tensorboard --logdir ${RESULTS_DIR} --port 6006"
echo "  watch -n 10 nvidia-smi"
echo ""
echo "Waiting for all GPUs to finish..."
echo ""

FAILED=0
for i in "${!PIDS[@]}"; do
    wait ${PIDS[$i]}
    EXIT_CODE=$?
    GPU_ID=${GPUS[$i]}
    if [ $EXIT_CODE -ne 0 ]; then
        echo "[GPU $GPU_ID] FAILED (exit code: $EXIT_CODE) at $(date)"
        FAILED=$((FAILED + 1))
    else
        echo "[GPU $GPU_ID] Completed successfully at $(date)"
    fi
done

echo ""
echo "============================================================"
echo "  All experiments finished at $(date)"
if [ $FAILED -gt 0 ]; then
    echo "  WARNING: $FAILED GPU queue(s) had errors"
else
    echo "  All ${#GPUS[@]} GPU queues succeeded"
fi
echo "  Results: $RESULTS_DIR"
echo "============================================================"
echo ""
echo "Summaries:"
for GPU_ID in "${GPUS[@]}"; do
    SUMMARY="${RESULTS_DIR}/gpu${GPU_ID}_summary.json"
    if [ -f "$SUMMARY" ]; then
        echo "  GPU $GPU_ID: $(cat "$SUMMARY" | python3 -c "
import sys, json
data = json.load(sys.stdin)
ok = sum(1 for d in data if d.get('status') == 'success')
fail = len(data) - ok
total_h = sum(d.get('elapsed_s', 0) for d in data) / 3600
print(f'{ok} success, {fail} failed, {total_h:.1f}h total')
" 2>/dev/null || echo 'parse error')"
    fi
done
