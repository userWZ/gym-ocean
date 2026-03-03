#!/bin/bash
# =============================================================================
# 3-GPU Parallel Experiment Runner for Residual RL Paper
# =============================================================================
# Each GPU handles one task (15 experiments per task):
#   GPU 0: PathFollowing     (5 methods × 3 difficulties)
#   GPU 1: TrajectoryTracking (5 methods × 3 difficulties)
#   GPU 2: Docking           (5 methods × 3 difficulties)
#
# Usage:
#   conda activate pygpu
#   cd ~/gym-ocean
#   bash residual_rl/run_parallel_3gpu.sh          # Full run (1M steps)
#   bash residual_rl/run_parallel_3gpu.sh --quick   # Quick test (50K steps)
# =============================================================================

set -e

QUICK_FLAG=""
if [[ "$1" == "--quick" ]]; then
    QUICK_FLAG="--quick"
    echo "[MODE] Quick test (50K steps)"
else
    echo "[MODE] Full training (1M steps)"
fi

RESULTS_DIR="results/residual_rl_paper"
mkdir -p "$RESULTS_DIR"

echo "============================================"
echo "  Starting 3-GPU Parallel Experiments"
echo "  $(date)"
echo "============================================"

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
echo ""

cd "$(dirname "$0")/.."

PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 python -u residual_rl/run_paper_experiments.py \
    --task path_following --seed 42 $QUICK_FLAG \
    > "$RESULTS_DIR/gpu0_path_following.log" 2>&1 &
PID0=$!
echo "[GPU 0] PathFollowing started (PID: $PID0)"

PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=1 python -u residual_rl/run_paper_experiments.py \
    --task trajectory_tracking --seed 42 $QUICK_FLAG \
    > "$RESULTS_DIR/gpu1_trajectory_tracking.log" 2>&1 &
PID1=$!
echo "[GPU 1] TrajectoryTracking started (PID: $PID1)"

PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=2 python -u residual_rl/run_paper_experiments.py \
    --task docking --seed 42 $QUICK_FLAG \
    > "$RESULTS_DIR/gpu2_docking.log" 2>&1 &
PID2=$!
echo "[GPU 2] Docking started (PID: $PID2)"

echo ""
echo "All 3 tasks launched in parallel!"
echo "PIDs: GPU0=$PID0, GPU1=$PID1, GPU2=$PID2"
echo ""
echo "Monitor progress:"
echo "  tail -f $RESULTS_DIR/gpu0_path_following.log"
echo "  tail -f $RESULTS_DIR/gpu1_trajectory_tracking.log"
echo "  tail -f $RESULTS_DIR/gpu2_docking.log"
echo ""
echo "Quick check:"
echo "  grep 'Result:' $RESULTS_DIR/gpu*.log"
echo ""
echo "GPU utilization:"
echo "  watch -n 5 nvidia-smi"
echo ""

wait $PID0
EXIT0=$?
echo "[GPU 0] PathFollowing finished (exit code: $EXIT0) at $(date)"

wait $PID1
EXIT1=$?
echo "[GPU 1] TrajectoryTracking finished (exit code: $EXIT1) at $(date)"

wait $PID2
EXIT2=$?
echo "[GPU 2] Docking finished (exit code: $EXIT2) at $(date)"

echo ""
echo "============================================"
echo "  All experiments complete! $(date)"
echo "============================================"
echo ""
echo "Results summary:"
grep "Result:" "$RESULTS_DIR"/gpu*.log || true
echo ""
echo "Next steps:"
echo "  python residual_rl/analyze_results.py"
echo "  python residual_rl/analyze_gating.py"
