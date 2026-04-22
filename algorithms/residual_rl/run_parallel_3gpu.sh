#!/bin/bash
# =============================================================================
# 3-GPU Parallel Experiment Runner for Residual RL Paper
# =============================================================================
# Four-task matrix, Docking intentionally parked:
#   GPU 0: PathFollowing + Hover
#   GPU 1: TrajectoryTracking
#   GPU 2: TerrainFollowing
#
# Usage:
#   conda activate pygpu
#   cd ~/gym-ocean
#   bash algorithms/residual_rl/run_parallel_3gpu.sh          # Full run
#   bash algorithms/residual_rl/run_parallel_3gpu.sh --quick   # Quick test
# =============================================================================

set -e

QUICK_FLAG=""
if [[ "$1" == "--quick" ]]; then
    QUICK_FLAG="--quick"
    echo "[MODE] Quick test (50K steps)"
else
    echo "[MODE] Full training (1M steps)"
fi

cd "$(dirname "$0")/../.."

RESULTS_DIR="algorithms/residual_rl/result/logs"
mkdir -p "$RESULTS_DIR"

echo "============================================"
echo "  Starting 3-GPU Parallel Experiments"
echo "  $(date)"
echo "============================================"

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
echo ""

PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 python -u algorithms/residual_rl/run_paper_experiments.py \
    --task path_following hover --seeds 42 43 44 $QUICK_FLAG \
    > "$RESULTS_DIR/gpu0_path_hover.log" 2>&1 &
PID0=$!
echo "[GPU 0] PathFollowing + Hover started (PID: $PID0)"

PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=1 python -u algorithms/residual_rl/run_paper_experiments.py \
    --task trajectory_tracking --seeds 42 43 44 $QUICK_FLAG \
    > "$RESULTS_DIR/gpu1_trajectory_tracking.log" 2>&1 &
PID1=$!
echo "[GPU 1] TrajectoryTracking started (PID: $PID1)"

PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=2 python -u algorithms/residual_rl/run_paper_experiments.py \
    --task terrain_following --seeds 42 43 44 $QUICK_FLAG \
    > "$RESULTS_DIR/gpu2_terrain_following.log" 2>&1 &
PID2=$!
echo "[GPU 2] TerrainFollowing started (PID: $PID2)"

echo ""
echo "All active tasks launched in parallel!"
echo "PIDs: GPU0=$PID0, GPU1=$PID1, GPU2=$PID2"
echo ""
echo "Monitor progress:"
echo "  tail -f $RESULTS_DIR/gpu0_path_hover.log"
echo "  tail -f $RESULTS_DIR/gpu1_trajectory_tracking.log"
echo "  tail -f $RESULTS_DIR/gpu2_terrain_following.log"
echo ""
echo "Quick check:"
echo "  grep 'Result:' $RESULTS_DIR/gpu*.log"
echo ""
echo "GPU utilization:"
echo "  watch -n 5 nvidia-smi"
echo ""

wait $PID0
EXIT0=$?
echo "[GPU 0] PathFollowing + Hover finished (exit code: $EXIT0) at $(date)"

wait $PID1
EXIT1=$?
echo "[GPU 1] TrajectoryTracking finished (exit code: $EXIT1) at $(date)"

wait $PID2
EXIT2=$?
echo "[GPU 2] TerrainFollowing finished (exit code: $EXIT2) at $(date)"

echo ""
echo "============================================"
echo "  All experiments complete! $(date)"
echo "============================================"
echo ""
echo "Results summary:"
grep "Result:" "$RESULTS_DIR"/gpu*.log || true
echo ""
echo "Next steps:"
echo "  python algorithms/residual_rl/analyze_results.py"
echo "  python algorithms/residual_rl/analyze_gating.py"
