#!/usr/bin/env bash
# ==============================================================================
# 逐个训练全部 9 个环境的 Baseline PPO
#
# 用法：
#   bash baseline/run_all.sh                   # 完整训练
#   bash baseline/run_all.sh --quick           # 快速验证（20k 步）
# ==============================================================================

set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

TIMESTEPS_FLAG=""
if [[ "${1:-}" == "--quick" ]]; then
    TIMESTEPS_FLAG="--timesteps 20000"
    echo "== 快速验证模式（20k 步）=="
fi

ENVS=(
    PathFollowing
    Hover
    TrajectoryTracking
    Docking
    DataCollection
    TerrainFollowing
    TidalNav
    WaypointNav
    DepthTracking
)

echo ""
echo "========================================"
echo "  Baseline PPO: 逐个训练 ${#ENVS[@]} 个环境"
echo "========================================"

for ENV in "${ENVS[@]}"; do
    echo ""
    echo ">>> 训练 $ENV ..."
    python algorithms/baseline/train_single.py --env "$ENV" $TIMESTEPS_FLAG || {
        echo "  [WARN] $ENV 训练失败，继续下一个"
    }
done

echo ""
echo "========================================"
echo "  全部训练完成，开始评估"
echo "========================================"
python algorithms/baseline/evaluate_single.py --all
