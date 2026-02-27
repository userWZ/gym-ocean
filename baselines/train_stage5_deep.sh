#!/bin/bash
# =============================================================================
# Stage 5 深度训练脚本
# =============================================================================
# 从修复后的 Stage 4 模型继续，使用更长训练时间和更简化的环境
#
# 修改内容：
#   - 海流: moderate -> calm
#   - 障碍物: 8个 -> 6个，移动比例 0.5 -> 0.3
#   - 地形: 岩石减少，噪声降低
#   - 训练步数: 100万步

set -e

# 配置
TIMESTEPS=1000000   # 100万步

N_ENVS=8
SEED=42
ALGO=ppo

# 结果目录
RESULTS_DIR="baselines/results/terrain_following/curriculum"

# 查找最新的 Stage 4 修复后的模型
STAGE4_MODEL=$(ls -td ${RESULTS_DIR}/stage4_obstacles_ppo_20260113_22* 2>/dev/null | head -1)

if [ -z "$STAGE4_MODEL" ]; then
    echo "错误: 未找到 Stage 4 修复后的模型"
    exit 1
fi

STAGE4_BEST="${STAGE4_MODEL}/best_model.zip"
echo "=========================================="
echo "Stage 5 深度训练 (100万步)"
echo "=========================================="
echo "基础模型 (Stage 4): ${STAGE4_BEST}"
echo "训练步数: ${TIMESTEPS}"
echo ""

# Stage 5: 完整场景（简化版 + 长训练）
echo "[训练中] Stage 5 完整场景..."
echo "  - 场景: terrain_following/curriculum/stage5_full"
echo "  - 时间步: ${TIMESTEPS}"
echo "  - 预训练模型: ${STAGE4_BEST}"
echo "  - 环境调整: calm 海流, 6个障碍物, 30%移动"

python3 baselines/train.py \
    --scenario terrain_following/curriculum/stage5_full \
    --timesteps ${TIMESTEPS} \
    --n-envs ${N_ENVS} \
    --seed ${SEED} \
    --algo ${ALGO} \
    --pretrained "${STAGE4_BEST}"

# 查找新模型
STAGE5_MODEL=$(ls -td ${RESULTS_DIR}/stage5_full_ppo_* 2>/dev/null | head -1)
STAGE5_BEST="${STAGE5_MODEL}/best_model.zip"

echo ""
echo "=========================================="
echo "Stage 5 深度训练完成!"
echo "=========================================="
echo "模型路径: ${STAGE5_BEST}"
echo ""
echo "评估命令:"
echo "python baselines/evaluate.py --model ${STAGE5_BEST} --scenario terrain_following/curriculum/stage5_full --n-episodes 5 --save-plots --output-dir evaluation_plots/terrain_following/stage5_deep"
