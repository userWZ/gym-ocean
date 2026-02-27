#!/bin/bash
# =============================================================================
# 课程学习修复训练脚本 - Stage 4 & 5
# =============================================================================
# 从已成功的 Stage 3 模型继续，使用调整后的参数训练 Stage 4 和 Stage 5
#
# Stage 4 修复: 添加 min_reward, 降低地形难度, 调整奖励权重(增加避障权重)
# Stage 5 修复: 同上

set -e

# 配置
TIMESTEPS_STAGE4=600000
TIMESTEPS_STAGE5=600000

N_ENVS=8
SEED=42
ALGO=ppo

# 结果目录
RESULTS_DIR="baselines/results/terrain_following/curriculum"

# 查找最新的 Stage 3 模型 (应该存在)
STAGE3_MODEL=$(ls -td ${RESULTS_DIR}/stage3_rocky_ppo_* 2>/dev/null | head -1)

if [ -z "$STAGE3_MODEL" ]; then
    echo "错误: 未找到 Stage 3 模型 (stage3_rocky_ppo_*)，请先运行前面的课程。"
    exit 1
fi

STAGE3_BEST="${STAGE3_MODEL}/best_model.zip"
echo "=========================================="
echo "课程学习 Stage 4-5 重新训练"
echo "=========================================="
echo "基础模型 (Stage 3): ${STAGE3_BEST}"
echo ""

# Stage 4: 地形 + 障碍物 (重新训练)
echo "[Stage 4/5] 重新训练地形+障碍物..."
echo "  - 场景: terrain_following/curriculum/stage4_obstacles"
echo "  - 时间步: ${TIMESTEPS_STAGE4}"
echo "  - 预训练模型: ${STAGE3_BEST}"

python3 baselines/train.py \
    --scenario terrain_following/curriculum/stage4_obstacles \
    --timesteps ${TIMESTEPS_STAGE4} \
    --n-envs ${N_ENVS} \
    --seed ${SEED} \
    --algo ${ALGO} \
    --pretrained "${STAGE3_BEST}"

# 查找 Stage 4 最新模型
STAGE4_MODEL=$(ls -td ${RESULTS_DIR}/stage4_obstacles_ppo_* 2>/dev/null | head -1)
STAGE4_BEST="${STAGE4_MODEL}/best_model.zip"
echo "Stage 4 完成: ${STAGE4_BEST}"
echo ""

# Stage 5: 完整场景 (重新训练)
echo "[Stage 5/5] 重新训练完整场景..."
echo "  - 场景: terrain_following/curriculum/stage5_full"
echo "  - 时间步: ${TIMESTEPS_STAGE5}"
echo "  - 预训练模型: ${STAGE4_BEST}"

python3 baselines/train.py \
    --scenario terrain_following/curriculum/stage5_full \
    --timesteps ${TIMESTEPS_STAGE5} \
    --n-envs ${N_ENVS} \
    --seed ${SEED} \
    --algo ${ALGO} \
    --pretrained "${STAGE4_BEST}"

# 查找 Stage 5 最新模型
STAGE5_MODEL=$(ls -td ${RESULTS_DIR}/stage5_full_ppo_* 2>/dev/null | head -1)
STAGE5_BEST="${STAGE5_MODEL}/best_model.zip"

echo ""
echo "=========================================="
echo "修复后续训练完成!"
echo "模型路径:"
echo "Stage 4 (New): ${STAGE4_BEST}"
echo "Stage 5 (New): ${STAGE5_BEST}"
