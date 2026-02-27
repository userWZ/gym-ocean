#!/bin/bash
# =============================================================================
# 修复后的课程学习训练脚本
# =============================================================================
# 使用修复后的 Stage 1 模型作为基础，逐阶段训练
# 
# 修复内容：
#   - Stage 1: min_reward=-3000, 调整奖励权重
#   - Stage 2: min_reward=-3000, 调整奖励权重
#   - 使用迁移学习，每阶段继承上一阶段的模型

set -e

# 配置
TIMESTEPS_STAGE1=400000    # Stage 1 已完成
TIMESTEPS_STAGE2=300000
TIMESTEPS_STAGE3=350000
TIMESTEPS_STAGE4=450000
TIMESTEPS_STAGE5=550000

N_ENVS=8
SEED=42
ALGO=ppo

# 结果目录
RESULTS_DIR="baselines/results/terrain_following/curriculum"

# Stage 1 修复后的模型路径（已训练完成）
STAGE1_MODEL=$(ls -td ${RESULTS_DIR}/stage1_basic_ppo_20260113_* 2>/dev/null | head -1)

if [ -z "$STAGE1_MODEL" ]; then
    echo "错误: 未找到 Stage 1 修复后的模型"
    exit 1
fi

STAGE1_BEST="${STAGE1_MODEL}/best_model.zip"
echo "=========================================="
echo "课程学习训练 (修复版)"
echo "=========================================="
echo "Stage 1 模型: ${STAGE1_BEST}"
echo ""

# Stage 2: 斜坡地形（使用 Stage 1 模型初始化）
echo "[Stage 2/5] 训练斜坡地形..."
echo "  - 场景: terrain_following/curriculum/stage2_slope"
echo "  - 时间步: ${TIMESTEPS_STAGE2}"
echo "  - 预训练模型: ${STAGE1_BEST}"

python3 baselines/train.py \
    --scenario terrain_following/curriculum/stage2_slope \
    --timesteps ${TIMESTEPS_STAGE2} \
    --n-envs ${N_ENVS} \
    --seed ${SEED} \
    --algo ${ALGO} \
    --pretrained "${STAGE1_BEST}"

# 查找 Stage 2 最新模型
STAGE2_MODEL=$(ls -td ${RESULTS_DIR}/stage2_slope_ppo_* 2>/dev/null | head -1)
STAGE2_BEST="${STAGE2_MODEL}/best_model.zip"
echo "Stage 2 完成: ${STAGE2_BEST}"
echo ""

# Stage 3: 复杂地形
echo "[Stage 3/5] 训练复杂地形..."
echo "  - 场景: terrain_following/curriculum/stage3_rocky"
echo "  - 时间步: ${TIMESTEPS_STAGE3}"
echo "  - 预训练模型: ${STAGE2_BEST}"

python3 baselines/train.py \
    --scenario terrain_following/curriculum/stage3_rocky \
    --timesteps ${TIMESTEPS_STAGE3} \
    --n-envs ${N_ENVS} \
    --seed ${SEED} \
    --algo ${ALGO} \
    --pretrained "${STAGE2_BEST}"

# 查找 Stage 3 最新模型
STAGE3_MODEL=$(ls -td ${RESULTS_DIR}/stage3_rocky_ppo_* 2>/dev/null | head -1)
STAGE3_BEST="${STAGE3_MODEL}/best_model.zip"
echo "Stage 3 完成: ${STAGE3_BEST}"
echo ""

# Stage 4: 地形 + 障碍物
echo "[Stage 4/5] 训练地形+障碍物..."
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

# Stage 5: 完整场景
echo "[Stage 5/5] 训练完整场景..."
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
echo "课程学习完成!"
echo "=========================================="
echo "Stage 1 (基础): ${STAGE1_BEST}"
echo "Stage 2 (斜坡): ${STAGE2_BEST}"
echo "Stage 3 (复杂): ${STAGE3_BEST}"
echo "Stage 4 (避障): ${STAGE4_BEST}"
echo "Stage 5 (完整): ${STAGE5_BEST}"
echo ""
echo "最终模型: ${STAGE5_BEST}"
