#!/bin/bash
# =============================================================================
# 避障优化训练脚本 v3
# =============================================================================
# 改进内容：
#   1. 改进避障奖励函数（正向奖励 + 碰撞大惩罚 + 前方扇区关注）
#   2. 扩大声纳范围和视野
#   3. 更长的训练步数
#   4. 从 Stage 3 重新开始（因为奖励函数改变了）

set -e

# 配置
TIMESTEPS_STAGE4=800000    # 80万步
TIMESTEPS_STAGE5=1200000   # 120万步

N_ENVS=8
SEED=42
ALGO=ppo

# 结果目录
RESULTS_DIR="baselines/results/terrain_following/curriculum"

# 查找 Stage 3 模型（奖励函数改变，需要从 Stage 3 重新开始）
STAGE3_MODEL=$(ls -td ${RESULTS_DIR}/stage3_rocky_ppo_* 2>/dev/null | head -1)

if [ -z "$STAGE3_MODEL" ]; then
    echo "错误: 未找到 Stage 3 模型"
    exit 1
fi

STAGE3_BEST="${STAGE3_MODEL}/best_model.zip"
echo "=========================================="
echo "避障优化训练 v3"
echo "=========================================="
echo "基础模型 (Stage 3): ${STAGE3_BEST}"
echo "改进内容:"
echo "  - 避障奖励: 正向奖励 + 碰撞惩罚(-100) + 前方扇区关注"
echo "  - 声纳: 范围30m, 视野160°x120°, 分辨率21x15"
echo "  - Stage 4: ${TIMESTEPS_STAGE4} 步"
echo "  - Stage 5: ${TIMESTEPS_STAGE5} 步"
echo ""

# Stage 4: 地形 + 障碍物
echo "[Stage 4] 训练地形+障碍物 (改进版)..."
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
echo "[Stage 5] 训练完整场景 (改进版)..."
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
echo "避障优化训练 v3 完成!"
echo "=========================================="
echo "Stage 4: ${STAGE4_BEST}"
echo "Stage 5: ${STAGE5_BEST}"
echo ""
echo "评估命令:"
echo "conda run -n auv-sb3 python baselines/evaluate.py --model ${STAGE5_BEST} --scenario terrain_following/curriculum/stage5_full --n-episodes 10 --save-plots --output-dir evaluation_plots/terrain_following/stage5_v3"
