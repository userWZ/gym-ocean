#!/bin/bash
# =============================================================================
# 普通 RL 课程学习训练脚本
# =============================================================================
# 
# 功能：
#   - 自动执行 terrain_following 课程学习（Stage 1-5）
#   - 每个阶段使用前一阶段的最佳模型（课程迁移学习）
#   - 使用推荐的训练步数
#
# 使用：
#   ./baselines/train_curriculum.sh
#
# =============================================================================

set -e  # 遇到错误立即退出

# 配置
SEED=42
N_ENVS=8
ALGO=ppo

# 颜色输出
GREEN='\033[0;32m'
NC='\033[0m' # No Color

echo -e "${GREEN}=========================================="
echo "普通 RL 课程学习训练 (terrain_following)"
echo "=========================================="
echo "算法: PPO"
echo "课程迁移学习: 启用"
echo "推荐步数: 启用"
echo "并行环境: ${N_ENVS}"
echo "随机种子: ${SEED}"
echo "==========================================${NC}"
echo ""

# 使用 baselines/train.py 的课程学习功能
python baselines/train.py \
    --scenario-group terrain_following \
    --algo ppo \
    --n-envs ${N_ENVS} \
    --seed ${SEED} \
    --curriculum-transfer \
    --use-recommended-timesteps

echo ""
echo -e "${GREEN}=========================================="
echo "课程学习训练完成！"
echo "==========================================${NC}"
