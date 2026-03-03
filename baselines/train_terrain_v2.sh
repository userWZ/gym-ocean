#!/bin/bash
# =============================================================================
# 地形跟踪 v2 课程学习训练脚本
# =============================================================================
# 
# 使用方式:
#   chmod +x baselines/train_terrain_v2.sh
#   bash baselines/train_terrain_v2.sh
#
# 特点:
#   - 3 阶段课程（Level 1/2/3）
#   - 模型迁移 + 推荐步数
#   - v2 超参数（128×128 网络，gamma=0.995）
#   - 16 个并行环境
#
# 预计总训练时间: ~4.5M 步 (Level 1: 1M + Level 2: 1.5M + Level 3: 2M)

set -e

echo "=================================================================="
echo "  地形跟踪 v2 课程学习训练"
echo "  日期: $(date)"
echo "=================================================================="
echo ""
echo "课程阶段:"
echo "  Level 1 (基础平坦):    1,000,000 步"
echo "  Level 2 (斜坡+岩石):   1,500,000 步"
echo "  Level 3 (复杂+海流):   2,000,000 步"
echo "  总计:                  4,500,000 步"
echo ""
echo "v2 改进:"
echo "  ✅ 观测空间 243→28 维（前视地形剖面）"
echo "  ✅ 奖励函数 7→4 组件（连续势能场）"
echo "  ✅ 禁用 min_reward 终止"
echo "  ✅ 碰撞缓冲（3 次机会）"
echo "  ✅ 网络 [128,128]，gamma=0.995"
echo "=================================================================="
echo ""

# 训练命令
python baselines/train.py \
    --scenario-group terrain_following_v2 \
    --algo ppo \
    --config baselines/configs/ppo_v2.yaml \
    --curriculum-transfer \
    --use-recommended-timesteps \
    --n-envs 16 \
    --seed 42 \
    --continue-on-error

echo ""
echo "=================================================================="
echo "  训练完成！"
echo "=================================================================="
