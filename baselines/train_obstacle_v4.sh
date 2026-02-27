#!/bin/bash
# =============================================================================
# 障碍物躲避训练 v4 - 修复 tracking 奖励参数
# =============================================================================
# 修复内容:
#   - k_cross_track: 0.01 → 0.5 (提高横向误差惩罚)
#   - k_progress: 0.0 → 5.0 (添加前进奖励)
# 
# 预期效果: 智能体学会在避障的同时前进完成任务

set -e
cd /Users/wangzihao/Projects/gym_ocean

# 使用 Stage 3 作为基础模型
BASE_MODEL="baselines/results/terrain_following/curriculum/stage3_rocky_ppo_20260113_164836/best_model.zip"

echo "=========================================="
echo "障碍物躲避训练 v4 - 修复 tracking 奖励"
echo "=========================================="
echo "修复内容:"
echo "  - k_cross_track: 0.01 → 0.5"
echo "  - k_progress: 0.0 → 5.0"
echo "=========================================="

# Stage 4: 地形 + 障碍物 (800K 步)
echo ""
echo "[Stage 4] 地形 + 障碍物训练..."
conda run -n auv-sb3 python3 baselines/train.py \
    --scenario terrain_following/curriculum/stage4_obstacles \
    --timesteps 800000 \
    --n-envs 8 \
    --seed 42 \
    --algo ppo \
    --pretrained "$BASE_MODEL" \
    --curriculum-lr 0.0001

# 获取 Stage 4 模型路径
STAGE4_MODEL=$(ls -td baselines/results/terrain_following/curriculum/stage4_obstacles_ppo_* | head -1)/best_model.zip

# Stage 5: 完整场景 (1.2M 步)
echo ""
echo "[Stage 5] 完整场景训练..."
conda run -n auv-sb3 python3 baselines/train.py \
    --scenario terrain_following/curriculum/stage5_full \
    --timesteps 1200000 \
    --n-envs 8 \
    --seed 42 \
    --algo ppo \
    --pretrained "$STAGE4_MODEL" \
    --curriculum-lr 0.0001

echo ""
echo "=========================================="
echo "训练完成！"
echo "=========================================="
