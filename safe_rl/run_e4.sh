#!/bin/bash
# =============================================================================
# E4: Lagrangian PPO 无课程学习
# =============================================================================
# 基于 Phase 1 L3 预训练模型，在 level3_hard 场景上训练
# Lagrangian PPO with cost_limit=5.0
# =============================================================================

set -e

cd /home/wzh/gym-ocean

PYTHON="/home/wzh/anaconda3/envs/auv/bin/python"
L3_MODEL="baselines/results/terrain_following/curriculum_v2/level3_hard_ppo_20260227_190255/best_model.zip"

echo "============================================================"
echo "E4: Lagrangian PPO (no curriculum) - $(date)"
echo "============================================================"

# 清理之前的失败结果
rm -rf safe_rl/results/E4_lagrangian_ppo_no_curriculum

$PYTHON safe_rl/train.py \
  --scenario terrain_following/curriculum_v2/level3_hard \
  --algo-config safe_rl/configs/lagrangian_ppo_v2.yaml \
  --cost-limit 5.0 \
  --timesteps 2000000 \
  --n-envs 8 \
  --seed 42 \
  --pretrained "$L3_MODEL" \
  --exp-name E4_lagrangian_ppo_no_curriculum \
  --output-dir safe_rl/results \
  --verbose 1

echo ""
echo "============================================================"
echo "E4 训练完成 - $(date)"
echo "============================================================"
