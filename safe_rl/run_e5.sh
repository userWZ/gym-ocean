#!/bin/bash
# =============================================================================
# E5: CACRL 双维度课程训练（核心实验）
# =============================================================================
# 3阶段课程学习: L1(flat+loose) → L2(rocky+medium) → L3(hard+strict)
# 使用 Lagrangian PPO v2 配置
# 总训练步数: 4.5M (1M + 1.5M + 2M)
# =============================================================================

set -e

cd /home/wzh/gym-ocean

PYTHON="/home/wzh/anaconda3/envs/auv/bin/python"

echo "============================================================"
echo "E5: CACRL Curriculum Training - $(date)"
echo "============================================================"

$PYTHON safe_rl/train.py \
  --curriculum cacrl \
  --algo-config safe_rl/configs/lagrangian_ppo_v2.yaml \
  --stages-config safe_rl/configs/cacrl_v2_stages.yaml \
  --timesteps 4500000 \
  --n-envs 8 \
  --seed 42 \
  --exp-name E5_cacrl_curriculum \
  --output-dir safe_rl/results \
  --verbose 1

echo ""
echo "============================================================"
echo "E5 CACRL 训练完成 - $(date)"
echo "============================================================"
