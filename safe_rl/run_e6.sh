#!/bin/bash
# TP-SPO 训练启动脚本
# 使用 Phase 1 PPO 预训练模型，在 level3_hard 场景上进行安全微调

cd /home/wzh/gym-ocean

echo "=== TP-SPO Training ==="
echo "Start time: $(date)"

export CUDA_VISIBLE_DEVICES=0

nohup /home/wzh/anaconda3/envs/auv/bin/python safe_rl/train_tp_spo.py \
    --config safe_rl/configs/tp_spo_v2.yaml \
    --exp-name E6_tp_spo \
    --verbose 1 \
    > safe_rl/results/E6_tp_spo_train.log 2>&1 &

echo "PID: $!"
echo "Log: safe_rl/results/E6_tp_spo_train.log"
echo "Monitor: tail -f safe_rl/results/E6_tp_spo_train.log"
