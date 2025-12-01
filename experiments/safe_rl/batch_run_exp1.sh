#!/bin/bash
# Batch run script for Experiment 1 - Main Comparison
# This script runs all 15 experiments for Experiment 1:
# - PPO-Lagrangian (5 seeds)
# - PPO Unconstrained (5 seeds)
# - PPO-Penalty (5 seeds)

set -e  # Exit on error

SEEDS="42 123 456 789 1024"
CONFIG_DIR="experiments/safe_rl/configs/exp1_main"

echo "============================================================"
echo "Experiment 1 - Main Comparison"
echo "Starting batch training..."
echo "Total: 15 runs (3 methods × 5 seeds)"
echo "Estimated time: ~11 hours"
echo "============================================================"

# PPO-Lagrangian
echo ""
echo "[1/3] Running PPO-Lagrangian..."
for seed in $SEEDS; do
    echo "  - Seed $seed..."
    python3 experiments/safe_rl/train.py \
        --config ${CONFIG_DIR}/ppo_lag.yaml \
        --seed $seed
    echo "  ✓ Seed $seed completed"
done
echo "✓ PPO-Lagrangian completed (5/15)"

# PPO Unconstrained
echo ""
echo "[2/3] Running PPO Unconstrained..."
for seed in $SEEDS; do
    echo "  - Seed $seed..."
    python3 experiments/safe_rl/train.py \
        --config ${CONFIG_DIR}/ppo_unconstrained.yaml \
        --seed $seed
    echo "  ✓ Seed $seed completed"
done
echo "✓ PPO Unconstrained completed (10/15)"

# PPO-Penalty
echo ""
echo "[3/3] Running PPO-Penalty..."
for seed in $SEEDS; do
    echo "  - Seed $seed..."
    python3 experiments/safe_rl/train.py \
        --config ${CONFIG_DIR}/ppo_penalty.yaml \
        --seed $seed
    echo "  ✓ Seed $seed completed"
done
echo "✓ PPO-Penalty completed (15/15)"

echo ""
echo "============================================================"
echo "Experiment 1 completed successfully!"
echo "Results saved in: experiments/safe_rl/results/exp1_*"
echo "============================================================"
