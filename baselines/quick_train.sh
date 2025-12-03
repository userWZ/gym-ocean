#!/bin/bash
#
# Quick training script for Curriculum scenarios
#
# Usage:
#   ./quick_train.sh              # Train all stages
#   ./quick_train.sh beginner     # Train single stage
#   ./quick_train.sh expert 8     # Train stage with custom n_envs
#

set -e

cd "$(dirname "$0")/.."

STAGE=${1:-""}
N_ENVS=${2:-4}
SEED=${3:-42}

echo "========================================"
echo "Curriculum Training - Quick Start"
echo "========================================"
echo "Project root: $(pwd)"
echo "Parallel envs: $N_ENVS"
echo "Random seed: $SEED"
echo "========================================"

if [ -z "$STAGE" ]; then
    # Train all stages
    echo "Training ALL curriculum stages with recommended timesteps (x10):"
    echo "  - beginner:       1,000,000 steps"
    echo "  - intermediate:   2,000,000 steps"
    echo "  - proficient:     3,000,000 steps"
    echo "  - advanced:       5,000,000 steps"
    echo "  - expert:         8,000,000 steps"
    echo "  Total:           19,000,000 steps"
    echo ""

    python baselines/quick_train.py \
        --n_envs $N_ENVS \
        --seed $SEED \
        --continue-on-error
else
    # Train single stage
    echo "Training single stage: $STAGE"
    echo ""

    python baselines/quick_train.py \
        --stage $STAGE \
        --n_envs $N_ENVS \
        --seed $SEED
fi

echo ""
echo "========================================"
echo "Training completed!"
echo "========================================"
echo ""
echo "To view training progress:"
echo "  tensorboard --logdir baselines/results"
echo ""
echo "To evaluate a trained model:"
echo "  python baselines/evaluate_scenarios.py --model-dir baselines/results/<dir> --scenario-group curriculum"
echo ""
