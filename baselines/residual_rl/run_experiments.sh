#!/bin/bash
# ============================================================
# Residual RL Experiment Suite
# ============================================================
#
# Run individual experiments or the full pipeline:
#   ./baselines/residual_rl/run_experiments.sh all       # full pipeline
#   ./baselines/residual_rl/run_experiments.sh collect    # data collection only
#   ./baselines/residual_rl/run_experiments.sh pretrain   # BC pre-training only
#   ./baselines/residual_rl/run_experiments.sh e1         # E1: basic comparison
#   ./baselines/residual_rl/run_experiments.sh e2         # E2: scale ablation
#   ./baselines/residual_rl/run_experiments.sh e3         # E3: PID failure
#   ./baselines/residual_rl/run_experiments.sh e4         # E4: training safety
#
# Prerequisites:
#   pip install -e ".[training]"
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON="${PYTHON:-python3}"
RESULTS_DIR="${RESULTS_DIR:-results/residual_rl}"
DATA_DIR="${DATA_DIR:-data/pid_rollouts}"
SEED=42
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "============================================================"
echo " Residual RL Experiments — $TIMESTAMP"
echo " Results: $RESULTS_DIR"
echo " Python:  $PYTHON"
echo "============================================================"

# --------------------------------------------------
# Phase 0: Collect PID baseline data
# --------------------------------------------------
collect_data() {
    echo ""
    echo ">>> Phase 0: Collecting PID baseline data"
    echo "---"

    for stage in stage1_basic stage2_slope stage3_rocky; do
        echo "  Collecting $stage ..."
        $PYTHON baselines/residual_rl/collect_pid_data.py \
            --task terrain_following \
            --config "terrain_following/curriculum/$stage" \
            --controller los_pid \
            --episodes 500 \
            --output "$DATA_DIR/terrain_${stage}.npz" \
            --seed $SEED
    done

    echo ">>> Data collection complete"
}

# --------------------------------------------------
# Phase 0.5: BC Pre-training
# --------------------------------------------------
pretrain_bc() {
    echo ""
    echo ">>> Phase 0.5: BC Pre-training"
    echo "---"

    $PYTHON baselines/residual_rl/pretrain_bc.py \
        --data "$DATA_DIR/terrain_stage3_rocky.npz" \
        --epochs 100 \
        --output "$RESULTS_DIR/bc_pretrained/bc_stage3.pt" \
        --augment-obs
}

# --------------------------------------------------
# E1: Basic Performance Comparison
#     PID vs PPO vs Residual-PPO
# --------------------------------------------------
run_e1() {
    echo ""
    echo ">>> E1: Basic Performance Comparison (PID vs PPO vs Residual)"
    echo "---"
    local E1_DIR="$RESULTS_DIR/E1_basic_comparison"

    # 1a. Train pure PPO baseline
    echo "  [E1] Training Pure PPO on stage3_rocky ..."
    $PYTHON baselines/residual_rl/train_residual.py \
        --task terrain_following \
        --config terrain_following/curriculum/stage3_rocky \
        --scale 1.0 --no-augment-obs \
        --algorithm ppo --timesteps 1000000 --n-envs 4 \
        --seed $SEED \
        --output-dir "$E1_DIR/pure_ppo"

    # 1b. Train Residual-PPO (scale=0.3)
    echo "  [E1] Training Residual-PPO (scale=0.3) on stage3_rocky ..."
    $PYTHON baselines/residual_rl/train_residual.py \
        --task terrain_following \
        --config terrain_following/curriculum/stage3_rocky \
        --scale 0.3 --augment-obs \
        --algorithm ppo --timesteps 1000000 --n-envs 4 \
        --seed $SEED \
        --output-dir "$E1_DIR/residual_ppo_s03"

    # 1c. Evaluate all three
    echo "  [E1] Evaluating all methods ..."
    local PPO_MODEL=$(find "$E1_DIR/pure_ppo" -name "best_model.zip" -type f | head -1)
    local RES_MODEL=$(find "$E1_DIR/residual_ppo_s03" -name "best_model.zip" -type f | head -1)

    $PYTHON baselines/residual_rl/evaluate_residual.py \
        --task terrain_following \
        --config terrain_following/curriculum/stage3_rocky \
        --residual-model "$RES_MODEL" \
        --pure-rl-model "$PPO_MODEL" \
        --episodes 100 --seed 0 \
        --output "$E1_DIR/e1_results.npz"

    echo ">>> E1 complete. Results in $E1_DIR"
}

# --------------------------------------------------
# E2: Residual Scale Ablation
#     scale = 0.1, 0.2, 0.3, 0.5, 1.0
# --------------------------------------------------
run_e2() {
    echo ""
    echo ">>> E2: Residual Scale Ablation"
    echo "---"
    local E2_DIR="$RESULTS_DIR/E2_scale_ablation"

    for scale in 0.1 0.2 0.3 0.5 1.0; do
        echo "  [E2] Training scale=$scale ..."
        $PYTHON baselines/residual_rl/train_residual.py \
            --task terrain_following \
            --config terrain_following/curriculum/stage3_rocky \
            --scale $scale --augment-obs \
            --algorithm ppo --timesteps 1000000 --n-envs 4 \
            --seed $SEED \
            --output-dir "$E2_DIR/scale_${scale}"
    done

    echo ">>> E2 complete. Results in $E2_DIR"
}

# --------------------------------------------------
# E3: PID Failure Scenarios
#     Test residual on challenging configs where PID degrades
# --------------------------------------------------
run_e3() {
    echo ""
    echo ">>> E3: PID Failure Scenarios"
    echo "---"
    local E3_DIR="$RESULTS_DIR/E3_pid_failure"

    # Train residual on hard stages
    for stage in stage4_complex stage5_full; do
        echo "  [E3] Training residual on $stage ..."
        $PYTHON baselines/residual_rl/train_residual.py \
            --task terrain_following \
            --config "terrain_following/curriculum/$stage" \
            --scale 0.3 --augment-obs \
            --algorithm ppo --timesteps 1500000 --n-envs 4 \
            --seed $SEED \
            --output-dir "$E3_DIR/$stage"
    done

    echo ">>> E3 complete. Results in $E3_DIR"
}

# --------------------------------------------------
# E4: Training Safety
#     Compare collision counts during training
# --------------------------------------------------
run_e4() {
    echo ""
    echo ">>> E4: Training Safety Comparison"
    echo "---"
    local E4_DIR="$RESULTS_DIR/E4_training_safety"

    # Pure PPO
    echo "  [E4] Training Pure PPO (safety baseline) ..."
    $PYTHON baselines/residual_rl/train_residual.py \
        --task terrain_following \
        --config terrain_following/curriculum/stage3_rocky \
        --scale 1.0 --no-augment-obs \
        --algorithm ppo --timesteps 500000 --n-envs 4 \
        --seed $SEED \
        --output-dir "$E4_DIR/pure_ppo"

    # Residual PPO
    echo "  [E4] Training Residual-PPO (safety comparison) ..."
    $PYTHON baselines/residual_rl/train_residual.py \
        --task terrain_following \
        --config terrain_following/curriculum/stage3_rocky \
        --scale 0.3 --augment-obs \
        --algorithm ppo --timesteps 500000 --n-envs 4 \
        --seed $SEED \
        --output-dir "$E4_DIR/residual_ppo"

    echo ">>> E4 complete. Analyse collision logs in $E4_DIR"
}

# --------------------------------------------------
# Curriculum training: stage1 → stage5
# --------------------------------------------------
run_curriculum() {
    echo ""
    echo ">>> Curriculum Training: stage1 → stage5"
    echo "---"
    local CUR_DIR="$RESULTS_DIR/curriculum"
    local PREV_MODEL=""

    for stage in stage1_basic stage2_slope stage3_rocky stage4_complex stage5_full; do
        echo "  [Curriculum] Training $stage ..."

        EXTRA_ARGS=""
        if [ -n "$PREV_MODEL" ]; then
            EXTRA_ARGS="--pretrained $PREV_MODEL"
        fi

        $PYTHON baselines/residual_rl/train_residual.py \
            --task terrain_following \
            --config "terrain_following/curriculum/$stage" \
            --scale 0.3 --augment-obs \
            --algorithm ppo --timesteps 500000 --n-envs 4 \
            --seed $SEED \
            --output-dir "$CUR_DIR/$stage" \
            $EXTRA_ARGS

        PREV_MODEL=$(find "$CUR_DIR/$stage" -name "best_model.zip" -type f | sort | tail -1)
        echo "  [Curriculum] Best model: $PREV_MODEL"
    done

    echo ">>> Curriculum training complete. Final model: $PREV_MODEL"
}

# --------------------------------------------------
# Dispatcher
# --------------------------------------------------
CMD="${1:-help}"

case "$CMD" in
    collect)   collect_data ;;
    pretrain)  pretrain_bc ;;
    e1)        run_e1 ;;
    e2)        run_e2 ;;
    e3)        run_e3 ;;
    e4)        run_e4 ;;
    curriculum) run_curriculum ;;
    all)
        collect_data
        pretrain_bc
        run_e1
        run_e2
        run_e3
        run_e4
        run_curriculum
        ;;
    help|*)
        echo ""
        echo "Usage: $0 {collect|pretrain|e1|e2|e3|e4|curriculum|all}"
        echo ""
        echo "  collect    — Collect PID baseline rollout data"
        echo "  pretrain   — BC pre-training from PID data"
        echo "  e1         — E1: PID vs PPO vs Residual-PPO"
        echo "  e2         — E2: Residual scale ablation"
        echo "  e3         — E3: PID failure scenarios"
        echo "  e4         — E4: Training safety comparison"
        echo "  curriculum — Curriculum training (stage1→stage5)"
        echo "  all        — Run full pipeline"
        ;;
esac

echo ""
echo "Done."
