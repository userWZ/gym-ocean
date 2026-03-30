#!/bin/bash
# ============================================================
# Residual RL Experiment Suite (Multi-Task Version)
# ============================================================
#
# Run individual experiments or the full pipeline:
#   ./residual_rl/run_experiments.sh all       # full pipeline
#   ./residual_rl/run_experiments.sh collect    # data collection only
#   ./residual_rl/run_experiments.sh pretrain   # BC pre-training only
#   ./residual_rl/run_experiments.sh e1         # E1: basic comparison (PathFollowing)
#   ./residual_rl/run_experiments.sh e2         # E2: multi-task generalization
#   ./residual_rl/run_experiments.sh e3         # E3: adaptive blending ablation
#   ./residual_rl/run_experiments.sh e4         # E4: warm-start comparison
#   ./residual_rl/run_experiments.sh e5         # E5: robustness test
#   ./residual_rl/run_experiments.sh e6         # E6: gating analysis
#
# Prerequisites:
#   pip install -e ".[training]"
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON="${PYTHON:-python3}"
RESULTS_DIR="${RESULTS_DIR:-results/residual_rl}"
DATA_DIR="${DATA_DIR:-data/pid_rollouts}"
SEED=42
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "============================================================"
echo " Residual RL Multi-Task Experiments — $TIMESTAMP"
echo " Results: $RESULTS_DIR"
echo " Python:  $PYTHON"
echo "============================================================"

# --------------------------------------------------
# Phase 0: Collect PID baseline data (all tasks)
# --------------------------------------------------
collect_data() {
    echo ""
    echo ">>> Phase 0: Collecting PID baseline data"
    echo "---"

    # PathFollowing
    echo "  Collecting PathFollowing (beginner) ..."
    $PYTHON residual_rl/collect_pid_data.py \
        --task path_following \
        --config path_following/curriculum/beginner \
        --controller pid --episodes 300 \
        --output "$DATA_DIR/pf_beginner.npz" --seed $SEED

    echo "  Collecting PathFollowing (intermediate) ..."
    $PYTHON residual_rl/collect_pid_data.py \
        --task path_following \
        --config path_following/curriculum/intermediate \
        --controller pid --episodes 300 \
        --output "$DATA_DIR/pf_intermediate.npz" --seed $SEED

    # Hover
    echo "  Collecting Hover ..."
    $PYTHON residual_rl/collect_pid_data.py \
        --task hover \
        --config hover/benchmarks/hover_stability \
        --controller hover_pid --episodes 300 \
        --output "$DATA_DIR/hover_stability.npz" --seed $SEED

    echo ">>> Data collection complete"
}

# --------------------------------------------------
# Phase 0.5: BC Pre-training
# --------------------------------------------------
pretrain_bc() {
    echo ""
    echo ">>> Phase 0.5: BC Pre-training"
    echo "---"

    $PYTHON residual_rl/pretrain_bc.py \
        --data "$DATA_DIR/pf_intermediate.npz" \
        --epochs 100 \
        --output "$RESULTS_DIR/bc_pretrained/bc_pf.pt" \
        --augment-obs
}

# --------------------------------------------------
# E1: Basic Performance Comparison (PathFollowing)
#     PID vs MPC vs PPO vs SAC vs DA-PPO vs Res-PPO vs AR-PPO
# --------------------------------------------------
run_e1() {
    echo ""
    echo ">>> E1: Basic Performance Comparison on PathFollowing"
    echo "---"
    local E1_DIR="$RESULTS_DIR/E1_basic_comparison"

    # 1a. Train pure PPO baseline
    echo "  [E1] Training Pure PPO ..."
    $PYTHON residual_rl/train_residual.py \
        --task path_following \
        --config path_following/curriculum/intermediate \
        --controller pid --mode additive \
        --scale 1.0 --no-augment-obs \
        --algorithm ppo --timesteps 1000000 --n-envs 4 \
        --seed $SEED --output-dir "$E1_DIR/pure_ppo"

    # 1b. Train pure SAC baseline
    echo "  [E1] Training Pure SAC ..."
    $PYTHON residual_rl/train_residual.py \
        --task path_following \
        --config path_following/curriculum/intermediate \
        --controller pid --mode additive \
        --scale 1.0 --no-augment-obs \
        --algorithm sac --timesteps 1000000 --n-envs 1 \
        --seed $SEED --output-dir "$E1_DIR/pure_sac"

    # 1c. Train Standard Residual-PPO (additive, scale=0.3)
    echo "  [E1] Training Residual-PPO (additive, scale=0.3) ..."
    $PYTHON residual_rl/train_residual.py \
        --task path_following \
        --config path_following/curriculum/intermediate \
        --controller pid --mode additive \
        --scale 0.3 --augment-obs \
        --algorithm ppo --timesteps 1000000 --n-envs 4 \
        --seed $SEED --output-dir "$E1_DIR/res_ppo_additive"

    # 1d. Train Adaptive Residual-PPO (ours)
    echo "  [E1] Training AR-PPO (adaptive gating) ..."
    $PYTHON residual_rl/train_residual.py \
        --task path_following \
        --config path_following/curriculum/intermediate \
        --controller pid --mode adaptive \
        --gate-init-beta -2.0 --augment-obs \
        --algorithm ppo --timesteps 1000000 --n-envs 4 \
        --seed $SEED --output-dir "$E1_DIR/ar_ppo_adaptive"

    # 1e. Train Demo-Augmented SAC
    echo "  [E1] Training Demo-Aug SAC ..."
    $PYTHON residual_rl/train_demo_augmented.py \
        --task path_following \
        --config path_following/curriculum/intermediate \
        --demo-data "$DATA_DIR/pf_intermediate.npz" \
        --timesteps 1000000 --n-envs 1 \
        --seed $SEED --output-dir "$E1_DIR/demo_aug_sac"

    echo ">>> E1 complete. Results in $E1_DIR"
}

# --------------------------------------------------
# E2: Multi-Task Generalization
#     4 tasks x (PID/PPO/Res-PPO/AR-PPO)
# --------------------------------------------------
run_e2() {
    echo ""
    echo ">>> E2: Multi-Task Generalization"
    echo "---"
    local E2_DIR="$RESULTS_DIR/E2_multi_task"

    for task_cfg in \
        "path_following:path_following/curriculum/intermediate:pid" \
        "hover:hover/benchmarks/hover_stability:hover_pid" \
        "trajectory_tracking:trajectory_tracking/default:trajectory_tracking" \
        "docking:docking/default:docking_pid"; do

        IFS=: read -r task config ctrl <<< "$task_cfg"

        echo "  [E2] Task: $task — Pure PPO"
        $PYTHON residual_rl/train_residual.py \
            --task "$task" --config "$config" \
            --controller "$ctrl" --mode additive \
            --scale 1.0 --no-augment-obs \
            --algorithm ppo --timesteps 500000 --n-envs 4 \
            --seed $SEED --output-dir "$E2_DIR/${task}/pure_ppo"

        echo "  [E2] Task: $task — Res-PPO (additive)"
        $PYTHON residual_rl/train_residual.py \
            --task "$task" --config "$config" \
            --controller "$ctrl" --mode additive \
            --scale 0.3 --augment-obs \
            --algorithm ppo --timesteps 500000 --n-envs 4 \
            --seed $SEED --output-dir "$E2_DIR/${task}/res_ppo"

        echo "  [E2] Task: $task — AR-PPO (adaptive)"
        $PYTHON residual_rl/train_residual.py \
            --task "$task" --config "$config" \
            --controller "$ctrl" --mode adaptive \
            --gate-init-beta -2.0 --augment-obs \
            --algorithm ppo --timesteps 500000 --n-envs 4 \
            --seed $SEED --output-dir "$E2_DIR/${task}/ar_ppo"
    done

    echo ">>> E2 complete. Results in $E2_DIR"
}

# --------------------------------------------------
# E3: Adaptive Blending Ablation
#     Fixed alpha vs Learned gate vs Different alpha values
# --------------------------------------------------
run_e3() {
    echo ""
    echo ">>> E3: Adaptive Blending Ablation"
    echo "---"
    local E3_DIR="$RESULTS_DIR/E3_blending_ablation"

    # Fixed alpha sweep
    for scale in 0.1 0.2 0.3 0.5 1.0; do
        echo "  [E3] Fixed alpha=$scale ..."
        $PYTHON residual_rl/train_residual.py \
            --task path_following \
            --config path_following/curriculum/intermediate \
            --controller pid --mode additive \
            --scale $scale --augment-obs \
            --algorithm ppo --timesteps 1000000 --n-envs 4 \
            --seed $SEED --output-dir "$E3_DIR/fixed_alpha_${scale}"
    done

    # Learned gate with different init_beta
    for beta in -3.0 -2.0 -1.0 0.0; do
        echo "  [E3] Learned gate, beta=$beta ..."
        $PYTHON residual_rl/train_residual.py \
            --task path_following \
            --config path_following/curriculum/intermediate \
            --controller pid --mode adaptive \
            --gate-init-beta $beta --augment-obs \
            --algorithm ppo --timesteps 1000000 --n-envs 4 \
            --seed $SEED --output-dir "$E3_DIR/learned_gate_beta_${beta}"
    done

    echo ">>> E3 complete. Results in $E3_DIR"
}

# --------------------------------------------------
# E4: Warm-Start Comparison
#     From scratch vs BC warm-start vs Demo-Aug
# --------------------------------------------------
run_e4() {
    echo ""
    echo ">>> E4: Warm-Start Comparison"
    echo "---"
    local E4_DIR="$RESULTS_DIR/E4_warm_start"

    # From scratch
    echo "  [E4] Res-PPO from scratch ..."
    $PYTHON residual_rl/train_residual.py \
        --task path_following \
        --config path_following/curriculum/intermediate \
        --controller pid --mode additive --scale 0.3 \
        --algorithm ppo --timesteps 500000 --n-envs 4 \
        --seed $SEED --output-dir "$E4_DIR/from_scratch"

    # BC warm-start (if pretrained exists)
    BC_MODEL="$RESULTS_DIR/bc_pretrained/bc_pf.pt"
    if [ -f "$BC_MODEL" ]; then
        echo "  [E4] Res-PPO with BC warm-start ..."
        $PYTHON residual_rl/train_residual.py \
            --task path_following \
            --config path_following/curriculum/intermediate \
            --controller pid --mode additive --scale 0.3 \
            --pretrained "$BC_MODEL" \
            --algorithm ppo --timesteps 500000 --n-envs 4 \
            --seed $SEED --output-dir "$E4_DIR/bc_warmstart"
    fi

    # Demo-Augmented
    echo "  [E4] Demo-Aug SAC ..."
    $PYTHON residual_rl/train_demo_augmented.py \
        --task path_following \
        --config path_following/curriculum/intermediate \
        --demo-data "$DATA_DIR/pf_intermediate.npz" \
        --timesteps 500000 --n-envs 1 \
        --seed $SEED --output-dir "$E4_DIR/demo_aug"

    echo ">>> E4 complete. Results in $E4_DIR"
}

# --------------------------------------------------
# E5: Robustness Test
#     Different ocean current strengths
# --------------------------------------------------
run_e5() {
    echo ""
    echo ">>> E5: Robustness Test"
    echo "---"
    local E5_DIR="$RESULTS_DIR/E5_robustness"

    # Train on intermediate
    echo "  [E5] Training AR-PPO on intermediate ..."
    $PYTHON residual_rl/train_residual.py \
        --task path_following \
        --config path_following/curriculum/intermediate \
        --controller pid --mode adaptive \
        --gate-init-beta -2.0 --augment-obs \
        --algorithm ppo --timesteps 1000000 --n-envs 4 \
        --seed $SEED --output-dir "$E5_DIR/train"

    # Evaluate on different difficulty levels
    for level in beginner intermediate advanced expert; do
        echo "  [E5] Evaluating on $level ..."
        local MODEL=$(find "$E5_DIR/train" -name "best_model.zip" -type f | head -1)
        if [ -n "$MODEL" ]; then
            $PYTHON residual_rl/evaluate_residual.py \
                --task path_following \
                --config "path_following/curriculum/$level" \
                --controller pid --mode adaptive \
                --residual-model "$MODEL" \
                --episodes 50 --seed 0 \
                --output "$E5_DIR/eval_${level}.npz"
        fi
    done

    echo ">>> E5 complete. Results in $E5_DIR"
}

# --------------------------------------------------
# E6: Gating Behaviour Analysis
# --------------------------------------------------
run_e6() {
    echo ""
    echo ">>> E6: Gating Behaviour Analysis"
    echo "---"
    local E6_DIR="$RESULTS_DIR/E6_gating_analysis"

    local MODEL=$(find "$RESULTS_DIR/E1_basic_comparison/ar_ppo_adaptive" -name "best_model.zip" -type f 2>/dev/null | head -1)
    if [ -z "$MODEL" ]; then
        echo "  [E6] No trained adaptive model found. Run E1 first."
        return
    fi

    # Detailed evaluation with gate value logging
    $PYTHON residual_rl/evaluate_residual.py \
        --task path_following \
        --config path_following/curriculum/intermediate \
        --controller pid --mode adaptive \
        --residual-model "$MODEL" \
        --episodes 100 --seed 0 \
        --output "$E6_DIR/gate_analysis.npz"

    echo ">>> E6 complete. Results in $E6_DIR"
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
    e5)        run_e5 ;;
    e6)        run_e6 ;;
    all)
        collect_data
        pretrain_bc
        run_e1
        run_e2
        run_e3
        run_e4
        run_e5
        run_e6
        ;;
    help|*)
        echo ""
        echo "Usage: $0 {collect|pretrain|e1|e2|e3|e4|e5|e6|all}"
        echo ""
        echo "  collect  — Collect PID baseline data (PathFollowing + Hover)"
        echo "  pretrain — BC pre-training from PID data"
        echo "  e1       — E1: Basic Performance Comparison (PathFollowing)"
        echo "  e2       — E2: Multi-Task Generalization (4 tasks)"
        echo "  e3       — E3: Adaptive Blending Ablation"
        echo "  e4       — E4: Warm-Start Comparison"
        echo "  e5       — E5: Robustness Test"
        echo "  e6       — E6: Gating Behaviour Analysis"
        echo "  all      — Run full pipeline"
        ;;
esac

echo ""
echo "Done."
