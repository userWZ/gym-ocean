#!/bin/bash
# run_experiments.sh
# 批量运行 Safe RL 实验的脚本

set -e  # 遇到错误时停止

# 配置
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="$SCRIPT_DIR/train.py"
CONFIG_DIR="$SCRIPT_DIR/configs"

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 运行单个实验
run_single() {
    local config=$1
    local seed=$2
    local name=$(basename $config .yaml)

    log_info "Running $name with seed $seed..."
    python3 "$TRAIN_SCRIPT" --config "$config" --seed $seed

    if [ $? -eq 0 ]; then
        log_info "Completed: $name (seed=$seed)"
    else
        log_error "Failed: $name (seed=$seed)"
        return 1
    fi
}

# 运行带多个种子的实验
run_with_seeds() {
    local config=$1
    shift
    local seeds=("$@")

    for seed in "${seeds[@]}"; do
        run_single "$config" $seed
    done
}

# ============================================================
# 实验 1: 主实验 (方法对比)
# ============================================================
run_exp1() {
    log_info "=========================================="
    log_info "Running Experiment 1: Main Comparison"
    log_info "=========================================="

    local seeds=(42 123 456 789 1024)

    # PPO-Lagrangian
    log_info "Running PPO-Lagrangian..."
    run_with_seeds "$CONFIG_DIR/exp1_main/ppo_lag.yaml" "${seeds[@]}"

    # PPO Unconstrained
    log_info "Running PPO Unconstrained..."
    run_with_seeds "$CONFIG_DIR/exp1_main/ppo_unconstrained.yaml" "${seeds[@]}"

    # PPO-Penalty
    log_info "Running PPO-Penalty..."
    run_with_seeds "$CONFIG_DIR/exp1_main/ppo_penalty.yaml" "${seeds[@]}"

    log_info "Experiment 1 completed!"
}

# ============================================================
# 实验 2: Cost Limit 消融
# ============================================================
run_exp2() {
    log_info "=========================================="
    log_info "Running Experiment 2: Cost Limit Ablation"
    log_info "=========================================="

    local seeds=(42 123 456)
    local limits=(10 15 20 25 30 40 50)

    for limit in "${limits[@]}"; do
        log_info "Running cost_limit=$limit..."
        run_with_seeds "$CONFIG_DIR/exp2_cost_limit/cost_${limit}.yaml" "${seeds[@]}"
    done

    log_info "Experiment 2 completed!"
}

# ============================================================
# 实验 3: 约束类型消融
# ============================================================
run_exp3() {
    log_info "=========================================="
    log_info "Running Experiment 3: Constraint Ablation"
    log_info "=========================================="

    local seeds=(42 123 456)
    local configs=(
        "collision_only"
        "collision_velocity"
        "collision_velocity_attitude"
        "all_constraints"
    )

    for config in "${configs[@]}"; do
        log_info "Running $config..."
        run_with_seeds "$CONFIG_DIR/exp3_constraints/${config}.yaml" "${seeds[@]}"
    done

    log_info "Experiment 3 completed!"
}

# ============================================================
# 实验 4: 场景泛化 (仅训练)
# ============================================================
run_exp4_train() {
    log_info "=========================================="
    log_info "Running Experiment 4: Scenario Training"
    log_info "=========================================="

    local seeds=(42 123 456)

    # 在 beginner 场景训练
    run_with_seeds "$CONFIG_DIR/exp1_main/ppo_lag.yaml" "${seeds[@]}"

    log_info "Experiment 4 training completed!"
    log_info "Please run evaluation on different scenarios manually."
}

# ============================================================
# 实验 6: 长期稳定性
# ============================================================
run_exp6() {
    log_info "=========================================="
    log_info "Running Experiment 6: Long-term Stability"
    log_info "=========================================="

    local seeds=(42 123)

    for seed in "${seeds[@]}"; do
        log_info "Running long-term training with seed $seed..."
        python3 "$TRAIN_SCRIPT" \
            --config "$CONFIG_DIR/default.yaml" \
            --seed $seed \
            --total_timesteps 1000000
    done

    log_info "Experiment 6 completed!"
}

# ============================================================
# 快速测试 (验证设置)
# ============================================================
run_quick_test() {
    log_info "=========================================="
    log_info "Running Quick Test (5000 steps)"
    log_info "=========================================="

    python3 "$TRAIN_SCRIPT" \
        --config "$CONFIG_DIR/default.yaml" \
        --seed 42 \
        --total_timesteps 5000

    log_info "Quick test completed!"
}

# ============================================================
# 运行所有实验
# ============================================================
run_all() {
    log_info "Running ALL experiments..."
    log_warn "This will take a long time!"

    run_exp1
    run_exp2
    run_exp3
    run_exp6

    log_info "All experiments completed!"
}

# ============================================================
# 主函数
# ============================================================
show_help() {
    echo "Usage: $0 [command]"
    echo ""
    echo "Commands:"
    echo "  exp1        Run Experiment 1: Main comparison (PPO-Lag vs baselines)"
    echo "  exp2        Run Experiment 2: Cost limit ablation"
    echo "  exp3        Run Experiment 3: Constraint type ablation"
    echo "  exp4        Run Experiment 4: Scenario training only"
    echo "  exp6        Run Experiment 6: Long-term stability"
    echo "  test        Run quick test (5000 steps)"
    echo "  all         Run all experiments"
    echo "  help        Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 test          # Quick verification"
    echo "  $0 exp1          # Run main comparison"
    echo "  $0 all           # Run everything"
}

main() {
    local cmd=${1:-help}

    case $cmd in
        exp1)
            run_exp1
            ;;
        exp2)
            run_exp2
            ;;
        exp3)
            run_exp3
            ;;
        exp4)
            run_exp4_train
            ;;
        exp6)
            run_exp6
            ;;
        test)
            run_quick_test
            ;;
        all)
            run_all
            ;;
        help|--help|-h)
            show_help
            ;;
        *)
            log_error "Unknown command: $cmd"
            show_help
            exit 1
            ;;
    esac
}

main "$@"
