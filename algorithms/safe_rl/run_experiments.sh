#!/bin/bash
# =============================================================================
# Safe RL 实验启动脚本
# =============================================================================
# 
# 使用方式:
#   ./algorithms/safe_rl/run_experiments.sh [阶段]
#
# 阶段:
#   verify  - 验证环境和算法
#   stage1  - Stage 1 训练（平坦+宽松）
#   stage2  - Stage 2 训练（斜坡+中等）
#   stage3  - Stage 3 训练（岩石+严格）
#   stage4  - Stage 4 训练（复杂地形+严格）
#   stage5  - Stage 5 训练（完整地形+最严）
#   cacrl   - CACRL 完整课程训练
#   ppo_rs  - PPO Reward Shaping 对比训练
#   eval    - 评估所有模型
#   all     - 运行完整实验流程
#
# 示例:
#   ./algorithms/safe_rl/run_experiments.sh verify
#   ./algorithms/safe_rl/run_experiments.sh stage1
#   ./algorithms/safe_rl/run_experiments.sh cacrl
#
# =============================================================================

set -e  # 遇到错误立即退出

# 配置
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$PROJECT_ROOT"

OUTPUT_DIR="algorithms/safe_rl/output"
RESULT_DIR="algorithms/safe_rl/result"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
SEED=42
N_ENVS=8

# 颜色
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 创建输出目录
mkdir -p "$OUTPUT_DIR"
mkdir -p "$RESULT_DIR"

# =============================================================================
# 验证阶段
# =============================================================================
run_verify() {
    log_info "运行 Safe RL 环境验证..."
    python3 algorithms/safe_rl/test_safe_rl.py
    
    if [ $? -eq 0 ]; then
        log_success "验证通过！可以开始实验。"
    else
        log_error "验证失败！请先修复问题。"
        exit 1
    fi
}

# =============================================================================
# 单阶段训练
# =============================================================================
run_stage() {
    local stage=$1
    local scenario=$2
    local cost_limit=$3
    local timesteps=$4
    local exp_name="stage${stage}_${TIMESTAMP}"
    
    log_info "开始 Stage $stage 训练..."
    log_info "  场景: $scenario"
    log_info "  Cost limit: $cost_limit"
    log_info "  Timesteps: $timesteps"
    log_info "  输出目录: $OUTPUT_DIR/$exp_name"
    
    python3 algorithms/safe_rl/train.py \
        --scenario "$scenario" \
        --cost-limit "$cost_limit" \
        --total-timesteps "$timesteps" \
        --n-envs "$N_ENVS" \
        --seed "$SEED" \
        --output-dir "$OUTPUT_DIR" \
        --exp-name "$exp_name" \
        --tensorboard \
        --verbose 1
    
    log_success "Stage $stage 训练完成！"
    log_info "模型保存在: $OUTPUT_DIR/$exp_name"
}

run_stage1() {
    run_stage 1 "terrain_following/safe_rl/stage1_basic" 80 300000
}

run_stage2() {
    run_stage 2 "terrain_following/safe_rl/stage2_slope" 70 400000
}

run_stage3() {
    run_stage 3 "terrain_following/safe_rl/stage3_rocky" 60 600000
}

run_stage4() {
    run_stage 4 "terrain_following/safe_rl/stage4_complex" 50 800000
}

run_stage5() {
    run_stage 5 "terrain_following/safe_rl/stage5_full" 45 1000000
}

# =============================================================================
# CACRL 完整课程训练
# =============================================================================
run_cacrl() {
    local exp_name="cacrl_${TIMESTAMP}"
    
    log_info "开始 CACRL 双维度课程训练..."
    log_info "  输出目录: $OUTPUT_DIR/$exp_name"
    log_info "  总步数: 3,100,000"
    
    python3 algorithms/safe_rl/train.py \
        --curriculum cacrl \
        --total-timesteps 3100000 \
        --n-envs "$N_ENVS" \
        --seed "$SEED" \
        --output-dir "$OUTPUT_DIR" \
        --exp-name "$exp_name" \
        --tensorboard \
        --verbose 1
    
    log_success "CACRL 训练完成！"
}

# =============================================================================
# PPO-RS 对比训练（使用奖励惩罚而非约束）
# =============================================================================
run_ppo_rs() {
    log_info "开始 PPO Reward Shaping 对比训练..."
    
    # 使用普通 PPO（通过 algorithms/baseline/train.py）
    local exp_name="ppo_rs_${TIMESTAMP}"
    
    for stage in 1 2 3 4 5; do
        local scenario="terrain_following/curriculum/stage${stage}_*"
        
        case $stage in
            1) scenario="terrain_following/curriculum/stage1_basic" ;;
            2) scenario="terrain_following/curriculum/stage2_slope" ;;
            3) scenario="terrain_following/curriculum/stage3_rocky" ;;
            4) scenario="terrain_following/curriculum/stage4_complex" ;;
            5) scenario="terrain_following/curriculum/stage5_full" ;;
        esac
        
        log_info "PPO-RS Stage $stage: $scenario"
        
        python3 algorithms/baseline/train.py \
            --scenario "$scenario" \
            --algo ppo \
            --timesteps 500000 \
            --n-envs "$N_ENVS" \
            --seed "$SEED" \
            --output-dir "algorithms/baseline/output/ppo_rs" \
            --exp-name "stage${stage}_${TIMESTAMP}" \
            --verbose 1 || log_warning "Stage $stage 训练可能有问题"
    done
    
    log_success "PPO-RS 训练完成！"
}

# =============================================================================
# 评估
# =============================================================================
run_eval() {
    log_info "评估所有训练好的模型..."
    
    # 查找最新的 Safe RL 模型
    local latest_safe_rl=$(ls -td "$OUTPUT_DIR"/*/ 2>/dev/null | head -1)
    
    if [ -z "$latest_safe_rl" ]; then
        log_warning "未找到 Safe RL 模型，请先训练"
        return
    fi
    
    local model_path="$latest_safe_rl/final_model.zip"
    
    if [ ! -f "$model_path" ]; then
        model_path="$latest_safe_rl/final_model"
    fi
    
    log_info "评估模型: $model_path"
    
    # 评估各个场景
    for stage in 1 2 3 4 5; do
        local scenario="terrain_following/safe_rl/stage${stage}_*"
        
        case $stage in
            1) scenario="terrain_following/safe_rl/stage1_basic" ;;
            2) scenario="terrain_following/safe_rl/stage2_slope" ;;
            3) scenario="terrain_following/safe_rl/stage3_rocky" ;;
            4) scenario="terrain_following/safe_rl/stage4_complex" ;;
            5) scenario="terrain_following/safe_rl/stage5_full" ;;
        esac
        
        log_info "评估 Stage $stage: $scenario"
        
        python3 algorithms/safe_rl/evaluate.py \
            --model "$model_path" \
            --scenario "$scenario" \
            --episodes 20 \
            --seeds "42,123,456" \
            --output "$RESULT_DIR/eval_stage${stage}_${TIMESTAMP}.json" \
            --verbose 1 || log_warning "Stage $stage 评估可能有问题"
    done
    
    log_success "评估完成！结果保存在 $RESULT_DIR/eval_*.json"
}

# =============================================================================
# 完整实验流程
# =============================================================================
run_all() {
    log_info "=========================================="
    log_info "开始完整实验流程"
    log_info "=========================================="
    
    # 1. 验证
    run_verify
    
    # 2. CACRL 训练
    run_cacrl
    
    # 3. PPO-RS 对比训练
    run_ppo_rs
    
    # 4. 评估
    run_eval
    
    log_success "=========================================="
    log_success "完整实验流程完成！"
    log_success "=========================================="
}

# =============================================================================
# 主入口
# =============================================================================
show_help() {
    echo "Safe RL 实验启动脚本"
    echo ""
    echo "用法: $0 [阶段]"
    echo ""
    echo "阶段:"
    echo "  verify  - 验证环境和算法"
    echo "  stage1  - Stage 1 训练（平坦+宽松）"
    echo "  stage2  - Stage 2 训练（斜坡+中等）"
    echo "  stage3  - Stage 3 训练（岩石+严格）"
    echo "  stage4  - Stage 4 训练（复杂地形+严格）"
    echo "  stage5  - Stage 5 训练（完整地形+最严）"
    echo "  cacrl   - CACRL 完整课程训练"
    echo "  ppo_rs  - PPO Reward Shaping 对比训练"
    echo "  eval    - 评估所有模型"
    echo "  all     - 运行完整实验流程"
    echo ""
    echo "推荐实验顺序:"
    echo "  1. verify  - 确保环境正常"
    echo "  2. stage1  - 快速测试单阶段训练"
    echo "  3. cacrl   - 完整课程训练"
    echo "  4. ppo_rs  - 对比基线训练"
    echo "  5. eval    - 评估和对比"
}

case "${1:-help}" in
    verify)
        run_verify
        ;;
    stage1)
        run_stage1
        ;;
    stage2)
        run_stage2
        ;;
    stage3)
        run_stage3
        ;;
    stage4)
        run_stage4
        ;;
    stage5)
        run_stage5
        ;;
    cacrl)
        run_cacrl
        ;;
    ppo_rs)
        run_ppo_rs
        ;;
    eval)
        run_eval
        ;;
    all)
        run_all
        ;;
    help|--help|-h)
        show_help
        ;;
    *)
        log_error "未知阶段: $1"
        show_help
        exit 1
        ;;
esac
