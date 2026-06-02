#!/bin/bash
# Safe RL 训练脚本 - 使用 OmniSafe
# 
# 用法:
#   bash safe_rl/run_safe_experiments.sh
#
# 或针对单个算法:
#   bash safe_rl/run_safe_experiments.sh ppolag
#   bash safe_rl/run_safe_experiments.sh cpo
#   bash safe_rl/run_safe_experiments.sh focops

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 配置
SCENARIO="terrain_following/safe_rl/stage4_obstacles"
TOTAL_STEPS=1000000
DEVICE="cpu"
SEED=42

echo "=========================================="
echo "  Safe RL 实验 - OmniSafe"
echo "=========================================="
echo "Scenario: $SCENARIO"
echo "Steps: $TOTAL_STEPS"
echo "Device: $DEVICE"
echo "Seed: $SEED"
echo "=========================================="
echo ""

# 选择要运行的算法
if [ "$#" -eq 1 ]; then
    case "$1" in
        ppolag)
            ALGORITHMS=("PPOLag")
            COST_LIMITS=(25.0)
            ;;
        cpo)
            ALGORITHMS=("CPO")
            COST_LIMITS=(20.0)
            ;;
        focops)
            ALGORITHMS=("FOCOPS")
            COST_LIMITS=(15.0)
            ;;
        ppopid)
            ALGORITHMS=("PPOPID")
            COST_LIMITS=(25.0)
            ;;
        all)
            ALGORITHMS=("PPOLag" "CPO" "FOCOPS")
            COST_LIMITS=(25.0 20.0 15.0)
            ;;
        *)
            echo -e "${RED}Unknown algorithm: $1${NC}"
            echo "Available: ppolag, cpo, focops, ppopid, all"
            exit 1
            ;;
    esac
else
    # 默认运行 PPOLag
    ALGORITHMS=("PPOLag")
    COST_LIMITS=(25.0)
fi

# 运行实验
for i in "${!ALGORITHMS[@]}"; do
    algo="${ALGORITHMS[$i]}"
    cost_limit="${COST_LIMITS[$i]}"
    
    echo -e "${GREEN}[$(date +%H:%M:%S)] 开始训练: $algo (cost_limit=$cost_limit)${NC}"
    echo ""
    
    python3 safe_rl/train_omnisafe.py \
        --algo "$algo" \
        --scenario "$SCENARIO" \
        --total-steps "$TOTAL_STEPS" \
        --cost-limit "$cost_limit" \
        --seed "$SEED" \
        --device "$DEVICE" \
        2>&1 | tee "safe_rl_${algo}_training.log"
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ $algo 训练完成${NC}"
    else
        echo -e "${RED}✗ $algo 训练失败${NC}"
    fi
    
    echo ""
    echo "=========================================="
    echo ""
done

echo -e "${GREEN}所有实验完成！${NC}"
echo ""
echo "模型保存位置: ./runs/"
echo "日志文件: safe_rl_*_training.log"
