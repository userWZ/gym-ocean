#!/bin/bash
# Auto-restart script for failed experiments
# 自动重启失败的实验

RESULTS_DIR="experiments/safe_rl/results/exp1_*"
RETRY_LIMIT=3

check_and_restart() {
    local config=$1
    local expected_runs=$2

    echo "Checking $config..."

    # 查找该配置的所有运行
    local results=$(find $RESULTS_DIR -type d -name "$(basename $config .yaml)_*" | wc -l)

    if [ $results -lt $expected_runs ]; then
        echo "⚠️  Only $results/$expected_runs runs found for $config"
        echo "   Missing runs will be restarted..."

        # 这里添加重启逻辑
        # TODO: 实现智能重启
    else
        echo "✓ All $expected_runs runs completed for $config"
    fi
}

echo "Auto-restart Checker"
echo "===================="

check_and_restart "experiments/safe_rl/configs/exp1_main/ppo_lag.yaml" 5
check_and_restart "experiments/safe_rl/configs/exp1_main/ppo_unconstrained.yaml" 5
check_and_restart "experiments/safe_rl/configs/exp1_main/ppo_penalty.yaml" 5
