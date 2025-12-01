#!/bin/bash
# Exp2 并行训练脚本
# 同时运行多个不同 cost limit 的实验

set -e

NUM_PARALLEL=${1:-3}  # 默认并行3个
SEEDS="42 123 456 789 1024"
CONFIG_DIR="experiments/safe_rl/configs/exp2_cost_limit"
COST_LIMITS="10 15 20 25 30 40 50"

LOG_DIR="exp2_parallel_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"

echo "============================================================"
echo "Exp2 并行训练"
echo "============================================================"
echo "并行进程数: $NUM_PARALLEL"
echo "Cost Limits: $COST_LIMITS"
echo "Seeds: $SEEDS"
echo "日志目录: $LOG_DIR"
echo "============================================================"

# 创建任务队列文件
TASK_QUEUE="$LOG_DIR/task_queue.txt"
> "$TASK_QUEUE"

for cost in $COST_LIMITS; do
    for seed in $SEEDS; do
        echo "${CONFIG_DIR}/cost_${cost}.yaml|$seed|cost_${cost}" >> "$TASK_QUEUE"
    done
done

TOTAL=$(wc -l < "$TASK_QUEUE")
echo "总任务数: $TOTAL"
echo ""

# 状态文件
STATUS_FILE="$LOG_DIR/status.txt"
echo "started=$(date)" > "$STATUS_FILE"
echo "total=$TOTAL" >> "$STATUS_FILE"
echo "completed=0" >> "$STATUS_FILE"
echo "failed=0" >> "$STATUS_FILE"

# 并行执行函数
run_single_task() {
    local config=$1
    local seed=$2
    local name=$3
    local log_file=$4
    local status_file=$5

    echo "[$(date '+%H:%M:%S')] 开始: $name seed=$seed" >> "$log_file.progress"

    if python3 experiments/safe_rl/train.py \
        --config "$config" \
        --seed "$seed" \
        > "$log_file" 2>&1; then

        echo "[$(date '+%H:%M:%S')] ✓ 完成: $name seed=$seed" >> "$log_file.progress"
        # 更新完成计数
        flock -x "$status_file" -c "
            completed=\$(grep completed= $status_file | cut -d= -f2)
            completed=\$((completed + 1))
            sed -i \"s/completed=.*/completed=\$completed/\" $status_file
        "
        return 0
    else
        echo "[$(date '+%H:%M:%S')] ✗ 失败: $name seed=$seed" >> "$log_file.progress"
        flock -x "$status_file" -c "
            failed=\$(grep failed= $status_file | cut -d= -f2)
            failed=\$((failed + 1))
            sed -i \"s/failed=.*/failed=\$failed/\" $status_file
        "
        return 1
    fi
}

export -f run_single_task

# 启动并行训练
echo "启动 $NUM_PARALLEL 个并行进程..."
echo ""

# 使用 xargs 进行简单的并行处理
cat "$TASK_QUEUE" | xargs -P $NUM_PARALLEL -I {} bash -c '
    IFS="|" read -r config seed name <<< "{}"
    log_file="'"$LOG_DIR"'/${name}_seed${seed}.log"

    echo "[$(date +%H:%M:%S)] 开始: $name seed=$seed"

    if python3 experiments/safe_rl/train.py \
        --config "$config" \
        --seed "$seed" \
        > "$log_file" 2>&1; then
        echo "[$(date +%H:%M:%S)] ✓ 完成: $name seed=$seed"
    else
        echo "[$(date +%H:%M:%S)] ✗ 失败: $name seed=$seed"
    fi
'

echo ""
echo "============================================================"
echo "Exp2 并行训练完成!"
echo "日志目录: $LOG_DIR"
echo "============================================================"

# 统计结果
COMPLETED=$(ls "$LOG_DIR"/*.log 2>/dev/null | wc -l)
echo "完成的任务: $COMPLETED / $TOTAL"
