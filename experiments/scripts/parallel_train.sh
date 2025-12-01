#!/bin/bash
# 并行训练脚本
# 用法: ./parallel_train.sh <num_parallel> <config_dir> <seeds>
# 示例: ./parallel_train.sh 3 configs/exp2_cost_limit "42 123 456"

NUM_PARALLEL=${1:-2}  # 默认并行数
CONFIG_DIR=${2:-"experiments/safe_rl/configs/exp2_cost_limit"}
SEEDS=${3:-"42 123 456 789 1024"}

LOG_DIR="parallel_logs_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"

echo "============================================================"
echo "并行训练启动"
echo "============================================================"
echo "并行进程数: $NUM_PARALLEL"
echo "配置目录: $CONFIG_DIR"
echo "Seeds: $SEEDS"
echo "日志目录: $LOG_DIR"
echo "============================================================"

# 收集所有任务
TASKS=()
for config_file in ${CONFIG_DIR}/*.yaml; do
    config_name=$(basename "$config_file" .yaml)
    for seed in $SEEDS; do
        TASKS+=("$config_file|$seed|$config_name")
    done
done

TOTAL_TASKS=${#TASKS[@]}
echo "总任务数: $TOTAL_TASKS"
echo ""

# 任务执���函数
run_task() {
    local task_info=$1
    local task_id=$2

    IFS='|' read -r config_file seed config_name <<< "$task_info"

    local log_file="${LOG_DIR}/${config_name}_seed${seed}.log"

    echo "[Task $task_id] 开始: $config_name, seed=$seed"

    python3 experiments/safe_rl/train.py \
        --config "$config_file" \
        --seed "$seed" \
        > "$log_file" 2>&1

    local status=$?
    if [ $status -eq 0 ]; then
        echo "[Task $task_id] 完成: $config_name, seed=$seed"
    else
        echo "[Task $task_id] 失败: $config_name, seed=$seed (exit code: $status)"
    fi

    return $status
}

export -f run_task
export LOG_DIR

# 使用 GNU parallel 或 xargs 并行执��
if command -v parallel &> /dev/null; then
    echo "使用 GNU parallel 进行并行训练..."
    printf '%s\n' "${TASKS[@]}" | parallel -j $NUM_PARALLEL --eta "run_task {} {#}"
else
    echo "使用后台进程进行并行训练..."

    RUNNING=0
    COMPLETED=0
    TASK_IDX=0
    PIDS=()
    TASK_INFO=()

    while [ $COMPLETED -lt $TOTAL_TASKS ]; do
        # 启动新任务
        while [ $RUNNING -lt $NUM_PARALLEL ] && [ $TASK_IDX -lt $TOTAL_TASKS ]; do
            task="${TASKS[$TASK_IDX]}"
            IFS='|' read -r config_file seed config_name <<< "$task"

            log_file="${LOG_DIR}/${config_name}_seed${seed}.log"

            echo "[$(date '+%H:%M:%S')] 启动任务 $((TASK_IDX+1))/$TOTAL_TASKS: $config_name, seed=$seed"

            python3 experiments/safe_rl/train.py \
                --config "$config_file" \
                --seed "$seed" \
                > "$log_file" 2>&1 &

            PIDS+=($!)
            TASK_INFO+=("$config_name|$seed")

            RUNNING=$((RUNNING + 1))
            TASK_IDX=$((TASK_IDX + 1))
        done

        # 等待任意一个任务完成
        if [ $RUNNING -gt 0 ]; then
            wait -n 2>/dev/null || {
                # 如果 wait -n 不支持，使用轮询
                sleep 30
                for i in "${!PIDS[@]}"; do
                    if ! kill -0 "${PIDS[$i]}" 2>/dev/null; then
                        wait "${PIDS[$i]}"
                        status=$?
                        IFS='|' read -r name seed <<< "${TASK_INFO[$i]}"
                        if [ $status -eq 0 ]; then
                            echo "[$(date '+%H:%M:%S')] ✓ 完成: $name, seed=$seed"
                        else
                            echo "[$(date '+%H:%M:%S')] ✗ 失败: $name, seed=$seed"
                        fi
                        unset 'PIDS[i]'
                        unset 'TASK_INFO[i]'
                        PIDS=("${PIDS[@]}")
                        TASK_INFO=("${TASK_INFO[@]}")
                        RUNNING=$((RUNNING - 1))
                        COMPLETED=$((COMPLETED + 1))
                        break
                    fi
                done
            }
        fi
    done
fi

echo ""
echo "============================================================"
echo "并行训练完成!"
echo "日志目录: $LOG_DIR"
echo "============================================================"
