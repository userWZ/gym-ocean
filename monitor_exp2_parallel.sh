#!/bin/bash
# Exp2 并行训练监控脚本
# 用法: ./monitor_exp2_parallel.sh [--watch]

WATCH_MODE=false
if [ "$1" == "--watch" ] || [ "$1" == "-w" ]; then
    WATCH_MODE=true
fi

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

# 查找最新的日志目录
find_log_dir() {
    ls -td exp2_parallel_* 2>/dev/null | head -1
}

print_status() {
    clear
    echo -e "${CYAN}============================================================${NC}"
    echo -e "${CYAN}        Exp2 并行训练监控面板${NC}"
    echo -e "${CYAN}============================================================${NC}"
    echo -e "更新时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo ""

    # 查找日志目录
    LOG_DIR=$(find_log_dir)
    if [ -z "$LOG_DIR" ]; then
        echo -e "${RED}未找到并行训练日志目录${NC}"
        return
    fi
    echo "日志目录: $LOG_DIR"
    echo ""

    # 检查进程状态
    TRAIN_PROCS=$(pgrep -f "experiments/safe_rl/train.py" 2>/dev/null | wc -l)
    TRAIN_PROCS=$((TRAIN_PROCS + 0))

    if [ "$TRAIN_PROCS" -gt 0 ]; then
        echo -e "进程状态: ${GREEN}运行中${NC} ($TRAIN_PROCS 个训练进程)"
    else
        echo -e "进程状态: ${RED}已停止${NC}"
    fi

    echo ""
    echo -e "${YELLOW}--- 总体进度 ---${NC}"

    TOTAL=35
    COMPLETED=$(grep -r "✓ 完成" exp2_parallel_output.log 2>/dev/null | wc -l)
    COMPLETED=$((COMPLETED + 0))
    FAILED=$(grep -r "✗ 失败" exp2_parallel_output.log 2>/dev/null | wc -l)
    FAILED=$((FAILED + 0))
    IN_PROGRESS=$TRAIN_PROCS

    PROGRESS=$((COMPLETED * 100 / TOTAL))

    echo "总任务数:   $TOTAL"
    echo -e "已完成:     ${GREEN}$COMPLETED${NC}"
    echo -e "进行中:     ${YELLOW}$IN_PROGRESS${NC}"
    echo -e "失败:       ${RED}$FAILED${NC}"
    echo "剩余:       $((TOTAL - COMPLETED - FAILED - IN_PROGRESS))"
    echo ""

    # 进度条
    BAR_WIDTH=50
    FILLED=$((PROGRESS * BAR_WIDTH / 100))
    EMPTY=$((BAR_WIDTH - FILLED))
    echo -ne "进度: ["
    for ((i=0; i<FILLED; i++)); do echo -n "="; done
    for ((i=0; i<EMPTY; i++)); do echo -n " "; done
    echo -e "] ${PROGRESS}%"

    echo ""
    echo -e "${YELLOW}--- Cost Limit 完成情况 ---${NC}"

    for cost in 10 15 20 25 30 40 50; do
        # 检查完成的日志文件
        DONE=$(ls "$LOG_DIR"/cost_${cost}_seed*.log 2>/dev/null | while read f; do
            if [ -f "$f" ] && grep -q "Training completed" "$f" 2>/dev/null; then
                echo "1"
            fi
        done | wc -l)
        DONE=$((DONE + 0))

        # 检查正在运行的
        RUNNING=$(pgrep -af "cost_${cost}.yaml" 2>/dev/null | wc -l)
        RUNNING=$((RUNNING + 0))

        if [ "$DONE" -ge 5 ]; then
            STATUS="${GREEN}[完成]${NC}"
        elif [ "$DONE" -gt 0 ] || [ "$RUNNING" -gt 0 ]; then
            STATUS="${YELLOW}[进行中]${NC}"
        else
            STATUS="${BLUE}[等待]${NC}"
        fi
        echo -e "  Cost=$cost: $STATUS (完成: $DONE/5, 运行: $RUNNING)"
    done

    echo ""
    echo -e "${YELLOW}--- 正在运行的实验 ---${NC}"
    ps aux | grep "experiments/safe_rl/train.py" | grep -v grep | while read line; do
        config=$(echo "$line" | grep -oP "cost_\d+\.yaml" | head -1)
        seed=$(echo "$line" | grep -oP "seed \d+" | head -1)
        pid=$(echo "$line" | awk '{print $2}')
        cpu=$(echo "$line" | awk '{print $3}')
        echo "  PID $pid: $config $seed (CPU: ${cpu}%)"
    done

    echo ""
    echo -e "${YELLOW}--- GPU 状态 ---${NC}"
    if command -v nvidia-smi &> /dev/null; then
        GPU_INFO=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
        if [ -n "$GPU_INFO" ]; then
            GPU_UTIL=$(echo $GPU_INFO | cut -d',' -f1 | tr -d ' ')
            MEM_USED=$(echo $GPU_INFO | cut -d',' -f2 | tr -d ' ')
            MEM_TOTAL=$(echo $GPU_INFO | cut -d',' -f3 | tr -d ' ')
            TEMP=$(echo $GPU_INFO | cut -d',' -f4 | tr -d ' ')

            # GPU使用率颜色
            if [ "$GPU_UTIL" -gt 70 ]; then
                GPU_COLOR=$GREEN
            elif [ "$GPU_UTIL" -gt 30 ]; then
                GPU_COLOR=$YELLOW
            else
                GPU_COLOR=$RED
            fi

            echo -e "GPU 使用率: ${GPU_COLOR}${GPU_UTIL}%${NC}"
            echo "显存: ${MEM_USED}/${MEM_TOTAL} MB"
            echo "温度: ${TEMP}°C"
        fi
    fi

    # CPU
    CPU_USAGE=$(top -bn1 | grep "Cpu(s)" | awk '{print $2}' 2>/dev/null || echo "N/A")
    MEM_INFO=$(free -h 2>/dev/null | grep Mem | awk '{print $3 "/" $2}' || echo "N/A")
    echo "CPU: ${CPU_USAGE}% | 内存: $MEM_INFO"

    echo ""
    echo -e "${YELLOW}--- 最近完成的实验 ---${NC}"
    grep -E "✓ 完成|✗ 失败" exp2_parallel_output.log 2>/dev/null | tail -5 | while IFS= read -r line; do
        if [[ "$line" == *"✓"* ]]; then
            echo -e "${GREEN}$line${NC}"
        else
            echo -e "${RED}$line${NC}"
        fi
    done

    echo ""
    echo -e "${CYAN}============================================================${NC}"

    if [ "$TRAIN_PROCS" -eq 0 ]; then
        if [ "$COMPLETED" -ge "$TOTAL" ]; then
            echo -e "${GREEN}所有实验已完成!${NC}"
        elif [ "$((COMPLETED + FAILED))" -ge "$TOTAL" ]; then
            echo -e "${YELLOW}实验已结束，有 $FAILED 个失败${NC}"
        fi
    else
        echo "按 Ctrl+C 退出监控"
    fi
}

# 主逻辑
if [ "$WATCH_MODE" = true ]; then
    trap "echo '退出监控'; exit 0" INT
    while true; do
        print_status
        sleep 10
    done
else
    print_status
    echo ""
    echo "提示: 使用 './monitor_exp2_parallel.sh --watch' 进入实时监控模式"
fi
