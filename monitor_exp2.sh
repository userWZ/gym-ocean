#!/bin/bash
# Exp2 实验监控脚本
# 用法: ./monitor_exp2.sh [--watch]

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

print_status() {
    clear
    echo -e "${CYAN}============================================================${NC}"
    echo -e "${CYAN}        Exp2 Cost Limit 实验监控面板${NC}"
    echo -e "${CYAN}============================================================${NC}"
    echo -e "更新时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo ""

    # 检查进程状态
    PID=$(pgrep -f "batch_run_exp2.sh" 2>/dev/null | head -1)
    TRAIN_PID=$(pgrep -f "experiments/safe_rl/train.py" 2>/dev/null | head -1)

    if [ -n "$PID" ]; then
        echo -e "进程状态: ${GREEN}运行中${NC} (PID: $PID)"
        if [ -n "$TRAIN_PID" ]; then
            echo -e "训练进程: ${GREEN}活跃${NC} (PID: $TRAIN_PID)"
        fi
    else
        echo -e "进程状态: ${RED}已停止${NC}"
    fi

    echo ""
    echo -e "${YELLOW}--- 总体进度 ---${NC}"

    TOTAL=35
    COMPLETED=0
    FAILED=0

    if [ -f "exp2_output.log" ]; then
        COMPLETED=$(grep -c "✓ Completed" exp2_output.log 2>/dev/null)
        COMPLETED=$((COMPLETED + 0))

        FAILED=$(grep -c "✗ FAILED" exp2_output.log 2>/dev/null)
        FAILED=$((FAILED + 0))

        PROGRESS=$((COMPLETED * 100 / TOTAL))

        echo "总实验数:   $TOTAL"
        echo -e "已完成:     ${GREEN}$COMPLETED${NC}"
        echo -e "失败:       ${RED}$FAILED${NC}"
        echo "剩余:       $((TOTAL - COMPLETED - FAILED))"
        echo ""

        # 进度条
        BAR_WIDTH=50
        FILLED=$((PROGRESS * BAR_WIDTH / 100))
        EMPTY=$((BAR_WIDTH - FILLED))
        echo -ne "进度: ["
        for ((i=0; i<FILLED; i++)); do echo -n "="; done
        for ((i=0; i<EMPTY; i++)); do echo -n " "; done
        echo -e "] ${PROGRESS}%"
    else
        echo -e "${RED}日志文件不存在${NC}"
    fi

    echo ""
    echo -e "${YELLOW}--- Cost Limit 完成情况 ---${NC}"

    for cost in 10 15 20 25 30 40 50; do
        COUNT=$(grep "✓ Completed: Cost=$cost" exp2_output.log 2>/dev/null | wc -l)
        COUNT=$((COUNT + 0))

        if [ "$COUNT" -ge 5 ]; then
            STATUS="${GREEN}[完成]${NC}"
        elif [ "$COUNT" -gt 0 ]; then
            STATUS="${YELLOW}[进行中]${NC}"
        else
            STATUS="${BLUE}[等待]${NC}"
        fi
        echo -e "  Cost=$cost: $STATUS ($COUNT/5 seeds)"
    done

    echo ""
    echo -e "${YELLOW}--- 运行时间 ---${NC}"

    if [ -f "exp2_output.log" ]; then
        START_LINE=$(grep "Start time:" exp2_output.log 2>/dev/null | head -1)
        if [ -n "$START_LINE" ]; then
            echo "$START_LINE" | sed 's/\[.*\] //'

            if [ -n "$PID" ] && [ "$COMPLETED" -gt 0 ]; then
                # 估算剩余时间 (基于已完成的实验)
                FIRST_COMPLETE=$(grep -n "✓ Completed" exp2_output.log | head -1 | cut -d: -f1)
                LAST_COMPLETE=$(grep -n "✓ Completed" exp2_output.log | tail -1 | cut -d: -f1)

                if [ "$COMPLETED" -gt 1 ]; then
                    echo "已完成 $COMPLETED 个实验"
                    REMAINING=$((TOTAL - COMPLETED))
                    echo -e "剩余 ${CYAN}$REMAINING${NC} 个实验"
                fi
            fi
        fi
    fi

    echo ""
    echo -e "${YELLOW}--- 最近日志 (最后10行) ---${NC}"
    if [ -f "exp2_output.log" ]; then
        tail -10 exp2_output.log 2>/dev/null | while IFS= read -r line; do
            if [[ "$line" == *"✓"* ]]; then
                echo -e "${GREEN}$line${NC}"
            elif [[ "$line" == *"✗"* ]] || [[ "$line" == *"ERROR"* ]] || [[ "$line" == *"FAILED"* ]]; then
                echo -e "${RED}$line${NC}"
            elif [[ "$line" == *">>>"* ]]; then
                echo -e "${CYAN}$line${NC}"
            else
                echo "$line"
            fi
        done
    fi

    echo ""
    echo -e "${YELLOW}--- 系统资源 ---${NC}"

    # GPU 状态
    if command -v nvidia-smi &> /dev/null; then
        GPU_INFO=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
        if [ -n "$GPU_INFO" ]; then
            GPU_UTIL=$(echo $GPU_INFO | cut -d',' -f1 | tr -d ' ')
            MEM_USED=$(echo $GPU_INFO | cut -d',' -f2 | tr -d ' ')
            MEM_TOTAL=$(echo $GPU_INFO | cut -d',' -f3 | tr -d ' ')
            echo "GPU: ${GPU_UTIL}% | 显存: ${MEM_USED}/${MEM_TOTAL} MB"
        fi
    else
        echo "GPU: 未检测到"
    fi

    # CPU 和内存
    CPU_USAGE=$(top -bn1 | grep "Cpu(s)" | awk '{print $2}' 2>/dev/null || echo "N/A")
    MEM_INFO=$(free -h 2>/dev/null | grep Mem | awk '{print $3 "/" $2}' || echo "N/A")
    echo "CPU: ${CPU_USAGE}% | 内存: $MEM_INFO"

    echo ""
    echo -e "${CYAN}============================================================${NC}"

    if [ -z "$PID" ]; then
        if [ "$COMPLETED" -ge "$TOTAL" ]; then
            echo -e "${GREEN}所有实验已完成!${NC}"
        else
            echo -e "${RED}进程已停止，但实验未完成${NC}"
        fi
    else
        echo "按 Ctrl+C 退出监控"
    fi
}

# 主逻��
if [ "$WATCH_MODE" = true ]; then
    trap "echo '退出监控'; exit 0" INT
    while true; do
        print_status
        sleep 10
    done
else
    print_status
    echo ""
    echo "提示: 使用 './monitor_exp2.sh --watch' 进入实时监控模式 (每10秒刷新)"
fi
