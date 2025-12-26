#!/bin/bash
#
# 后台启动训练（关闭终端后继续运行）
#
# Usage:
#   ./baselines/start_training.sh                           # 默认训练 curriculum
#   ./baselines/start_training.sh curriculum                # 标准课程学习
#   ./baselines/start_training.sh terrain_following         # 地形跟踪课程
#   ./baselines/start_training.sh tests                     # 测试场景
#
# 查看状态:
#   tail -f baselines/results/train_*.log
#

cd "$(dirname "$0")/.."

SCENARIO_GROUP=${1:-"curriculum"}
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="baselines/results/train_${SCENARIO_GROUP}_${TIMESTAMP}.log"

mkdir -p baselines/results

echo "========================================"
echo "Starting background training..."
echo "========================================"
echo "Scenario group: $SCENARIO_GROUP"
echo "Log file: $LOG_FILE"
echo ""

# 使用 nohup 后台运行
nohup python baselines/train.py \
    --scenario-group "$SCENARIO_GROUP" \
    --curriculum-transfer \
    --use-recommended-timesteps \
    --continue-on-error \
    > "$LOG_FILE" 2>&1 &

MAIN_PID=$!

echo "Training started! PID: $MAIN_PID"
echo ""
echo "Commands:"
echo "  查看日志:     tail -f $LOG_FILE"
echo "  查看 GPU:     watch -n 1 nvidia-smi"
echo "  查看进程:     ps aux | grep train.py"
echo "  停止训练:     kill $MAIN_PID"
echo ""
echo "PID saved to: baselines/results/training.pid"
echo $MAIN_PID > baselines/results/training.pid

echo "========================================"
echo "You can now safely close the terminal!"
echo "========================================"
