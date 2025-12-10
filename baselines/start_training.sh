#!/bin/bash
#
# 后台启动多 GPU 训练（关闭终端后继续运行）
#
# Usage:
#   ./baselines/start_training.sh              # 默认训练所有 curriculum
#   ./baselines/start_training.sh seeds        # 多种子训练
#
# 查看状态:
#   tail -f baselines/results/train_main.log
#   tail -f baselines/results/logs_*/beginner.log
#

cd "$(dirname "$0")/.."

MODE=${1:-"curriculum"}
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
MAIN_LOG="baselines/results/train_main_${TIMESTAMP}.log"

mkdir -p baselines/results

echo "========================================"
echo "Starting background training..."
echo "========================================"
echo "Mode: $MODE"
echo "Main log: $MAIN_LOG"
echo ""

# 使用 nohup 后台运行
nohup ./baselines/multi_gpu_train.sh "$MODE" > "$MAIN_LOG" 2>&1 &
MAIN_PID=$!

echo "Training started! PID: $MAIN_PID"
echo ""
echo "Commands:"
echo "  查看主日志:   tail -f $MAIN_LOG"
echo "  查看 GPU:     watch -n 1 nvidia-smi"
echo "  查看进程:     ps aux | grep train"
echo "  停止训练:     kill $MAIN_PID"
echo ""
echo "PID saved to: baselines/results/training.pid"
echo $MAIN_PID > baselines/results/training.pid

echo "========================================"
echo "You can now safely close the terminal!"
echo "========================================"
