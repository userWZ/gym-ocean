#!/bin/bash
#
# 停止所有训练进程
#

echo "Stopping all training processes..."

# 停止 Python 训练进程
pkill -f "train_v2.py" 2>/dev/null || true
pkill -f "quick_train.py" 2>/dev/null || true

# 清理 PID 文件
rm -f baselines/results/training.pid

echo "Done."
echo ""
echo "Check remaining processes:"
ps aux | grep -E "(train_v2|quick_train)" | grep -v grep || echo "No training processes running."
