#!/bin/bash
# TensorBoard启动脚本
# 用法: ./scripts/start_tensorboard.sh [日志目录] [端口]

# 默认配置
DEFAULT_LOGDIR="./logs"
DEFAULT_PORT=6006

# 参数解析
LOGDIR=${1:-$DEFAULT_LOGDIR}
PORT=${2:-$DEFAULT_PORT}

# 检查日志目录
if [ ! -d "$LOGDIR" ]; then
    echo "警告: 日志目录 $LOGDIR 不存在，正在创建..."
    mkdir -p "$LOGDIR"
fi

# 启动TensorBoard
echo "启动TensorBoard..."
echo "日志目录: $LOGDIR"
echo "访问地址: http://localhost:$PORT"
echo "按 Ctrl+C 停止"
echo ""

tensorboard --logdir="$LOGDIR" --port=$PORT
