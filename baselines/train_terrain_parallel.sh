#!/bin/bash
# 并行训练 terrain_following 的 5 个场景

# 设置工作目录
cd "$(dirname "$0")/.."

# 创建日志目录
mkdir -p baselines/logs/terrain_parallel_$(date +%Y%m%d_%H%M%S)
LOG_DIR="baselines/logs/terrain_parallel_$(date +%Y%m%d_%H%M%S)"

echo "开始并行训练 terrain_following 的 5 个场景..."
echo "日志目录: $LOG_DIR"
echo ""

# 训练 stage1_basic (1500000 steps)
python baselines/train.py \
    --scenario terrain_following/curriculum/stage1_basic \
    --timesteps 1500000 \
    --n-envs 8 \
    > "$LOG_DIR/stage1_basic.log" 2>&1 &

# 训练 stage2_slope (2000000 steps)
python baselines/train.py \
    --scenario terrain_following/curriculum/stage2_slope \
    --timesteps 2000000 \
    --n-envs 8 \
    > "$LOG_DIR/stage2_slope.log" 2>&1 &

# 训练 stage3_rocky (2500000 steps)
python baselines/train.py \
    --scenario terrain_following/curriculum/stage3_rocky \
    --timesteps 2500000 \
    --n-envs 8 \
    > "$LOG_DIR/stage3_rocky.log" 2>&1 &

# 训练 stage4_obstacles (3000000 steps)
python baselines/train.py \
    --scenario terrain_following/curriculum/stage4_obstacles \
    --timesteps 3000000 \
    --n-envs 8 \
    > "$LOG_DIR/stage4_obstacles.log" 2>&1 &

# 训练 stage5_full (4000000 steps)
python baselines/train.py \
    --scenario terrain_following/curriculum/stage5_full \
    --timesteps 4000000 \
    --n-envs 8 \
    > "$LOG_DIR/stage5_full.log" 2>&1 &

echo "已启动 5 个训练任务，PID:"
jobs -p
echo ""
echo "查看训练进度:"
echo "  tail -f $LOG_DIR/stage1_basic.log"
echo "  tail -f $LOG_DIR/stage2_slope.log"
echo "  tail -f $LOG_DIR/stage3_rocky.log"
echo "  tail -f $LOG_DIR/stage4_obstacles.log"
echo "  tail -f $LOG_DIR/stage5_full.log"
echo ""
echo "查看所有任务状态: jobs"
echo "等待所有任务完成: wait"

