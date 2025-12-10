#!/bin/bash
#
# Multi-GPU parallel training script
# 在 4 块 GPU 上同时训练不同的 curriculum 阶段
#
# Usage:
#   ./baselines/multi_gpu_train.sh                    # 并行训练所有阶段
#   ./baselines/multi_gpu_train.sh --seeds            # 同一场景多种子训练
#
# 后台运行（关闭终端后继续）:
#   nohup ./baselines/multi_gpu_train.sh > train.log 2>&1 &
#   # 或使用 screen/tmux
#

set -e
cd "$(dirname "$0")/.."

N_ENVS=${N_ENVS:-16}    # 3090 显存充足，默认 16 个并行环境
SEED=${SEED:-42}
MODE=${1:-"curriculum"}

# 检测是否在后台运行
if [ -t 0 ]; then
    INTERACTIVE=true
else
    INTERACTIVE=false
fi

echo "========================================"
echo "Multi-GPU Training (4x 3090)"
echo "========================================"
echo "Mode: $MODE"
echo "Parallel envs per GPU: $N_ENVS"
echo "========================================"

# 创建日志目录
LOG_DIR="baselines/results/logs_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"

if [ "$MODE" == "--seeds" ] || [ "$MODE" == "seeds" ]; then
    # 模式2: 同一场景，不同种子（用于统计稳定性）
    SCENARIO="path_following/curriculum/beginner"
    TIMESTEPS=500000
    
    echo "Training $SCENARIO with 4 different seeds..."
    echo ""
    
    CUDA_VISIBLE_DEVICES=0 python baselines/train_v2.py \
        --scenario $SCENARIO \
        --total_timesteps $TIMESTEPS \
        --n_envs $N_ENVS \
        --seed 42 \
        > "$LOG_DIR/seed_42.log" 2>&1 &
    PID0=$!
    
    CUDA_VISIBLE_DEVICES=1 python baselines/train_v2.py \
        --scenario $SCENARIO \
        --total_timesteps $TIMESTEPS \
        --n_envs $N_ENVS \
        --seed 123 \
        > "$LOG_DIR/seed_123.log" 2>&1 &
    PID1=$!
    
    CUDA_VISIBLE_DEVICES=2 python baselines/train_v2.py \
        --scenario $SCENARIO \
        --total_timesteps $TIMESTEPS \
        --n_envs $N_ENVS \
        --seed 456 \
        > "$LOG_DIR/seed_456.log" 2>&1 &
    PID2=$!
    
    CUDA_VISIBLE_DEVICES=3 python baselines/train_v2.py \
        --scenario $SCENARIO \
        --total_timesteps $TIMESTEPS \
        --n_envs $N_ENVS \
        --seed 789 \
        > "$LOG_DIR/seed_789.log" 2>&1 &
    PID3=$!

else
    # 模式1: 并行训练 4 个 curriculum 阶段
    echo "Training 4 curriculum stages in parallel..."
    echo "  GPU 0: beginner (500k steps)"
    echo "  GPU 1: intermediate (1M steps)"
    echo "  GPU 2: proficient (1.5M steps)"
    echo "  GPU 3: advanced (2M steps)"
    echo ""
    
    CUDA_VISIBLE_DEVICES=0 python baselines/train_v2.py \
        --scenario path_following/curriculum/beginner \
        --total_timesteps 500000 \
        --n_envs $N_ENVS \
        --seed $SEED \
        > "$LOG_DIR/beginner.log" 2>&1 &
    PID0=$!
    
    CUDA_VISIBLE_DEVICES=1 python baselines/train_v2.py \
        --scenario path_following/curriculum/intermediate \
        --total_timesteps 1000000 \
        --n_envs $N_ENVS \
        --seed $SEED \
        > "$LOG_DIR/intermediate.log" 2>&1 &
    PID1=$!
    
    CUDA_VISIBLE_DEVICES=2 python baselines/train_v2.py \
        --scenario path_following/curriculum/proficient \
        --total_timesteps 1500000 \
        --n_envs $N_ENVS \
        --seed $SEED \
        > "$LOG_DIR/proficient.log" 2>&1 &
    PID2=$!
    
    CUDA_VISIBLE_DEVICES=3 python baselines/train_v2.py \
        --scenario path_following/curriculum/advanced \
        --total_timesteps 2000000 \
        --n_envs $N_ENVS \
        --seed $SEED \
        > "$LOG_DIR/advanced.log" 2>&1 &
    PID3=$!
fi

echo "Training started! PIDs: $PID0, $PID1, $PID2, $PID3"
echo "Logs: $LOG_DIR/"
echo ""
echo "Monitor progress:"
echo "  tail -f $LOG_DIR/*.log"
echo ""
echo "View TensorBoard:"
echo "  tensorboard --logdir baselines/results"
echo ""
echo "Waiting for all jobs to complete..."

# 等待所有任务完成
wait $PID0 $PID1 $PID2 $PID3

echo ""
echo "========================================"
echo "All training jobs completed!"
echo "========================================"
