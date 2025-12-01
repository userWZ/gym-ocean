#!/bin/bash
# Enhanced Batch Run Script with Notifications and Monitoring
# 增强版批量运行脚本：带通知、错误处理、自动备份

set -e

SEEDS="42 123 456 789 1024"
CONFIG_DIR="experiments/safe_rl/configs/exp1_main"
START_TIME=$(date +%s)
FAILED_RUNS=()

# 创建结果摘要文件
SUMMARY_FILE="exp1_summary_$(date +%Y%m%d_%H%M%S).txt"

# 日志函数
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$SUMMARY_FILE"
}

# 错误处理函数
handle_error() {
    local config=$1
    local seed=$2
    log "❌ ERROR: $config with seed $seed failed"
    FAILED_RUNS+=("$config-seed$seed")
}

# 发送通知
send_notification() {
    local subject=$1
    local message=$2

    # 邮件通知
    if [ -f "email_config.json" ]; then
        python3 -c "
from email_notifier import EmailNotifier
notifier = EmailNotifier()
notifier.send_email('$subject', '''$message''')
"
    fi

    # 终端通知（如果支持）
    if command -v notify-send &> /dev/null; then
        notify-send "$subject" "$message"
    fi
}

log "============================================================"
log "Experiment 1 - Main Comparison (Enhanced)"
log "============================================================"
log "Total: 15 runs (3 methods × 5 seeds)"
log "Start time: $(date)"
log "============================================================"

# PPO-Lagrangian
log ""
log "[1/3] Running PPO-Lagrangian..."
COMPLETED=0
for seed in $SEEDS; do
    log "  - Seed $seed..."
    if python3 experiments/safe_rl/train.py \
        --config ${CONFIG_DIR}/ppo_lag.yaml \
        --seed $seed; then
        COMPLETED=$((COMPLETED + 1))
        log "  ✓ Seed $seed completed ($COMPLETED/5)"
    else
        handle_error "ppo_lag" $seed
    fi
done
log "✓ PPO-Lagrangian completed: $COMPLETED/5 successful"

# PPO Unconstrained
log ""
log "[2/3] Running PPO Unconstrained..."
COMPLETED=0
for seed in $SEEDS; do
    log "  - Seed $seed..."
    if python3 experiments/safe_rl/train.py \
        --config ${CONFIG_DIR}/ppo_unconstrained.yaml \
        --seed $seed; then
        COMPLETED=$((COMPLETED + 1))
        log "  ✓ Seed $seed completed ($COMPLETED/5)"
    else
        handle_error "ppo_unconstrained" $seed
    fi
done
log "✓ PPO Unconstrained completed: $COMPLETED/5 successful"

# PPO-Penalty
log ""
log "[3/3] Running PPO-Penalty..."
COMPLETED=0
for seed in $SEEDS; do
    log "  - Seed $seed..."
    if python3 experiments/safe_rl/train.py \
        --config ${CONFIG_DIR}/ppo_penalty.yaml \
        --seed $seed; then
        COMPLETED=$((COMPLETED + 1))
        log "  ✓ Seed $seed completed ($COMPLETED/5)"
    else
        handle_error "ppo_penalty" $seed
    fi
done
log "✓ PPO-Penalty completed: $COMPLETED/5 successful"

# 计算总时间
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
HOURS=$((DURATION / 3600))
MINUTES=$(((DURATION % 3600) / 60))

log ""
log "============================================================"
log "Experiment 1 Batch Run Complete!"
log "============================================================"
log "End time: $(date)"
log "Total duration: ${HOURS}h ${MINUTES}m"
log "Failed runs: ${#FAILED_RUNS[@]}"

if [ ${#FAILED_RUNS[@]} -gt 0 ]; then
    log "Failed experiments:"
    for run in "${FAILED_RUNS[@]}"; do
        log "  - $run"
    done
fi

log "Results saved in: experiments/safe_rl/results/exp1_*"
log "Summary saved in: $SUMMARY_FILE"
log "============================================================"

# 发送完成通知
TOTAL_SUCCESS=$((15 - ${#FAILED_RUNS[@]}))
send_notification \
    "🎉 Experiment 1 Complete" \
    "Total: 15 runs
Successful: $TOTAL_SUCCESS
Failed: ${#FAILED_RUNS[@]}
Duration: ${HOURS}h ${MINUTES}m

Check results at: $(pwd)"

# 自动备份结果
log ""
log "Creating backup..."
BACKUP_DIR="backups/exp1_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BACKUP_DIR"
cp -r experiments/safe_rl/results/exp1_* "$BACKUP_DIR/" 2>/dev/null || true
cp "$SUMMARY_FILE" "$BACKUP_DIR/"
log "✓ Backup created: $BACKUP_DIR"

echo ""
echo "🎉 All done! Check $SUMMARY_FILE for details."
