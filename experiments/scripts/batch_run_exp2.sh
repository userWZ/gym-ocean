#!/bin/bash
# Batch run script for Experiment 2 - Cost Limit Ablation
# 测试不同的 cost limit 值对 PPO-Lagrangian 性能的影响
# 共 35 runs (7 cost limits × 5 seeds)

set -e

SEEDS="42 123 456 789 1024"
CONFIG_DIR="experiments/safe_rl/configs/exp2_cost_limit"
COST_LIMITS="10 15 20 25 30 40 50"

START_TIME=$(date +%s)
TOTAL_RUNS=35
COMPLETED_RUNS=0
FAILED_RUNS=()

# 日志文件
LOG_FILE="exp2_batch_$(date +%Y%m%d_%H%M%S).log"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

log "============================================================"
log "Experiment 2 - Cost Limit Ablation Study"
log "============================================================"
log "Cost limits: $COST_LIMITS"
log "Seeds: $SEEDS"
log "Total runs: $TOTAL_RUNS"
log "Start time: $(date)"
log "============================================================"

for cost in $COST_LIMITS; do
    log ""
    log ">>> Cost Limit = $cost"
    log "-----------------------------------------------------------"

    CONFIG_FILE="${CONFIG_DIR}/cost_${cost}.yaml"

    if [ ! -f "$CONFIG_FILE" ]; then
        log "ERROR: Config file not found: $CONFIG_FILE"
        continue
    fi

    for seed in $SEEDS; do
        COMPLETED_RUNS=$((COMPLETED_RUNS + 1))
        log "  [$COMPLETED_RUNS/$TOTAL_RUNS] Cost=$cost, Seed=$seed ..."

        if python3 experiments/safe_rl/train.py \
            --config "$CONFIG_FILE" \
            --seed $seed 2>&1 | tee -a "$LOG_FILE"; then
            log "  ✓ Completed: Cost=$cost, Seed=$seed"
        else
            log "  ✗ FAILED: Cost=$cost, Seed=$seed"
            FAILED_RUNS+=("cost${cost}_seed${seed}")
        fi
    done

    log ">>> Cost Limit = $cost completed"
done

# 计算总时间
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
HOURS=$((DURATION / 3600))
MINUTES=$(((DURATION % 3600) / 60))

log ""
log "============================================================"
log "Experiment 2 Complete!"
log "============================================================"
log "End time: $(date)"
log "Total duration: ${HOURS}h ${MINUTES}m"
log "Successful: $((TOTAL_RUNS - ${#FAILED_RUNS[@]}))/$TOTAL_RUNS"
log "Failed: ${#FAILED_RUNS[@]}"

if [ ${#FAILED_RUNS[@]} -gt 0 ]; then
    log ""
    log "Failed runs:"
    for run in "${FAILED_RUNS[@]}"; do
        log "  - $run"
    done
fi

log ""
log "Results saved in: experiments/safe_rl/results/exp2_cost_*"
log "Log file: $LOG_FILE"
log "============================================================"

echo ""
echo "Experiment 2 completed! Check $LOG_FILE for details."
