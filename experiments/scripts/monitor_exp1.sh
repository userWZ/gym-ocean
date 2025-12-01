#!/bin/bash
# Real-time monitoring script for Experiment 1

echo "=========================================="
echo "Experiment 1 - Training Progress Monitor"
echo "=========================================="
echo ""

# Check running processes
RUNNING=$(ps aux | grep "train.py" | grep -v grep | wc -l)
echo "Active training processes: $RUNNING"
echo ""

# Check batch log
echo "Latest batch log:"
tail -10 exp1_batch.log
echo ""

# Check progress of all experiments
echo "Progress Summary:"
echo "----------------------------------------"
for dir in experiments/safe_rl/results/exp1_*/ppo_*/; do
    if [ -f "$dir/progress.csv" ]; then
        LAST_LINE=$(tail -1 "$dir/progress.csv")
        STEPS=$(echo "$LAST_LINE" | cut -d',' -f1)
        DIR_NAME=$(basename $(dirname "$dir"))
        echo "$DIR_NAME: $STEPS steps"
    fi
done
echo ""

# Count completed experiments
COMPLETED=$(find experiments/safe_rl/results/exp1_* -name "final_model.pt" | wc -l)
echo "Completed: $COMPLETED / 15"
echo ""

# Estimated remaining time
if [ $RUNNING -gt 0 ]; then
    echo "Status: RUNNING"
else
    echo "Status: IDLE (check if script finished)"
fi
