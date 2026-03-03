#!/bin/bash
# =============================================================================
# TP-SPO 网格实验 watchdog（6小时自动守护）
# =============================================================================
# 功能：
# 1) 监控网格总控进程是否存在
# 2) 若意外退出且未完成，则自动续跑
# 3) 检测日志长时间无更新，触发重启
#
# 使用：
#   bash safe_rl/watchdog_tp_spo_grid.sh safe_rl/results/overnight_grid_xxx 6
# =============================================================================

set -euo pipefail

PROJECT_ROOT="/home/wzh/gym-ocean"
cd "$PROJECT_ROOT"

BASE_DIR="${1:-}"
HOURS="${2:-6}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-300}"
STALL_MINUTES="${STALL_MINUTES:-45}"

if [ -z "$BASE_DIR" ]; then
  echo "Usage: bash safe_rl/watchdog_tp_spo_grid.sh <base_dir> [hours]"
  exit 1
fi

if [ ! -d "$BASE_DIR" ]; then
  echo "Base dir not found: $BASE_DIR"
  exit 1
fi

LOG_FILE="$BASE_DIR/watchdog.log"
END_TS=$(( $(date +%s) + HOURS * 3600 ))

echo "[$(date '+%F %T')] Watchdog start. BASE_DIR=$BASE_DIR HOURS=$HOURS" | tee -a "$LOG_FILE"

while [ "$(date +%s)" -lt "$END_TS" ]; do
  if [ -f "$BASE_DIR/grid_summary.csv" ]; then
    echo "[$(date '+%F %T')] Grid finished (grid_summary.csv found). Watchdog exit." | tee -a "$LOG_FILE"
    exit 0
  fi

  grid_pid=$(ps -ef | grep -F "bash safe_rl/run_tp_spo_grid_overnight.sh" | grep -v grep | awk '{print $2}' || true)
  train_pid=$(ps -ef | grep -F "safe_rl/train_tp_spo.py" | grep -F -- "--output-dir $BASE_DIR/" | grep -v grep | awk '{print $2}' || true)

  if [ -z "$grid_pid" ] && [ -z "$train_pid" ]; then
    echo "[$(date '+%F %T')] Grid process not found. Restarting..." | tee -a "$LOG_FILE"
    nohup env OVERNIGHT_BASE_DIR="$BASE_DIR" bash safe_rl/run_tp_spo_grid_overnight.sh >> "$BASE_DIR/restart.log" 2>&1 &
    sleep 10
  else
    latest_log=$(ls -t "$BASE_DIR"/logs/*.log 2>/dev/null | head -1 || true)
    if [ -n "$latest_log" ]; then
      now=$(date +%s)
      mtime=$(stat -c %Y "$latest_log")
      idle_min=$(( (now - mtime) / 60 ))
      if [ "$idle_min" -ge "$STALL_MINUTES" ]; then
        echo "[$(date '+%F %T')] Stall detected (${idle_min}min no log update). Restarting grid..." | tee -a "$LOG_FILE"
        pkill -f "safe_rl/train_tp_spo.py --config safe_rl/configs/tp_spo_e10_terrain_only_clean.yaml" || true
        pkill -f "bash safe_rl/run_tp_spo_grid_overnight.sh" || true
        sleep 5
        nohup env OVERNIGHT_BASE_DIR="$BASE_DIR" bash safe_rl/run_tp_spo_grid_overnight.sh >> "$BASE_DIR/restart.log" 2>&1 &
        sleep 10
      fi
    fi
  fi

  echo "[$(date '+%F %T')] Watchdog heartbeat." >> "$LOG_FILE"
  sleep "$CHECK_INTERVAL_SEC"
done

echo "[$(date '+%F %T')] Watchdog reached time limit (${HOURS}h). Exit." | tee -a "$LOG_FILE"
