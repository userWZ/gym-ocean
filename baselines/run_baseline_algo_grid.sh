#!/bin/bash
# =============================================================================
# Baseline Algo Grid: PPO + SAC (地形跟踪)
# 训练 + 评估 + 汇总（统一走 safe_rl/evaluate.py 指标口径）
# =============================================================================

set -euo pipefail

PROJECT_ROOT="/home/wzh/gym-ocean"
PYTHON_BIN="/home/wzh/anaconda3/envs/auv/bin/python"
cd "$PROJECT_ROOT"

DATE_TAG=$(date +%Y%m%d_%H%M%S)
BASE_DIR="${BG_BASE_DIR:-baselines/results/baseline_algo_grid_${DATE_TAG}}"
LOG_DIR="$BASE_DIR/logs"
mkdir -p "$LOG_DIR"

BG_SCENARIOS="${BG_SCENARIOS:-terrain_following/curriculum_v2/level3_hard terrain_following/safe_rl/stage6_extreme_terrain_only terrain_following/safe_rl/stage7_nightmare_terrain_only}"
BG_ALGOS="${BG_ALGOS:-ppo sac}"
BG_SEEDS="${BG_SEEDS:-42 123}"
BG_TIMESTEPS_GRID="${BG_TIMESTEPS_GRID:-200000 400000}"
BG_N_ENVS="${BG_N_ENVS:-8}"
BG_EVAL_EPISODES="${BG_EVAL_EPISODES:-10}"
BG_EVAL_SEEDS="${BG_EVAL_SEEDS:-42,123,456}"

read -r -a SCENARIOS_ARR <<< "$BG_SCENARIOS"
read -r -a ALGOS_ARR <<< "$BG_ALGOS"
read -r -a SEEDS_ARR <<< "$BG_SEEDS"
read -r -a TIMESTEPS_ARR <<< "$BG_TIMESTEPS_GRID"

MANIFEST="$BASE_DIR/manifest.csv"
if [ ! -f "$MANIFEST" ]; then
  echo "run_id,algo,scenario,seed,timesteps,config,train_dir,model_path,eval_json" > "$MANIFEST"
fi

run_id=0
for algo in "${ALGOS_ARR[@]}"; do
  if [ "$algo" = "ppo" ]; then
    config_file="baselines/configs/ppo_v2.yaml"
  elif [ "$algo" = "sac" ]; then
    config_file="baselines/configs/sac.yaml"
  else
    echo "Unsupported algo: $algo"
    exit 1
  fi

  for scenario in "${SCENARIOS_ARR[@]}"; do
    scenario_parent=$(dirname "$scenario")
    scenario_base=$(basename "$scenario")

    for t in "${TIMESTEPS_ARR[@]}"; do
      for seed in "${SEEDS_ARR[@]}"; do
        run_id=$((run_id + 1))
        exp_tag="bg_${run_id}_${algo}_${scenario_base}_t${t}_s${seed}"
        train_log="$LOG_DIR/${exp_tag}.log"
        eval_json="$BASE_DIR/${exp_tag}.json"

        if [ -f "$eval_json" ]; then
          echo "[$(date '+%F %T')] --- SKIP $exp_tag (eval exists)"
          continue
        fi

        echo "[$(date '+%F %T')] >>> TRAIN $exp_tag"
        $PYTHON_BIN baselines/train.py \
          --scenario "$scenario" \
          --algo "$algo" \
          --config "$config_file" \
          --timesteps "$t" \
          --n-envs "$BG_N_ENVS" \
          --seed "$seed" \
          > "$train_log" 2>&1

        train_dir=$(ls -td baselines/results/"$scenario_parent"/"${scenario_base}_${algo}_"* | head -1)
        model_path="$train_dir/final_model.zip"

        echo "[$(date '+%F %T')] >>> EVAL  $exp_tag"
        $PYTHON_BIN safe_rl/evaluate.py \
          --model "$model_path" \
          --scenario "$scenario" \
          --episodes "$BG_EVAL_EPISODES" \
          --seeds "$BG_EVAL_SEEDS" \
          --output "$eval_json" \
          --verbose 0 >/dev/null 2>&1

        echo "$run_id,$algo,$scenario,$seed,$t,$config_file,$train_dir,$model_path,$eval_json" >> "$MANIFEST"
        echo "[$(date '+%F %T')] <<< DONE  $exp_tag"
      done
    done
  done
done

export BG_GRID_BASE_DIR="$BASE_DIR"
$PYTHON_BIN - <<'PY'
import csv
import json
import os
from pathlib import Path
import pandas as pd

base = Path(os.environ["BG_GRID_BASE_DIR"])
manifest = base / "manifest.csv"
rows = []

with manifest.open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for r in reader:
        p = Path(r["eval_json"])
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        rows.append({
            "algo": r["algo"],
            "scenario": r["scenario"],
            "seed": int(r["seed"]),
            "timesteps": int(r["timesteps"]),
            "reward": d["avg_reward"],
            "csr%": d["constraint_satisfaction_rate"] * 100,
            "collision%": d["collision_rate"] * 100,
            "cte": d["avg_cross_track_error"],
            "clearance_err": d["avg_clearance_error"],
            "progress%": d["avg_progress"] * 100,
            "min_clearance": d["avg_min_clearance"],
            "model_path": r["model_path"],
        })

if not rows:
    raise SystemExit("No evaluation rows found")

df = pd.DataFrame(rows)
df.to_csv(base / "summary_raw.csv", index=False)

agg = (
    df.groupby(["algo", "scenario", "timesteps"], as_index=False)
      .agg(
          reward_mean=("reward", "mean"),
          reward_std=("reward", "std"),
          csr_mean=("csr%", "mean"),
          collision_mean=("collision%", "mean"),
          progress_mean=("progress%", "mean"),
          min_clearance_mean=("min_clearance", "mean"),
      )
      .sort_values(["scenario", "algo", "timesteps"])
)
agg.to_csv(base / "summary.csv", index=False)

print(agg.to_string(index=False))
print("\nSaved:", base / "summary.csv")
PY

echo "[$(date '+%F %T')] Baseline algo grid finished: $BASE_DIR/summary.csv"
