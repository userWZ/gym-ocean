#!/bin/bash
# =============================================================================
# 有路径地形跟踪（terrain_following_v2）网格训练 + 评估 + 汇总
# =============================================================================

set -euo pipefail

PROJECT_ROOT="/home/wzh/gym-ocean"
PYTHON_BIN="/home/wzh/anaconda3/envs/auv/bin/python"
cd "$PROJECT_ROOT"

DATE_TAG=$(date +%Y%m%d_%H%M%S)
BASE_DIR="${TF_BASE_DIR:-baselines/results/terrain_path_grid_${DATE_TAG}}"
LOG_DIR="$BASE_DIR/logs"
mkdir -p "$LOG_DIR"

TF_SCENARIOS="${TF_SCENARIOS:-terrain_following/curriculum_v2/level1_basic terrain_following/curriculum_v2/level2_moderate terrain_following/curriculum_v2/level3_hard}"
TF_SEEDS="${TF_SEEDS:-42 123}"
TF_TIMESTEPS_GRID="${TF_TIMESTEPS_GRID:-120000 240000}"
TF_N_ENVS="${TF_N_ENVS:-8}"
TF_ALGO="${TF_ALGO:-ppo}"
TF_CONFIG="${TF_CONFIG:-baselines/configs/ppo_v2.yaml}"
TF_EVAL_EPISODES="${TF_EVAL_EPISODES:-10}"
TF_EVAL_SEEDS="${TF_EVAL_SEEDS:-42,123,456}"

read -r -a SCENARIOS_ARR <<< "$TF_SCENARIOS"
read -r -a SEEDS_ARR <<< "$TF_SEEDS"
read -r -a TIMESTEPS_ARR <<< "$TF_TIMESTEPS_GRID"

MANIFEST="$BASE_DIR/manifest.csv"
if [ ! -f "$MANIFEST" ]; then
  echo "run_id,scenario,seed,timesteps,train_dir,model_path,eval_json" > "$MANIFEST"
fi

run_id=0
for scenario in "${SCENARIOS_ARR[@]}"; do
  scenario_parent=$(dirname "$scenario")
  scenario_base=$(basename "$scenario")

  for t in "${TIMESTEPS_ARR[@]}"; do
    for seed in "${SEEDS_ARR[@]}"; do
      run_id=$((run_id + 1))
      exp_tag="tf_${run_id}_${scenario_base}_t${t}_s${seed}"
      train_log="$LOG_DIR/${exp_tag}.log"
      eval_json="$BASE_DIR/${exp_tag}.json"

      if [ -f "$eval_json" ]; then
        echo "[$(date '+%F %T')] --- SKIP $exp_tag (eval exists)"
        continue
      fi

      echo "[$(date '+%F %T')] >>> TRAIN $exp_tag"
      $PYTHON_BIN baselines/train.py \
        --scenario "$scenario" \
        --algo "$TF_ALGO" \
        --config "$TF_CONFIG" \
        --timesteps "$t" \
        --n-envs "$TF_N_ENVS" \
        --seed "$seed" \
        > "$train_log" 2>&1

      train_dir=$(ls -td baselines/results/"$scenario_parent"/"${scenario_base}_${TF_ALGO}_"* | head -1)
      model_path="$train_dir/final_model.zip"

      echo "[$(date '+%F %T')] >>> EVAL  $exp_tag"
      $PYTHON_BIN safe_rl/evaluate.py \
        --model "$model_path" \
        --scenario "$scenario" \
        --episodes "$TF_EVAL_EPISODES" \
        --seeds "$TF_EVAL_SEEDS" \
        --output "$eval_json" \
        --verbose 0 >/dev/null 2>&1

      echo "$run_id,$scenario,$seed,$t,$train_dir,$model_path,$eval_json" >> "$MANIFEST"
      echo "[$(date '+%F %T')] <<< DONE  $exp_tag"
    done
  done
done

export TF_GRID_BASE_DIR="$BASE_DIR"
$PYTHON_BIN - <<'PY'
import csv
import json
import os
from pathlib import Path
import pandas as pd

base = Path(os.environ["TF_GRID_BASE_DIR"])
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
    df.groupby(["scenario", "timesteps"], as_index=False)
      .agg(
          reward_mean=("reward", "mean"),
          reward_std=("reward", "std"),
          csr_mean=("csr%", "mean"),
          collision_mean=("collision%", "mean"),
          progress_mean=("progress%", "mean"),
          min_clearance_mean=("min_clearance", "mean"),
      )
      .sort_values(["scenario", "timesteps"])
)
agg.to_csv(base / "summary.csv", index=False)

print(agg.to_string(index=False))
print("\nSaved:", base / "summary.csv")
PY

echo "[$(date '+%F %T')] Terrain path grid finished: $BASE_DIR/summary.csv"
