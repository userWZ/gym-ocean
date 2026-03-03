#!/bin/bash
# =============================================================================
# TP-SPO 夜间网格训练 + 快速验证
# =============================================================================
# 默认网格（可用环境变量覆盖）:
#   TP_COST_GRID="0.05 0.08 0.12"
#   TP_BETA_GRID="0.45 0.60 0.75"
#   TP_CLEARANCE_GRID="9.0 10.0"
#   TP_LR_GRID="0.006"
#   TP_N_ENVS="16"
#   TP_DEVICE="cuda"
#
# 使用示例:
#   bash safe_rl/run_tp_spo_grid_overnight.sh
#   TP_TIMESTEPS=600000 TP_EPISODES=20 bash safe_rl/run_tp_spo_grid_overnight.sh
# =============================================================================

set -euo pipefail

PROJECT_ROOT="/home/wzh/gym-ocean"
PYTHON_BIN="/home/wzh/anaconda3/envs/auv/bin/python"
cd "$PROJECT_ROOT"

DATE_TAG=$(date +%Y%m%d_%H%M%S)
BASE_DIR="${OVERNIGHT_BASE_DIR:-safe_rl/results/overnight_grid_${DATE_TAG}}"
LOG_DIR="$BASE_DIR/logs"
mkdir -p "$LOG_DIR"

TP_TIMESTEPS="${TP_TIMESTEPS:-400000}"
TP_EPISODES="${TP_EPISODES:-10}"
TP_SEEDS="${TP_SEEDS:-42,123,456}"
TP_VERBOSE="${TP_VERBOSE:-0}"
TP_N_ENVS="${TP_N_ENVS:-16}"
TP_DEVICE="${TP_DEVICE:-cuda}"

TP_COST_GRID="${TP_COST_GRID:-0.05 0.08 0.12}"
TP_BETA_GRID="${TP_BETA_GRID:-0.45 0.60 0.75}"
TP_CLEARANCE_GRID="${TP_CLEARANCE_GRID:-9.0 10.0}"
TP_LR_GRID="${TP_LR_GRID:-0.006}"

read -r -a COST_ARR <<< "$TP_COST_GRID"
read -r -a BETA_ARR <<< "$TP_BETA_GRID"
read -r -a CLR_ARR <<< "$TP_CLEARANCE_GRID"
read -r -a LR_ARR <<< "$TP_LR_GRID"

SCENARIO_A="terrain_following/safe_rl/stage5_separable_safe_train_terrain_only"
SCENARIO_B="terrain_following/curriculum_v2/level3_hard"

MANIFEST="$BASE_DIR/manifest.csv"
if [ ! -f "$MANIFEST" ]; then
  echo "run_id,exp_name,cost_limit,predictive_beta,base_clearance,lagrangian_lr,train_dir,eval_a_json,eval_b_json" > "$MANIFEST"
fi

run_idx=0
for cl in "${COST_ARR[@]}"; do
  for beta in "${BETA_ARR[@]}"; do
    for clr in "${CLR_ARR[@]}"; do
      for lr in "${LR_ARR[@]}"; do
        run_idx=$((run_idx+1))

        cl_tag=$(echo "$cl" | sed 's/\.//g')
        beta_tag=$(echo "$beta" | sed 's/\.//g')
        clr_tag=$(echo "$clr" | sed 's/\.//g')
        lr_tag=$(echo "$lr" | sed 's/\.//g')

        exp_name="grid_${run_idx}_cl${cl_tag}_b${beta_tag}_c${clr_tag}_lr${lr_tag}"
        train_dir="$BASE_DIR/$exp_name"
        train_log="$LOG_DIR/${exp_name}.log"

        model_path="$train_dir/final_model.zip"
        eval_a_json="$train_dir/eval_stage5_terrain_only.json"
        eval_b_json="$train_dir/eval_rl_l3.json"

        if [ -f "$model_path" ] && [ -f "$eval_a_json" ] && [ -f "$eval_b_json" ]; then
          echo "[$(date '+%F %T')] --- SKIP $exp_name (already completed)"
          if ! grep -q ",$exp_name," "$MANIFEST"; then
            echo "$run_idx,$exp_name,$cl,$beta,$clr,$lr,$train_dir,$eval_a_json,$eval_b_json" >> "$MANIFEST"
          fi
          continue
        fi

        echo "[$(date '+%F %T')] >>> START $exp_name"

        $PYTHON_BIN safe_rl/train_tp_spo.py \
          --config safe_rl/configs/tp_spo_e10_terrain_only_clean.yaml \
          --exp-name "$exp_name" \
          --output-dir "$train_dir" \
          --timesteps "$TP_TIMESTEPS" \
          --n-envs "$TP_N_ENVS" \
          --device "$TP_DEVICE" \
          --cost-limit "$cl" \
          --predictive-beta "$beta" \
          --base-safety-clearance "$clr" \
          --lagrangian-lr "$lr" \
          --verbose "$TP_VERBOSE" \
          > "$train_log" 2>&1

        $PYTHON_BIN safe_rl/evaluate.py \
          --model "$model_path" \
          --scenario "$SCENARIO_A" \
          --episodes "$TP_EPISODES" \
          --seeds "$TP_SEEDS" \
          --output "$eval_a_json" \
          --verbose 0 >/dev/null 2>&1

        $PYTHON_BIN safe_rl/evaluate.py \
          --model "$model_path" \
          --scenario "$SCENARIO_B" \
          --episodes "$TP_EPISODES" \
          --seeds "$TP_SEEDS" \
          --output "$eval_b_json" \
          --verbose 0 >/dev/null 2>&1

        if ! grep -q ",$exp_name," "$MANIFEST"; then
          echo "$run_idx,$exp_name,$cl,$beta,$clr,$lr,$train_dir,$eval_a_json,$eval_b_json" >> "$MANIFEST"
        fi

        echo "[$(date '+%F %T')] <<< DONE $exp_name"
      done
    done
  done
done

export GRID_BASE_DIR="$BASE_DIR"
$PYTHON_BIN - <<'PY'
import csv
import json
import os
from pathlib import Path
import pandas as pd

base = Path(os.environ["GRID_BASE_DIR"])
manifest = base / "manifest.csv"
rows = []
with manifest.open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for r in reader:
        p_a = Path(r["eval_a_json"])
        p_b = Path(r["eval_b_json"])
        if not p_a.exists() or not p_b.exists():
            continue
        a = json.loads(p_a.read_text())
        b = json.loads(p_b.read_text())

        # 组合得分（可按需求调整）
        score = (
            0.45 * a["avg_reward"]
            + 0.25 * b["avg_reward"]
            + 1200.0 * a["constraint_satisfaction_rate"]
            + 800.0 * b["constraint_satisfaction_rate"]
            - 1000.0 * a["collision_rate"]
            - 800.0 * b["collision_rate"]
        )

        rows.append({
            "exp_name": r["exp_name"],
            "cost_limit": float(r["cost_limit"]),
            "predictive_beta": float(r["predictive_beta"]),
            "base_clearance": float(r["base_clearance"]),
            "lagrangian_lr": float(r["lagrangian_lr"]),
            "reward_stage5": a["avg_reward"],
            "csr_stage5": a["constraint_satisfaction_rate"] * 100,
            "collision_stage5": a["collision_rate"] * 100,
            "reward_rl_l3": b["avg_reward"],
            "csr_rl_l3": b["constraint_satisfaction_rate"] * 100,
            "collision_rl_l3": b["collision_rate"] * 100,
            "composite_score": score,
            "train_dir": r["train_dir"],
        })

if not rows:
    raise SystemExit("No rows aggregated.")

df = pd.DataFrame(rows).sort_values("composite_score", ascending=False)
df.to_csv(base / "grid_summary.csv", index=False)

topk = df.head(5).copy()
topk.to_csv(base / "top5.csv", index=False)

(base / "README_RESULT.txt").write_text(
    "Grid completed. See grid_summary.csv and top5.csv.\n"
    f"Total runs: {len(df)}\n"
    f"Best exp: {topk.iloc[0]['exp_name']}\n",
    encoding="utf-8"
)

print(df.head(10).to_string(index=False))
print("\nSaved:", base / "grid_summary.csv")
print("Saved:", base / "top5.csv")
PY

echo "[$(date '+%F %T')] All grid runs completed."
echo "Results: $BASE_DIR/grid_summary.csv"
