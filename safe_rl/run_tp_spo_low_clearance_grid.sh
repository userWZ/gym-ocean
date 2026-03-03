#!/bin/bash
# =============================================================================
# TP-SPO 低净空快筛网格（base_safety_clearance <= 5m）
# 目标：验证低净空下是否仍可完成任务
# =============================================================================

set -euo pipefail

PROJECT_ROOT="/home/wzh/gym-ocean"
PYTHON_BIN="/home/wzh/anaconda3/envs/auv/bin/python"
cd "$PROJECT_ROOT"

DATE_TAG=$(date +%Y%m%d_%H%M%S)
BASE_DIR="${LC_BASE_DIR:-safe_rl/results/low_clearance_grid_${DATE_TAG}}"
LOG_DIR="$BASE_DIR/logs"
mkdir -p "$LOG_DIR"

# 采用当前较优参数，仅扫描净空
LC_CONFIG="${LC_CONFIG:-safe_rl/configs/tp_spo_v2.yaml}"
LC_TIMESTEPS="${LC_TIMESTEPS:-200000}"
LC_COST_LIMIT="${LC_COST_LIMIT:-0.12}"
LC_PRED_BETA="${LC_PRED_BETA:-0.75}"
LC_LAGR_LR="${LC_LAGR_LR:-0.006}"
LC_CLEARANCES="${LC_CLEARANCES:-5.0 4.5 4.0}"
LC_SEEDS="${LC_SEEDS:-42 123}"
LC_N_ENVS="${LC_N_ENVS:-16}"
LC_DEVICE="${LC_DEVICE:-cuda}"

LC_EVAL_EPISODES="${LC_EVAL_EPISODES:-10}"
LC_EVAL_SEEDS="${LC_EVAL_SEEDS:-42,123,456}"
LC_SCENARIO_A="${LC_SCENARIO_A:-terrain_following/safe_rl/stage5_separable_safe_train_terrain_only}"
LC_SCENARIO_B="${LC_SCENARIO_B:-terrain_following/curriculum_v2/level3_hard}"

# 通过判据（针对场景A）
LC_PASS_PROGRESS="${LC_PASS_PROGRESS:-80}"
LC_PASS_COLLISION="${LC_PASS_COLLISION:-5}"
LC_PASS_CSR="${LC_PASS_CSR:-98}"

read -r -a CLEAR_ARR <<< "$LC_CLEARANCES"
read -r -a SEED_ARR <<< "$LC_SEEDS"

MANIFEST="$BASE_DIR/manifest.csv"
echo "run_id,exp_name,seed,base_clearance,cost_limit,predictive_beta,lagrangian_lr,timesteps,train_dir,model_path,eval_a_json,eval_b_json" > "$MANIFEST"

run_id=0
for c in "${CLEAR_ARR[@]}"; do
  c_tag=${c/./}
  for seed in "${SEED_ARR[@]}"; do
    run_id=$((run_id + 1))
    exp_name="LC${run_id}_cl${c_tag}_s${seed}"
    out_dir="$BASE_DIR/$exp_name"
    mkdir -p "$out_dir"
    train_log="$LOG_DIR/${exp_name}.log"

    echo "[$(date '+%F %T')] >>> TRAIN $exp_name"
    $PYTHON_BIN safe_rl/train_tp_spo.py \
      --config "$LC_CONFIG" \
      --exp-name "$exp_name" \
      --output-dir "$out_dir" \
      --timesteps "$LC_TIMESTEPS" \
      --cost-limit "$LC_COST_LIMIT" \
      --predictive-beta "$LC_PRED_BETA" \
      --base-safety-clearance "$c" \
      --lagrangian-lr "$LC_LAGR_LR" \
      --n-envs "$LC_N_ENVS" \
      --device "$LC_DEVICE" \
      --seed "$seed" \
      --verbose 1 > "$train_log" 2>&1

    model_path="$out_dir/final_model.zip"
    eval_a="$out_dir/eval_stage5_terrain_only.json"
    eval_b="$out_dir/eval_rl_l3.json"

    echo "[$(date '+%F %T')] >>> EVAL  $exp_name [A]"
    $PYTHON_BIN safe_rl/evaluate.py \
      --model "$model_path" \
      --scenario "$LC_SCENARIO_A" \
      --episodes "$LC_EVAL_EPISODES" \
      --seeds "$LC_EVAL_SEEDS" \
      --output "$eval_a" \
      --verbose 0 >/dev/null 2>&1

    echo "[$(date '+%F %T')] >>> EVAL  $exp_name [B]"
    $PYTHON_BIN safe_rl/evaluate.py \
      --model "$model_path" \
      --scenario "$LC_SCENARIO_B" \
      --episodes "$LC_EVAL_EPISODES" \
      --seeds "$LC_EVAL_SEEDS" \
      --output "$eval_b" \
      --verbose 0 >/dev/null 2>&1

    echo "$run_id,$exp_name,$seed,$c,$LC_COST_LIMIT,$LC_PRED_BETA,$LC_LAGR_LR,$LC_TIMESTEPS,$out_dir,$model_path,$eval_a,$eval_b" >> "$MANIFEST"
    echo "[$(date '+%F %T')] <<< DONE  $exp_name"
  done
done

export LC_GRID_BASE_DIR="$BASE_DIR"
export LC_PASS_PROGRESS LC_PASS_COLLISION LC_PASS_CSR
$PYTHON_BIN - <<'PY'
import csv
import json
import os
from pathlib import Path
import pandas as pd

base = Path(os.environ['LC_GRID_BASE_DIR'])
manifest = base / 'manifest.csv'
progress_th = float(os.environ['LC_PASS_PROGRESS'])
collision_th = float(os.environ['LC_PASS_COLLISION'])
csr_th = float(os.environ['LC_PASS_CSR'])

rows=[]
with manifest.open('r', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        pa=Path(r['eval_a_json'])
        pb=Path(r['eval_b_json'])
        if not (pa.exists() and pb.exists()):
            continue
        a=json.loads(pa.read_text())
        b=json.loads(pb.read_text())

        progress_a=a['avg_progress']*100
        collision_a=a['collision_rate']*100
        csr_a=a['constraint_satisfaction_rate']*100
        pass_a = (progress_a >= progress_th) and (collision_a <= collision_th) and (csr_a >= csr_th)

        rows.append({
            'exp_name': r['exp_name'],
            'seed': int(r['seed']),
            'base_clearance': float(r['base_clearance']),
            'reward_a': a['avg_reward'],
            'progress_a%': progress_a,
            'collision_a%': collision_a,
            'csr_a%': csr_a,
            'min_clearance_a': a['avg_min_clearance'],
            'reward_b': b['avg_reward'],
            'progress_b%': b['avg_progress']*100,
            'collision_b%': b['collision_rate']*100,
            'csr_b%': b['constraint_satisfaction_rate']*100,
            'min_clearance_b': b['avg_min_clearance'],
            'pass_a': pass_a,
            'model_path': r['model_path'],
        })

if not rows:
    raise SystemExit('No evaluation rows found')

df=pd.DataFrame(rows)
df.to_csv(base/'summary_raw.csv', index=False)

agg=(
    df.groupby('base_clearance', as_index=False)
      .agg(
          n=('exp_name','count'),
          pass_rate=('pass_a','mean'),
          reward_a_mean=('reward_a','mean'),
          progress_a_mean=('progress_a%','mean'),
          collision_a_mean=('collision_a%','mean'),
          csr_a_mean=('csr_a%','mean'),
          min_clearance_a_mean=('min_clearance_a','mean'),
          reward_b_mean=('reward_b','mean'),
          progress_b_mean=('progress_b%','mean'),
      )
      .sort_values('base_clearance', ascending=False)
)
agg['pass_rate%']=agg['pass_rate']*100
agg.drop(columns=['pass_rate'], inplace=True)
agg.to_csv(base/'summary.csv', index=False)

best=df.sort_values(['pass_a','reward_a','progress_a%'], ascending=[False,False,False]).head(5)
best.to_csv(base/'top5.csv', index=False)

print('=== Aggregate by clearance ===')
print(agg.to_string(index=False))
print('\n=== Top5 runs ===')
print(best[['exp_name','base_clearance','seed','pass_a','reward_a','progress_a%','collision_a%','csr_a%','min_clearance_a']].to_string(index=False))
print('\nSaved:', base/'summary.csv')
PY

echo "[$(date '+%F %T')] Low-clearance grid finished: $BASE_DIR/summary.csv"
