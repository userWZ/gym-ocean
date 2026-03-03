#!/usr/bin/env python3
"""
消融研究评估脚本 - 在所有消融训练完成后运行
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from datetime import datetime

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "safe_rl" / "results"
sys.path.insert(0, str(REPO_ROOT))


def evaluate_ablations():
    """对所有消融模型进行评估"""
    
    ablations = {
        "E6a_ablation_no_predictive": "Remove Predictive Cost",
        "E6b_ablation_no_dual_critic": "Remove Dual-Critic",
        "E6c_ablation_fixed_clearance": "Fixed Safety Clearance",
        "E6d_ablation_no_gradient": "No Gradient Awareness",
    }
    
    baseline = {
        "E6d_tp_spo_best2m": "TP-SPO Full (Baseline)"
    }
    
    print("\n" + "="*70)
    print(f"  TP-SPO Ablation Studies Evaluation - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    # 先评估消融模型
    for exp_name, description in ablations.items():
        result_dir = RESULTS_DIR / exp_name
        
        if not (result_dir / "final_model.zip").exists():
            print(f"\n⏳ {exp_name}: Model not found, skipping")
            continue
        
        # 检查是否已有评估结果
        eval_path = result_dir / "eval_20eps.json"
        if eval_path.exists():
            print(f"\n✅ {exp_name}: Already evaluated")
            data = json.loads(eval_path.read_text(encoding="utf-8"))
            print(f"   Reward: {data['avg_reward']:.1f} | CSR: {data['constraint_satisfaction_rate']*100:.2f}%")
            continue
        
        print(f"\n🔄 Evaluating {exp_name} ({description})...")
        cmd = [
            sys.executable, str(REPO_ROOT / "safe_rl" / "evaluate.py"),
            "--model", str(result_dir / "final_model.zip"),
            "--scenario", "terrain_following/curriculum_v2/level3_hard",
            "--episodes", "20",
            "--seeds", "42",
            "--output", str(eval_path),
            "--verbose", "0",
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=REPO_ROOT)
            if result.returncode == 0:
                print(f"   ✅ Evaluation completed")
            else:
                print(f"   ❌ Evaluation failed: {result.stderr[:200]}")
        except subprocess.TimeoutExpired:
            print(f"   ❌ Evaluation timeout")
        except Exception as e:
            print(f"   ❌ Error: {str(e)[:100]}")
    
    # 评估基线
    for exp_name, description in baseline.items():
        result_dir = RESULTS_DIR / exp_name
        
        if not (result_dir / "final_model.zip").exists():
            print(f"\n⏳ {exp_name}: Model not found, skipping")
            continue
        
        # 检查是否已有评估结果
        eval_path = result_dir / "eval_20eps.json"
        if eval_path.exists():
            print(f"\n✅ {exp_name}: Already evaluated (baseline)")
            continue
        
        print(f"\n🔄 Evaluating {exp_name} (baseline)...")
        cmd = [
            sys.executable, str(REPO_ROOT / "safe_rl" / "evaluate.py"),
            "--model", str(result_dir / "final_model.zip"),
            "--scenario", "terrain_following/curriculum_v2/level3_hard",
            "--episodes", "20",
            "--seeds", "42",
            "--output", str(eval_path),
            "--verbose", "0",
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=REPO_ROOT)
            if result.returncode == 0:
                print("   ✅ Baseline evaluation completed")
            else:
                print(f"   ❌ Baseline evaluation failed: {result.stderr[:200]}")
        except subprocess.TimeoutExpired:
            print("   ❌ Baseline evaluation timeout")
        except Exception as e:
            print(f"   ❌ Baseline evaluation error: {str(e)[:100]}")

    print("\n" + "="*70)
    print("📊 Generating comparison table...")
    print("="*70)
    
    generate_comparison_table()


def generate_comparison_table():
    """生成对比表格"""
    
    paths = {
        'E6a_no_predictive': RESULTS_DIR / 'E6a_ablation_no_predictive' / 'eval_20eps.json',
        'E6b_no_dual_critic': RESULTS_DIR / 'E6b_ablation_no_dual_critic' / 'eval_20eps.json',
        'E6c_fixed_clearance': RESULTS_DIR / 'E6c_ablation_fixed_clearance' / 'eval_20eps.json',
        'E6d_no_gradient': RESULTS_DIR / 'E6d_ablation_no_gradient' / 'eval_20eps.json',
        'TP-SPO_Full': RESULTS_DIR / 'E6d_tp_spo_best2m' / 'eval_20eps.json',
    }
    
    rows = []
    for name, path in paths.items():
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            row = (
                name,
                data['avg_reward'],
                data['constraint_satisfaction_rate'] * 100,
                data['collision_rate'] * 100,
                data['avg_cross_track_error'],
                data['avg_clearance_error'],
                data['avg_progress'] * 100,
                data['avg_min_clearance'],
            )
            rows.append(row)
        except Exception as e:
            print(f"   ⚠️  {name}: {str(e)[:50]}")
    
    if not rows:
        print("   No evaluation data available yet")
        return
    
    # 按Reward排序
    rows = sorted(rows, key=lambda x: x[1], reverse=True)
    
    print(f"\n{'Model':25s} {'Reward':>8s} {'CSR%':>6s} {'Coll%':>6s} {'CTE':>6s} {'ClrE':>6s} {'Prog%':>7s} {'MinClr':>7s}")
    print('-' * 90)
    for r in rows:
        marker = "🏆" if r == rows[0] else "  "
        print(f"{marker} {r[0]:23s} {r[1]:8.1f} {r[2]:6.2f} {r[3]:6.2f} {r[4]:6.2f} {r[5]:6.2f} {r[6]:7.1f} {r[7]:7.2f}")
    
    print("\n📝 Insights:")
    if rows:
        best = rows[0]
        print(f"   Best: {best[0]} with Reward={best[1]:.1f}")
        
        # 找到TP-SPO Full
        full_row = next((r for r in rows if 'Full' in r[0]), None)
        ablation_rows = [r for r in rows if 'Full' not in r[0]]
        
        if full_row and ablation_rows:
            print(f"\n   Ablation Impact Analysis:")
            for ablation in ablation_rows:
                delta_reward = full_row[1] - ablation[1]
                delta_csr = full_row[2] - ablation[2]
                print(f"   {ablation[0]:23s}: Δ Reward={delta_reward:+.1f}, Δ CSR={delta_csr:+.2f}%")

if __name__ == "__main__":
    evaluate_ablations()
