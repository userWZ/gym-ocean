#!/usr/bin/env python3
"""
TP-SPO 鲁棒性评测脚本。

功能：
- 跨环境（curriculum_v2 level1/2/3 + safe_rl stage4_obstacles）
- 多模型（TP-SPO / Lagrangian PPO / PPO / CACRL）
- 多种子统计（默认 5 seeds）
- 导出 JSON 明细与 CSV 汇总，支持论文表格直接使用
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from safe_rl.evaluate import evaluate_model


def _to_serializable(obj):
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


DEFAULT_MODELS = {
    "TP-SPO": "safe_rl/results/E6d_tp_spo_best2m/final_model.zip",
    "LagrangianPPO": "safe_rl/results/E4_lagrangian_ppo_no_curriculum/final_model.zip",
    "PPO": "baselines/results/terrain_following/curriculum_v2/level3_hard_ppo_20260227_190255/final_model.zip",
    "CurriculumRL": "safe_rl/results/E5_cacrl_curriculum/stage3/final_model.zip",
}

DEFAULT_SCENARIOS = {
    "L1": "terrain_following/curriculum_v2/level1_basic",
    "L2": "terrain_following/curriculum_v2/level2_moderate",
    "L3": "terrain_following/curriculum_v2/level3_hard",
    "S4": "terrain_following/safe_rl/stage4_obstacles",
}


def _validate_paths(models: Dict[str, str]) -> Dict[str, str]:
    valid_models = {}
    for name, model_path in models.items():
        full_path = PROJECT_ROOT / model_path
        if full_path.exists():
            valid_models[name] = model_path
        else:
            print(f"[WARN] 模型不存在，跳过: {name} -> {model_path}")
    return valid_models


def _seed_statistics(episodes: List[Dict]) -> Dict[str, float]:
    by_seed = {}
    for ep in episodes:
        by_seed.setdefault(ep["seed"], []).append(ep)

    def safe_mean(values: List[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    seed_rewards = [safe_mean([e["reward"] for e in items]) for items in by_seed.values()]
    seed_csrs = []
    for items in by_seed.values():
        steps = sum(e["steps"] for e in items)
        violations = sum(e["constraint_violations"] for e in items)
        csr = 1.0 - (violations / steps) if steps > 0 else 1.0
        seed_csrs.append(csr)

    reward_mean = safe_mean(seed_rewards)
    csr_mean = safe_mean(seed_csrs)

    reward_std = math.sqrt(safe_mean([(x - reward_mean) ** 2 for x in seed_rewards])) if seed_rewards else 0.0
    csr_std = math.sqrt(safe_mean([(x - csr_mean) ** 2 for x in seed_csrs])) if seed_csrs else 0.0

    return {
        "seed_reward_mean": reward_mean,
        "seed_reward_std": reward_std,
        "seed_csr_mean": csr_mean,
        "seed_csr_std": csr_std,
        "n_seeds": len(by_seed),
    }


def run_suite(
    models: Dict[str, str],
    scenarios: Dict[str, str],
    episodes: int,
    seeds: List[int],
    out_dir: Path,
    verbose: int,
) -> Tuple[pd.DataFrame, List[Dict]]:
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    details = []

    total_runs = len(models) * len(scenarios)
    run_idx = 0

    print("\n" + "=" * 80)
    print(f"Robustness Suite Start | runs={total_runs}, episodes={episodes}, seeds={seeds}")
    print("=" * 80)

    for model_name, model_path in models.items():
        for scenario_key, scenario in scenarios.items():
            run_idx += 1
            print(f"\n[{run_idx}/{total_runs}] {model_name} @ {scenario_key} ({scenario})")

            result = evaluate_model(
                model_path=str(PROJECT_ROOT / model_path),
                scenario=scenario,
                n_episodes=episodes,
                seeds=seeds,
                deterministic=True,
                render=False,
                verbose=verbose,
            )

            result_dict = result.to_dict()
            seed_stats = _seed_statistics(result_dict["episodes"])

            detail = {
                "model": model_name,
                "model_path": model_path,
                "scenario_key": scenario_key,
                "scenario": scenario,
                "episodes": episodes,
                "seeds": seeds,
                "result": result_dict,
                "seed_stats": seed_stats,
            }
            details.append(detail)

            record = {
                "model": model_name,
                "scenario": scenario,
                "scenario_key": scenario_key,
                "reward": result.avg_reward,
                "reward_std_ep": result.std_reward,
                "reward_mean_seed": seed_stats["seed_reward_mean"],
                "reward_std_seed": seed_stats["seed_reward_std"],
                "csr": result.constraint_satisfaction_rate,
                "csr_mean_seed": seed_stats["seed_csr_mean"],
                "csr_std_seed": seed_stats["seed_csr_std"],
                "collision": result.collision_rate,
                "cte": result.avg_cross_track_error,
                "clearance_error": result.avg_clearance_error,
                "progress": result.avg_progress,
                "min_clearance": result.avg_min_clearance,
                "n_episodes": result.n_episodes,
                "n_seeds": seed_stats["n_seeds"],
            }
            records.append(record)

            detail_path = out_dir / f"detail_{model_name}_{scenario_key}.json"
            with detail_path.open("w", encoding="utf-8") as f:
                json.dump(_to_serializable(detail), f, indent=2, ensure_ascii=False)

    df = pd.DataFrame(records)

    main_csv = out_dir / "robustness_summary.csv"
    df.to_csv(main_csv, index=False)

    aggregate_df = (
        df.groupby("model", as_index=False)
        .agg(
            reward_mean=("reward", "mean"),
            reward_std_across_scenarios=("reward", "std"),
            csr_mean=("csr", "mean"),
            csr_std_across_scenarios=("csr", "std"),
            collision_mean=("collision", "mean"),
            progress_mean=("progress", "mean"),
        )
        .sort_values("reward_mean", ascending=False)
    )
    aggregate_csv = out_dir / "robustness_model_aggregate.csv"
    aggregate_df.to_csv(aggregate_csv, index=False)

    print("\n" + "=" * 80)
    print("Robustness Suite Finished")
    print(f"- Summary:   {main_csv}")
    print(f"- Aggregate: {aggregate_csv}")
    print("=" * 80)

    return df, details


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run robustness evaluation suite for TP-SPO paper")
    parser.add_argument("--episodes", type=int, default=20, help="总评估 episode 数")
    parser.add_argument("--seeds", type=str, default="42,123,456,789,1000", help="逗号分隔的随机种子")
    parser.add_argument("--verbose", type=int, default=0, help="evaluate.py 详细输出级别")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="输出目录，默认 safe_rl/results/robustness/<timestamp>/",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    models = _validate_paths(DEFAULT_MODELS)
    if not models:
        raise RuntimeError("未找到可用模型，无法执行鲁棒性评测")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "safe_rl" / "results" / "robustness" / timestamp

    run_suite(
        models=models,
        scenarios=DEFAULT_SCENARIOS,
        episodes=args.episodes,
        seeds=seeds,
        out_dir=output_dir,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
