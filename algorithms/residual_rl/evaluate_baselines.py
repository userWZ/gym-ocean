#!/usr/bin/env python3
"""Evaluate classical baselines before Residual RL experiments."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from gym_ocean.config import Config
from gym_ocean.envs.wrappers.residual import create_baseline_controller

from algorithms.residual_rl.evaluate import build_summary, run_episodes
from algorithms.residual_rl.registry import (
    DIFFICULTIES,
    RESULT_ROOT,
    get_config,
    get_task,
    normalize_difficulties,
    normalize_tasks,
    task_names,
)


ERROR_THRESHOLDS: Dict[str, Dict[str, Dict[str, float]]] = {
    "path_following": {
        "calm": {"kpi_cross_track_error_rmse_mean": 5.0},
        "moderate": {"kpi_cross_track_error_rmse_mean": 8.0},
        "rough": {"kpi_cross_track_error_rmse_mean": 12.0},
    },
    "hover": {
        "calm": {"kpi_position_error_rmse_mean": 8.0},
        "moderate": {"kpi_position_error_rmse_mean": 12.0},
        "rough": {"kpi_position_error_rmse_mean": 18.0},
    },
    "trajectory_tracking": {
        "calm": {"kpi_position_error_norm_rmse_mean": 10.0},
        "moderate": {"kpi_position_error_norm_rmse_mean": 15.0},
        "rough": {"kpi_position_error_norm_rmse_mean": 25.0},
    },
    "terrain_following": {
        "calm": {
            "kpi_cross_track_error_rmse_mean": 8.0,
            "kpi_clearance_error_rmse_mean": 5.0,
        },
        "moderate": {
            "kpi_cross_track_error_rmse_mean": 12.0,
            "kpi_clearance_error_rmse_mean": 8.0,
        },
        "rough": {
            "kpi_cross_track_error_rmse_mean": 18.0,
            "kpi_clearance_error_rmse_mean": 12.0,
        },
    },
}

UNSAFE_TERMINATION_TOKENS = (
    "collision",
    "deviation",
    "cross_track",
    "path_deviation",
    "position_error",
    "clearance",
    "out_of_bounds",
    "attitude",
    "roll",
    "pitch",
    "numerical",
)


def unsafe_termination_rate(summary: Dict[str, Any]) -> float:
    """Return fraction of episodes ending in unsafe categories/reasons."""
    breakdown = summary.get("termination_breakdown", {})
    n_episodes = max(int(summary.get("n_episodes", 0)), 1)
    unsafe = 0
    for reason, count in breakdown.items():
        key = str(reason).lower()
        if any(token in key for token in UNSAFE_TERMINATION_TOKENS):
            unsafe += int(count)
    return unsafe / n_episodes


def score_baseline(summary: Dict[str, Any], task: str, difficulty: str) -> Dict[str, Any]:
    """Classify whether a baseline is ready to be used as residual prior."""
    issues: List[str] = []
    unsafe_rate = unsafe_termination_rate(summary)
    if unsafe_rate > 0.05:
        issues.append(f"unsafe termination rate {unsafe_rate:.1%} > 5%")

    thresholds = ERROR_THRESHOLDS.get(task, {}).get(difficulty, {})
    for metric, limit in thresholds.items():
        value = summary.get(metric)
        if value is None:
            issues.append(f"missing metric {metric}")
        elif float(value) > limit:
            issues.append(f"{metric}={float(value):.3f} > {limit:.3f}")

    smoothness = summary.get("action_smoothness_mean")
    if smoothness is not None and float(smoothness) > 0.75:
        issues.append(f"action_smoothness_mean={float(smoothness):.3f} > 0.750")

    if difficulty == "rough" and task == "terrain_following":
        status = "stress_test" if issues else "ready"
    else:
        status = "needs_tuning" if issues else "ready"

    return {
        "status": status,
        "unsafe_termination_rate": unsafe_rate,
        "issues": issues,
    }


def evaluate_one(
    task: str,
    difficulty: str,
    episodes: int,
    seed: int,
    controller_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate one task/difficulty baseline and attach quality verdict."""
    spec = get_task(task)
    config_name = get_config(task, difficulty)
    controller_name = controller_name or spec.baseline

    cfg = Config.from_yaml(config_name)
    env = spec.env_cls(env_config=cfg)
    controller = create_baseline_controller(controller_name)
    try:
        results = run_episodes(env, task, episodes, seed, controller=controller)
    finally:
        env.close()

    summary = build_summary(controller_name, task, config_name, results)
    summary["difficulty"] = difficulty
    summary["controller"] = controller_name
    summary["quality"] = score_baseline(summary, task, difficulty)
    return {"summary": summary, "episodes": results}


def build_markdown_report(results: Sequence[Dict[str, Any]]) -> str:
    """Create a compact human-readable baseline quality report."""
    lines = [
        "# Residual RL Baseline Quality Report",
        "",
        "| Task | Difficulty | Controller | Status | Return | Unsafe | Key issues |",
        "|------|------------|------------|--------|--------|--------|------------|",
    ]

    for item in results:
        summary = item["summary"]
        quality = summary["quality"]
        issues = "; ".join(quality["issues"]) if quality["issues"] else "-"
        lines.append(
            "| {task} | {diff} | {ctrl} | {status} | {ret:.2f} | {unsafe:.1%} | {issues} |".format(
                task=summary["task"],
                diff=summary["difficulty"],
                ctrl=summary["controller"],
                status=quality["status"],
                ret=float(summary.get("return_mean", 0.0)),
                unsafe=float(quality["unsafe_termination_rate"]),
                issues=issues,
            )
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "- `ready`: 当前 classical baseline 可作为 Residual RL prior。",
        "- `needs_tuning`: 先调 baseline，再进入 residual 训练。",
        "- `stress_test`: 保留为压力测试，可用于分析失败模式，"
        "但不直接支撑主结论。",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate residual RL classical baselines")
    parser.add_argument("--task", nargs="+", default=None, choices=task_names())
    parser.add_argument("--difficulty", nargs="+", default=None, choices=list(DIFFICULTIES))
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--controller", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    tasks = normalize_tasks(args.task)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else RESULT_ROOT / "baseline_quality" / timestamp
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results: List[Dict[str, Any]] = []
    for task in tasks:
        for difficulty in normalize_difficulties(task, args.difficulty):
            print(f"Evaluating baseline: {task}/{difficulty}")
            item = evaluate_one(
                task=task,
                difficulty=difficulty,
                episodes=args.episodes,
                seed=args.seed,
                controller_name=args.controller,
            )
            all_results.append(item)

            leaf = output_dir / task / difficulty
            leaf.mkdir(parents=True, exist_ok=True)
            with open(leaf / "summary.json", "w") as f:
                json.dump(item["summary"], f, indent=2, ensure_ascii=False)
            with open(leaf / "episodes.json", "w") as f:
                json.dump(item["episodes"], f, indent=2, ensure_ascii=False)

    report = build_markdown_report(all_results)
    with open(output_dir / "baseline_quality_report.md", "w") as f:
        f.write(report)

    print(report)
    print(f"Baseline quality report saved to: {output_dir}")


if __name__ == "__main__":
    main()
