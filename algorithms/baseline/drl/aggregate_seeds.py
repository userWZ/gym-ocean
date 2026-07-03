#!/usr/bin/env python3
"""多 seed 结果聚合。

把同一 (scenario, algorithm) 下多个单 seed run 的评估结果聚合成 mean±std，输出
`seeds_summary.json`。用于 formal 档"多 seed 才下结论"的纪律：不 cherry-pick best seed，
所有 seed 一并纳入，seed 数不足时显式告警。

每个 run 目录优先读取 `metrics/results_summary.json`（由 `evaluate.py` 生成，status=evaluated），
缺失时回退到 `metrics.json`。若没有任何可聚合评估指标，直接失败，避免 formal gate
把训练侧空 metrics 当成可比较结果。

用法::

    python algorithms/baseline/drl/aggregate_seeds.py \
        --run-dirs algorithms/baseline/result/ppo_path_seed1 \
                   algorithms/baseline/result/ppo_path_seed2 \
                   algorithms/baseline/result/ppo_path_seed3 \
        --label ppo_path_following \
        --output algorithms/baseline/result/ppo_path_following/seeds_summary.json

或用 glob::

    python algorithms/baseline/drl/aggregate_seeds.py \
        --glob 'algorithms/baseline/result/ppo_path_seed*' --label ppo_path_following
"""

from __future__ import annotations

import argparse
import glob as globlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# 需要聚合的 per-scenario 指标键。
SCENARIO_METRIC_KEYS = ("success_rate", "mean_reward", "mean_length")
# 认为可靠结论所需的最小 seed 数（与 AGENTS.md "3 seeds 起" 对齐）。
MIN_SEEDS_FOR_CONCLUSION = 3


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_run_summary(run_dir: Path) -> Dict[str, Any]:
    """把单个 run 目录归一化成 {seed, source, results:{scenario:{...}}}。

    优先 `metrics/results_summary.json`（evaluate.py），回退 `metrics.json`。没有评估指标时失败。
    """
    run_dir = Path(run_dir)
    evaluated = _read_json(run_dir / "metrics" / "results_summary.json")
    fallback = _read_json(run_dir / "metrics.json")

    if evaluated is not None and evaluated.get("results"):
        source = "metrics/results_summary.json"
        raw = evaluated
    elif fallback is not None:
        source = "metrics.json"
        raw = fallback
    else:
        raise FileNotFoundError(
            f"{run_dir} 缺少 metrics/results_summary.json 和 metrics.json，无法聚合"
        )

    seed = _extract_seed(raw, run_dir)
    results: Dict[str, Dict[str, float]] = {}
    for scenario, metrics in (raw.get("results") or {}).items():
        picked = {
            key: float(metrics[key]) for key in SCENARIO_METRIC_KEYS if metrics.get(key) is not None
        }
        if picked:
            results[scenario] = picked

    if not results:
        raise ValueError(
            f"{run_dir} 没有可聚合的评估指标；请先运行 evaluate.py 生成 "
            "metrics/results_summary.json"
        )

    return {
        "run_dir": str(run_dir),
        "seed": seed,
        "source": source,
        "results": results,
    }


def _extract_seed(raw: Dict[str, Any], run_dir: Path) -> Optional[int]:
    context = _read_json(run_dir / "RUN_CONTEXT.json") or {}
    if context.get("seed") is not None:
        return int(context["seed"])
    context_seeds = context.get("seeds")
    if isinstance(context_seeds, list) and context_seeds:
        return int(context_seeds[0])
    seed_policy = context.get("seed_policy")
    if isinstance(seed_policy, dict) and seed_policy.get("current_seed") is not None:
        return int(seed_policy["current_seed"])
    if raw.get("seed") is not None:
        return int(raw["seed"])
    seeds = raw.get("seeds")
    if isinstance(seeds, list) and seeds:
        return int(seeds[0])
    return None


def aggregate_values(values: List[float]) -> Dict[str, Any]:
    """对一组 per-seed 值计算 mean/std/min/max（样本 std，n<2 时为 0）。"""
    clean = [float(v) for v in values]
    n = len(clean)
    return {
        "n": n,
        "mean": statistics.fmean(clean) if n else None,
        "std": statistics.stdev(clean) if n > 1 else 0.0,
        "min": min(clean) if n else None,
        "max": max(clean) if n else None,
    }


def aggregate_runs(summaries: List[Dict[str, Any]], label: str = "") -> Dict[str, Any]:
    """把多个 run summary 聚合成 seeds_summary 结构。"""
    if not summaries:
        raise ValueError("没有可聚合的 run summary")

    seeds = [s.get("seed") for s in summaries]
    known_seeds = [s for s in seeds if s is not None]
    n_seeds = len(summaries)
    warnings: List[str] = []

    if len(set(known_seeds)) < len(known_seeds):
        warnings.append("检测到重复 seed，聚合可能高估稳定性")
    if None in seeds:
        warnings.append("部分 run 无法确定 seed")
    if n_seeds < MIN_SEEDS_FOR_CONCLUSION:
        warnings.append(
            f"seed 数为 {n_seeds}，少于 {MIN_SEEDS_FOR_CONCLUSION}，只能作为观察，不能下结论"
        )

    scenarios = sorted({sc for s in summaries for sc in s["results"].keys()})
    if not scenarios:
        raise ValueError("没有可聚合的 evaluation 指标；请先运行 evaluate.py")
    per_scenario: Dict[str, Any] = {}
    for scenario in scenarios:
        per_scenario[scenario] = {}
        contributing = [s for s in summaries if scenario in s["results"]]
        if len(contributing) < n_seeds:
            warnings.append(
                f"scenario `{scenario}` 只有 {len(contributing)}/{n_seeds} 个 seed 有结果"
            )
        for metric in SCENARIO_METRIC_KEYS:
            pairs = [
                (s["seed"], s["results"][scenario][metric])
                for s in contributing
                if metric in s["results"][scenario]
            ]
            if not pairs:
                continue
            agg = aggregate_values([v for _, v in pairs])
            agg["per_seed"] = {str(seed): value for seed, value in pairs}
            per_scenario[scenario][metric] = agg

    # overall：对每个 seed 先跨 scenario 求均值，再跨 seed 聚合。
    overall: Dict[str, Any] = {}
    for metric in SCENARIO_METRIC_KEYS:
        per_seed_means = []
        for s in summaries:
            vals = [s["results"][sc][metric] for sc in s["results"] if metric in s["results"][sc]]
            if vals:
                per_seed_means.append((s["seed"], statistics.fmean(vals)))
        if per_seed_means:
            agg = aggregate_values([v for _, v in per_seed_means])
            agg["per_seed"] = {str(seed): value for seed, value in per_seed_means}
            overall[metric] = agg

    return {
        "label": label,
        "generated_at": now_iso(),
        "n_seeds": n_seeds,
        "seeds": seeds,
        "insufficient_seeds": n_seeds < MIN_SEEDS_FOR_CONCLUSION,
        "cherry_pick_guard": "所有 seed 已纳入聚合，未按 best seed 挑选",
        "run_dirs": [s["run_dir"] for s in summaries],
        "sources": {s["run_dir"]: s["source"] for s in summaries},
        "per_scenario": per_scenario,
        "overall": overall,
        "warnings": warnings,
    }


def resolve_run_dirs(run_dirs: List[str], patterns: List[str]) -> List[Path]:
    resolved: List[Path] = [Path(d) for d in run_dirs]
    for pattern in patterns:
        resolved.extend(Path(p) for p in sorted(globlib.glob(pattern)))
    # 去重并保持顺序。
    seen = set()
    unique: List[Path] = []
    for path in resolved:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="聚合多 seed 训练/评估结果")
    parser.add_argument("--run-dirs", nargs="*", default=[], help="run 结果目录（多个）")
    parser.add_argument("--glob", dest="globs", nargs="*", default=[], help="run 目录 glob 模式")
    parser.add_argument("--label", default="", help="聚合标签，例如 ppo_path_following")
    parser.add_argument("--output", default=None, help="seeds_summary.json 输出路径")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    run_dirs = resolve_run_dirs(args.run_dirs, args.globs)
    if not run_dirs:
        raise SystemExit("请通过 --run-dirs 或 --glob 指定至少一个 run 目录")

    summaries = [load_run_summary(d) for d in run_dirs]
    aggregated = aggregate_runs(summaries, label=args.label)

    output_path = (
        Path(args.output)
        if args.output
        else Path(run_dirs[0]).parent / f"seeds_summary_{args.label or 'runs'}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(aggregated, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"聚合完成：{len(summaries)} 个 seed -> {output_path}")
    for warning in aggregated["warnings"]:
        print(f"  [warn] {warning}")
    overall_sr = aggregated["overall"].get("success_rate")
    if overall_sr:
        print(
            f"  overall success_rate: {overall_sr['mean']:.3f} ± {overall_sr['std']:.3f} "
            f"(n={overall_sr['n']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
