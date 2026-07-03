#!/usr/bin/env python3
from __future__ import annotations

"""Plan and inspect waypoint_nav self-iteration experiments.

This controller keeps the adaptive loop explicit:

1. A YAML plan declares allowed reward candidates, budgets, hosts, and stop criteria.
2. ``commands`` prints deterministic remote_experiment.py submissions for one batch.
3. ``analyze`` reads matrix result TSV files and emits the next decision.

It does not mutate success/termination/evaluator logic. Reward or environment
changes must be represented as committed scenario presets before remote launch.
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PLAN = PROJECT_ROOT / "documents/experiments/2026-07-04_waypoint_nav_self_iteration.yaml"
RESULT_ROOT = PROJECT_ROOT / "algorithms/baseline/result"


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as file_obj:
        data = yaml.safe_load(file_obj) or {}
    if not isinstance(data, dict):
        raise ValueError(f"plan must be a YAML mapping: {path}")
    return data


def csv_join(values: Iterable[Any]) -> str:
    return ",".join(str(value) for value in values)


def get_batch(plan: Dict[str, Any], name: str) -> Dict[str, Any]:
    batches = plan.get("batches") or {}
    if name not in batches:
        available = ", ".join(sorted(batches))
        raise KeyError(f"unknown batch {name!r}; available: {available}")
    batch = batches[name]
    if not isinstance(batch, dict):
        raise TypeError(f"batch must be a mapping: {name}")
    return batch


def batch_run_command(
    batch: Dict[str, Any],
    *,
    job_index: Optional[int] = None,
    remote: bool = False,
) -> List[str]:
    n_envs_value = batch.get("n_envs", {})
    if isinstance(n_envs_value, dict):
        ppo_n_envs = n_envs_value.get("ppo", 8)
        sac_n_envs = n_envs_value.get("sac", batch.get("offpolicy_n_envs", 1))
    else:
        ppo_n_envs = n_envs_value
        sac_n_envs = batch.get("offpolicy_n_envs", 1)

    if remote:
        command = [
            str(batch["remote_python"]),
            "algorithms/baseline/drl/run_drl_benchmark.py",
        ]
    else:
        command = [
            "conda",
            "run",
            "-n",
            "auv",
            "python",
            "algorithms/baseline/drl/run_drl_benchmark.py",
        ]

    command.extend(
        [
        "--run-id",
        str(batch["run_id"]),
        "--algos",
        csv_join(batch["algorithms"]),
        "--scenarios",
        csv_join(batch["scenarios"]),
        "--timesteps",
        str(batch["timesteps"]),
        "--eval-episodes",
        str(batch["eval_episodes"]),
        "--seeds",
        csv_join(batch["seeds"]),
        "--n-envs",
        str(ppo_n_envs),
        "--offpolicy-n-envs",
        str(sac_n_envs),
        "--continue-on-error",
        ]
    )
    if job_index is not None:
        command.extend(["--job-index", str(job_index), "--num-jobs", str(len(batch["gpus"]))])
    return command


def shell_join(parts: Iterable[Any]) -> str:
    return " ".join(str(part) for part in parts)


def print_commands(plan: Dict[str, Any], batch_name: str) -> None:
    batch = get_batch(plan, batch_name)
    host = batch["host"]
    gpus = list(batch["gpus"])

    print("# Preflight")
    print("git status --short")
    print("git branch --show-current")
    print("git rev-parse --short HEAD")
    print(f"python3 scripts/remote_gpu/remote_experiment.py check {host}")
    print(f"python3 scripts/remote_gpu/remote_experiment.py sync {host} --dry-run")
    print(shell_join(batch_run_command(batch)) + " --dry-run")
    print()
    print("# Remote submissions")
    for index, gpu in enumerate(gpus):
        run_id = batch["run_id"]
        name = f"{run_id}_w{index}"
        command = batch_run_command(batch, job_index=index, remote=True)
        print(
            "python3 scripts/remote_gpu/remote_experiment.py submit "
            f"{host} --name {name} --sync --gpus {gpu} -- "
            + shell_join(command)
        )


def read_result_rows(run_dir: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for path in sorted(run_dir.glob("results_worker_*.tsv")):
        with path.open("r", encoding="utf-8", newline="") as file_obj:
            reader = csv.DictReader(file_obj, delimiter="\t")
            rows.extend(dict(row) for row in reader)
    return rows


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def mean(values: List[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def pstdev(values: List[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def summarize_rows(rows: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
    for row in rows:
        if row.get("status") != "success":
            continue
        grouped.setdefault((row.get("scenario", ""), row.get("algo", "")), []).append(row)

    summaries: List[Dict[str, Any]] = []
    for (scenario, algo), group_rows in grouped.items():
        rewards = [as_float(row.get("mean_reward")) for row in group_rows]
        successes = [as_float(row.get("success_rate")) for row in group_rows]
        lengths = [as_float(row.get("mean_length")) for row in group_rows]
        summaries.append(
            {
                "scenario": scenario,
                "algo": algo,
                "n_successful_jobs": len(group_rows),
                "seeds": sorted({int(as_float(row.get("seed"))) for row in group_rows}),
                "mean_success_rate": mean(successes),
                "std_success_rate": pstdev(successes),
                "mean_reward": mean(rewards),
                "std_reward": pstdev(rewards),
                "mean_length": mean(lengths),
                "result_dirs": sorted({row.get("result_dir", "") for row in group_rows if row.get("result_dir")}),
            }
        )

    summaries.sort(
        key=lambda item: (
            item["mean_success_rate"],
            item["mean_reward"],
            -item["mean_length"],
            item["n_successful_jobs"],
        ),
        reverse=True,
    )
    return summaries


def decide_next(plan: Dict[str, Any], summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
    criteria = plan.get("stop_criteria", {})
    success_threshold = float(criteria.get("mean_success_rate", 0.8))
    min_seeds = int(criteria.get("min_seeds", 3))

    if not summaries:
        return {
            "decision": "INSPECT",
            "reason": "No successful jobs found. Inspect runtime logs before modifying rewards.",
            "best": None,
        }

    best = summaries[0]
    if (
        best["mean_success_rate"] >= success_threshold
        and best["n_successful_jobs"] >= min_seeds
    ):
        decision = "USABLE_MODEL_CANDIDATE"
        reason = "Best scenario/algo satisfies multi-seed success threshold."
    elif best["mean_success_rate"] >= success_threshold:
        decision = "RUN_CONFIRMATION"
        reason = "Best candidate is promising but has too few successful seeds."
    elif best["mean_success_rate"] > 0.0:
        decision = "ITERATE_REWARD_OR_EXTEND_BUDGET"
        reason = "Some success signal exists; compare reward_terms and run a focused next batch."
    else:
        decision = "DIAGNOSE_REWARD_ENV"
        reason = "No success signal; inspect reward_terms, termination reasons, and rollout behavior."

    return {
        "decision": decision,
        "reason": reason,
        "best": best,
        "top": summaries[:5],
    }


def analyze(plan: Dict[str, Any], run_dir: Path) -> Dict[str, Any]:
    rows = read_result_rows(run_dir)
    summaries = summarize_rows(rows)
    decision = decide_next(plan, summaries)
    return {
        "run_dir": str(run_dir),
        "rows": len(rows),
        "summaries": summaries,
        "decision": decision,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Waypoint-nav self-iteration controller")
    parser.add_argument("--plan", default=str(DEFAULT_PLAN))
    subparsers = parser.add_subparsers(dest="command", required=True)

    commands_parser = subparsers.add_parser("commands", help="print remote commands for a batch")
    commands_parser.add_argument("--batch", required=True)

    analyze_parser = subparsers.add_parser("analyze", help="analyze matrix TSV outputs")
    analyze_parser.add_argument("--run-dir", required=True)
    analyze_parser.add_argument("--json-out", default=None)

    args = parser.parse_args()
    plan = load_yaml(Path(args.plan))

    if args.command == "commands":
        print_commands(plan, args.batch)
        return 0

    if args.command == "analyze":
        report = analyze(plan, Path(args.run_dir))
        text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if args.json_out:
            output_path = Path(args.json_out)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(text, encoding="utf-8")
        print(text)
        return 0

    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
