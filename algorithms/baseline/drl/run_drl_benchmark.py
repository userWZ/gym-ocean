#!/usr/bin/env python3
from __future__ import annotations

"""运行 baseline DRL 算法-任务矩阵实验。

该脚本用于过夜 pilot baseline，不直接支撑论文 claim。
它负责训练、评估和记录 PPO/SAC/TD3/DDPG 在多个任务默认配置上的表现。
"""

import argparse
import csv
import hashlib
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algorithms.baseline.drl.evaluate import evaluate_model  # noqa: E402
from algorithms.baseline.drl.train import ALGORITHMS, train_single_scenario  # noqa: E402


DEFAULT_ALGOS = ["ppo", "sac", "td3", "ddpg"]
DEFAULT_SCENARIOS = [
    "path_following/default",
    "trajectory_tracking/default",
    "target_tracking/default",
    "terrain_following/default",
]

RESULT_ROOT = Path(__file__).resolve().parents[1] / "result"

RESULT_FIELDS = [
    "job_id",
    "worker",
    "scenario",
    "algo",
    "seed",
    "timesteps",
    "n_envs",
    "status",
    "mean_reward",
    "std_reward",
    "success_rate",
    "mean_length",
    "wall_clock_sec",
    "train_output_dir",
    "model_path",
    "eval_result_path",
    "error",
]

TRACKER_FIELDS = [
    "id",
    "stage",
    "claim",
    "variant",
    "seed",
    "budget",
    "status",
    "metric",
    "secondary",
    "log_path",
    "result_path",
    "notes",
]


def parse_csv_arg(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def safe_name(value: str) -> str:
    return value.replace("/", "_").replace(" ", "_")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_model_path(model_path: str) -> Path:
    path = Path(model_path)
    if path.exists():
        return path
    zip_path = path.with_suffix(".zip")
    if zip_path.exists():
        return zip_path
    return path


def append_tsv(path: Path, fieldnames: Iterable[str], row: Dict[str, Any]) -> None:
    fieldnames = list(fieldnames)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames, delimiter="\t")
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in fieldnames})


def build_jobs(
    algos: List[str],
    scenarios: List[str],
    seed: int,
    timesteps: int,
) -> List[Dict[str, Any]]:
    jobs = []
    for scenario in scenarios:
        for algo in algos:
            jobs.append(
                {
                    "job_id": len(jobs),
                    "scenario": scenario,
                    "algo": algo,
                    "seed": seed,
                    "timesteps": timesteps,
                }
            )
    return jobs


def prepare_run_artifacts(
    run_dir: Path,
    *,
    run_id: str,
    algos: List[str],
    scenarios: List[str],
    timesteps: int,
    eval_episodes: int,
    seed: int,
    num_jobs: int,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)

    immutable_files = [
        "algorithms/baseline/drl/train.py",
        "algorithms/baseline/drl/evaluate.py",
        "algorithms/baseline/drl/run_drl_benchmark.py",
        "gym_ocean/__init__.py",
    ]
    immutable_files.extend(
        f"gym_ocean/config/{scenario}.yaml"
        for scenario in scenarios
        if (PROJECT_ROOT / "gym_ocean" / "config" / f"{scenario}.yaml").exists()
    )

    contract_path = run_dir / "TRAINING_CONTRACT.md"
    if not contract_path.exists():
        lines = [
            "# Training Contract",
            "",
            f"- Run ID: `{run_id}`",
            "- Objective: compare baseline DRL algorithms across default Gym-Ocean tasks.",
            "- Primary metric: evaluation mean_reward, higher is better.",
            "- Secondary metrics: success_rate, mean_length, wall_clock_sec, crash/OOM status.",
            f"- Algorithms: `{', '.join(algos)}`",
            f"- Scenarios: `{', '.join(scenarios)}`",
            f"- Pilot budget: `{timesteps}` timesteps, `{eval_episodes}` eval episodes.",
            f"- Seed policy: pilot seed `{seed}` only; no general claim from this run.",
            "- Claim boundary: pilot baseline matrix for tomorrow inspection only.",
            "",
            "## Immutable Files",
            "",
            "| Path | SHA256 |",
            "| --- | --- |",
        ]
        for rel_path in immutable_files:
            path = PROJECT_ROOT / rel_path
            if path.exists():
                lines.append(f"| `{rel_path}` | `{sha256_file(path)}` |")
        lines.extend(
            [
                "",
                "## Editable Files",
                "",
                "| Path | Allowed changes |",
                "| --- | --- |",
                "| `algorithms/baseline/` | baseline training, evaluation and orchestration only |",
                "",
            ]
        )
        contract_path.write_text("\n".join(lines), encoding="utf-8")

    plan_path = run_dir / "EXPERIMENT_PLAN.md"
    if not plan_path.exists():
        plan_path.write_text(
            "\n".join(
                [
                    "# Experiment Plan",
                    "",
                    "阶段：pilot baseline matrix。",
                    "",
                    "1. 先远程 sanity，确认四类算法至少能启动。",
                    "2. 将 16 个 task-algorithm job 按 worker 分片运行。",
                    "3. 每个 job 完成后立即评估并写入 TSV/JSON。",
                    "4. 明早只解释 pilot 结果，不写 robust/general claim。",
                    "",
                ]
            ),
            encoding="utf-8",
        )

    manifest = {
        "run_id": run_id,
        "created_at": now_iso(),
        "stage": "pilot_baseline_matrix",
        "algorithms": algos,
        "scenarios": scenarios,
        "seed": seed,
        "timesteps": timesteps,
        "eval_episodes": eval_episodes,
        "num_workers": num_jobs,
        "jobs": build_jobs(algos, scenarios, seed, timesteps),
    }
    manifest_path = run_dir / "queue_manifest.yaml"
    if not manifest_path.exists():
        manifest_path.write_text(yaml.safe_dump(manifest, allow_unicode=True), encoding="utf-8")


def write_worker_state(run_dir: Path, worker: int, state: Dict[str, Any]) -> None:
    state_path = run_dir / f"queue_state_worker_{worker}.json"
    tmp_path = state_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(state_path)


def run_job(
    job: Dict[str, Any],
    *,
    run_dir: Path,
    worker: int,
    eval_episodes: int,
    onpolicy_n_envs: int,
    offpolicy_n_envs: int,
    progress_bar: bool,
) -> Dict[str, Any]:
    scenario = job["scenario"]
    algo = job["algo"]
    seed = int(job["seed"])
    timesteps = int(job["timesteps"])
    n_envs = onpolicy_n_envs if algo == "ppo" else offpolicy_n_envs
    job_name = f"job_{int(job['job_id']):03d}_{safe_name(scenario)}_{algo}_seed{seed}"
    eval_dir = run_dir / "evaluations" / job_name
    eval_result_path = eval_dir / "evaluation.json"

    print("=" * 80, flush=True)
    print(f"[{now_iso()}] START {job_name}", flush=True)
    print(f"scenario={scenario} algo={algo} timesteps={timesteps} n_envs={n_envs}", flush=True)

    started = time.perf_counter()
    row: Dict[str, Any] = {
        "job_id": job["job_id"],
        "worker": worker,
        "scenario": scenario,
        "algo": algo,
        "seed": seed,
        "timesteps": timesteps,
        "n_envs": n_envs,
        "status": "running",
    }
    append_tsv(run_dir / f"EXPERIMENT_TRACKER_worker_{worker}.tsv", TRACKER_FIELDS, {
        "id": job_name,
        "stage": "pilot",
        "claim": "baseline_matrix_probe",
        "variant": f"{scenario}:{algo}",
        "seed": seed,
        "budget": timesteps,
        "status": "running",
        "notes": "remote pilot job started",
    })

    try:
        train_output_dir, model_path = train_single_scenario(
            scenario=scenario,
            algo=algo,
            total_timesteps=timesteps,
            n_envs=n_envs,
            seed=seed,
            progress_bar=progress_bar,
        )
        model_path_obj = normalize_model_path(model_path)
        model = ALGORITHMS[algo].load(str(model_path_obj))
        eval_result = evaluate_model(
            model,
            scenario,
            n_episodes=eval_episodes,
            seed=seed + 10_000,
            render_mode=None,
            output_dir=str(eval_dir),
        )
        eval_dir.mkdir(parents=True, exist_ok=True)
        eval_result_path.write_text(
            json.dumps(eval_result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        wall_clock_sec = time.perf_counter() - started
        row.update(
            {
                "status": "success",
                "mean_reward": eval_result["mean_reward"],
                "std_reward": eval_result["std_reward"],
                "success_rate": eval_result["success_rate"],
                "mean_length": eval_result["mean_length"],
                "wall_clock_sec": round(wall_clock_sec, 3),
                "train_output_dir": train_output_dir,
                "model_path": str(model_path_obj),
                "eval_result_path": str(eval_result_path),
                "error": "",
            }
        )
        print(f"[{now_iso()}] SUCCESS {job_name}", flush=True)
    except Exception as exc:
        wall_clock_sec = time.perf_counter() - started
        error_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        error_path = run_dir / "errors" / f"{job_name}.log"
        error_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.write_text(error_text, encoding="utf-8")
        row.update(
            {
                "status": "failed",
                "wall_clock_sec": round(wall_clock_sec, 3),
                "eval_result_path": str(error_path),
                "error": repr(exc),
            }
        )
        print(f"[{now_iso()}] FAILED {job_name}: {exc!r}", flush=True)
        print(error_text, flush=True)

    append_tsv(run_dir / f"results_worker_{worker}.tsv", RESULT_FIELDS, row)
    append_tsv(run_dir / f"EXPERIMENT_TRACKER_worker_{worker}.tsv", TRACKER_FIELDS, {
        "id": job_name,
        "stage": "pilot",
        "claim": "baseline_matrix_probe",
        "variant": f"{scenario}:{algo}",
        "seed": seed,
        "budget": timesteps,
        "status": row["status"],
        "metric": row.get("mean_reward", ""),
        "secondary": (
            f"success_rate={row.get('success_rate', '')}; "
            f"wall_clock_sec={row.get('wall_clock_sec', '')}"
        ),
        "log_path": ".remote_runs/<run_id>/run.log",
        "result_path": row.get("eval_result_path", ""),
        "notes": row.get("error", ""),
    })
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="运行 baseline DRL 任务-算法矩阵实验")
    parser.add_argument("--run-id", default=datetime.now().strftime("baseline_drl_%Y%m%d_%H%M%S"))
    parser.add_argument("--algos", default=",".join(DEFAULT_ALGOS))
    parser.add_argument("--scenarios", default=",".join(DEFAULT_SCENARIOS))
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-envs", type=int, default=8, help="PPO 使用的并行环境数")
    parser.add_argument("--offpolicy-n-envs", type=int, default=1)
    parser.add_argument("--job-index", type=int, default=0)
    parser.add_argument("--num-jobs", type=int, default=1)
    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--progress-bar", action="store_true")
    args = parser.parse_args()

    algos = parse_csv_arg(args.algos)
    unknown_algos = [algo for algo in algos if algo not in ALGORITHMS]
    if unknown_algos:
        raise SystemExit(f"未知算法: {unknown_algos}; 可用算法: {sorted(ALGORITHMS)}")

    scenarios = parse_csv_arg(args.scenarios)
    run_dir = RESULT_ROOT / args.run_id
    prepare_run_artifacts(
        run_dir,
        run_id=args.run_id,
        algos=algos,
        scenarios=scenarios,
        timesteps=args.timesteps,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
        num_jobs=args.num_jobs,
    )

    all_jobs = build_jobs(algos, scenarios, args.seed, args.timesteps)
    worker_jobs = [
        job for job in all_jobs
        if int(job["job_id"]) % int(args.num_jobs) == int(args.job_index)
    ]
    if args.max_jobs is not None:
        worker_jobs = worker_jobs[:args.max_jobs]

    state: Dict[str, Any] = {
        "run_id": args.run_id,
        "worker": args.job_index,
        "num_workers": args.num_jobs,
        "started_at": now_iso(),
        "status": "running",
        "jobs_total": len(worker_jobs),
        "jobs_done": 0,
        "jobs_failed": 0,
        "jobs": [],
    }
    write_worker_state(run_dir, args.job_index, state)

    print(f"Run dir: {run_dir}", flush=True)
    print(f"Worker {args.job_index}/{args.num_jobs}: {len(worker_jobs)} jobs", flush=True)

    for job in worker_jobs:
        result = run_job(
            job,
            run_dir=run_dir,
            worker=args.job_index,
            eval_episodes=args.eval_episodes,
            onpolicy_n_envs=args.n_envs,
            offpolicy_n_envs=args.offpolicy_n_envs,
            progress_bar=args.progress_bar,
        )
        state["jobs"].append(result)
        state["jobs_done"] += 1
        if result["status"] != "success":
            state["jobs_failed"] += 1
        write_worker_state(run_dir, args.job_index, state)
        if result["status"] != "success" and not args.continue_on_error:
            break

    state["finished_at"] = now_iso()
    state["status"] = "failed" if state["jobs_failed"] else "success"
    write_worker_state(run_dir, args.job_index, state)
    print(f"[{now_iso()}] worker finished: {state['status']}", flush=True)
    return 1 if state["jobs_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
