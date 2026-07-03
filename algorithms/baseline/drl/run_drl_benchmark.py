#!/usr/bin/env python3
from __future__ import annotations

"""运行 baseline DRL 算法-任务矩阵实验。

该脚本用于远程 pilot / seed3 baseline matrix，不直接支撑论文 claim。
它负责训练、评估和记录 PPO/SAC/TD3/DDPG 在多个 scenario、algorithm、seed
组合上的表现。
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

from algorithms.baseline.drl.evaluate import (  # noqa: E402
    evaluate_model,
    json_safe,
    summarize_reward_terms,
)
from algorithms.baseline.drl.train import ALGORITHMS, train_single_scenario  # noqa: E402

DEFAULT_ALGOS = ["ppo", "sac", "td3", "ddpg"]
DEFAULT_SCENARIOS = [
    "path_following/default",
    "trajectory_tracking/default",
    "target_tracking/default",
    "terrain_following/default",
]

RESULT_ROOT = Path(__file__).resolve().parents[1] / "result"
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "output"
ALGORITHM_CONFIG_ROOT = Path(__file__).resolve().parent / "configs"

RESULT_FIELDS = [
    "job_id",
    "worker",
    "scenario",
    "algo",
    "algorithm_config",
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
    "result_dir",
    "model_path",
    "vec_normalize_path",
    "vec_normalize_loaded",
    "eval_result_path",
    "metrics_summary_path",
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


def parse_int_csv_arg(value: str) -> List[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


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


def load_yaml_file(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_matrix(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    matrix_path = Path(path)
    if not matrix_path.exists():
        raise FileNotFoundError(f"matrix 文件不存在: {matrix_path}")
    data = load_yaml_file(matrix_path)
    if not isinstance(data, dict):
        raise ValueError(f"matrix 文件必须是 YAML mapping: {matrix_path}")
    return data


def matrix_batch(matrix: Dict[str, Any]) -> Dict[str, Any]:
    batch = matrix.get("active_batch") if matrix else None
    if isinstance(batch, dict):
        return batch
    return matrix


def normalize_string_list(value: Any, default: List[str]) -> List[str]:
    if value is None:
        return list(default)
    if isinstance(value, str):
        return parse_csv_arg(value)
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    raise TypeError(f"需要字符串或列表: {value!r}")


def normalize_seed_list(value: Any, default: List[int]) -> List[int]:
    if value is None:
        return list(default)
    if isinstance(value, str):
        return parse_int_csv_arg(value)
    if isinstance(value, list):
        return [int(item) for item in value]
    raise TypeError(f"seeds 需要字符串或列表: {value!r}")


def normalize_scenarios(value: Any, default: List[str]) -> List[str]:
    if value is None:
        return list(default)
    if isinstance(value, str):
        return parse_csv_arg(value)
    if isinstance(value, list):
        scenarios: List[str] = []
        for item in value:
            if isinstance(item, dict):
                scenario = item.get("scenario")
            else:
                scenario = item
            if scenario:
                scenarios.append(str(scenario).strip())
        return [scenario for scenario in scenarios if scenario]
    raise TypeError(f"scenarios 需要字符串、列表或列表项 mapping: {value!r}")


def resolve_n_envs(value: Any, *, key: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, dict):
        return int(value.get(key, value.get("default", default)))
    return int(value)


def resolve_algorithm_configs(
    algos: List[str],
    batch: Dict[str, Any],
    *,
    config_dir: Path,
    use_algo_config: bool,
) -> Dict[str, Optional[str]]:
    explicit = batch.get("algorithm_configs") or {}
    if explicit is None:
        explicit = {}
    if not isinstance(explicit, dict):
        raise TypeError("algorithm_configs 必须是 mapping")

    resolved: Dict[str, Optional[str]] = {}
    for algo in algos:
        path_value = explicit.get(algo) or explicit.get(algo.upper())
        if path_value is None and use_algo_config:
            candidate = config_dir / f"{algo}.yaml"
            if candidate.exists():
                path_value = str(candidate)
        if path_value is None:
            resolved[algo] = None
            continue
        path = Path(path_value)
        if not path.exists():
            raise FileNotFoundError(f"{algo} algorithm config 不存在: {path}")
        resolved[algo] = str(path)
    return resolved


def normalize_model_path(model_path: str) -> Path:
    path = Path(model_path)
    if path.exists():
        return path
    zip_path = path.with_suffix(".zip")
    if zip_path.exists():
        return zip_path
    return path


def result_dir_for_output(train_output_dir: str) -> Path:
    output_path = Path(train_output_dir)
    rel_path = output_path.relative_to(OUTPUT_ROOT)
    return RESULT_ROOT / rel_path


def write_json_file(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(data), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_single_run_evaluation_artifacts(
    *,
    result_dir: Path,
    scenario: str,
    algo: str,
    model_path: Path,
    eval_result: Dict[str, Any],
    eval_episodes: int,
    eval_seed: int,
    vec_normalize_path: Optional[str],
) -> Path:
    """Mirror matrix evaluation evidence into the single-run result layout."""
    eval_dir = result_dir / "evaluations" / "matrix_eval"
    eval_json_path = eval_dir / "evaluation.json"
    write_json_file(eval_json_path, eval_result)

    episodes_path = eval_dir / "episodes.tsv"
    episode_rows = eval_result.get("episodes", [])
    fieldnames = [
        "scenario",
        "episode",
        "seed",
        "reward",
        "length",
        "success",
        "success_source",
        "reward_terms",
        "termination_reason",
        "termination_details",
        "truncated_or_terminated",
        "vec_normalize_loaded",
        "vec_normalize_path",
    ]
    episodes_path.parent.mkdir(parents=True, exist_ok=True)
    with episodes_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for episode in episode_rows:
            row = dict(episode)
            row["termination_details"] = json.dumps(
                row.get("termination_details", {}),
                ensure_ascii=False,
                sort_keys=True,
            )
            row["reward_terms"] = json.dumps(
                row.get("reward_terms", {}),
                ensure_ascii=False,
                sort_keys=True,
            )
            writer.writerow({name: row.get(name) for name in fieldnames})

    result_metrics = {
        "mean_reward": eval_result["mean_reward"],
        "std_reward": eval_result["std_reward"],
        "min_reward": eval_result["min_reward"],
        "max_reward": eval_result["max_reward"],
        "mean_length": eval_result["mean_length"],
        "success_rate": eval_result["success_rate"],
    }
    metrics_summary = {
        "status": "evaluated",
        "model": str(model_path),
        "algorithm": algo,
        "n_episodes": eval_episodes,
        "seed": eval_seed,
        "vec_normalize_path": vec_normalize_path,
        "vec_normalize_loaded": {scenario: eval_result.get("vec_normalize_loaded", False)},
        "results": {scenario: result_metrics},
        "summary": {
            "mean_reward": result_metrics["mean_reward"],
            "std_reward": result_metrics["std_reward"],
            "mean_success_rate": result_metrics["success_rate"],
        },
        "reward_terms_summary": summarize_reward_terms({scenario: eval_result}),
        "episode_evidence": str(episodes_path),
        "evaluation_json": str(eval_json_path),
    }
    metrics_summary_path = result_dir / "metrics" / "results_summary.json"
    write_json_file(metrics_summary_path, metrics_summary)
    return metrics_summary_path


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
    seeds: List[int],
    timesteps: int,
    algorithm_configs: Optional[Dict[str, Optional[str]]] = None,
) -> List[Dict[str, Any]]:
    algorithm_configs = algorithm_configs or {}
    jobs = []
    for scenario in scenarios:
        for algo in algos:
            for seed in seeds:
                jobs.append(
                    {
                        "job_id": len(jobs),
                        "scenario": scenario,
                        "algo": algo,
                        "algorithm_config": algorithm_configs.get(algo),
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
    seeds: List[int],
    num_jobs: int,
    algorithm_configs: Dict[str, Optional[str]],
    matrix_path: Optional[str],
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
    immutable_files.extend(
        str(Path(path))
        for path in algorithm_configs.values()
        if path and (PROJECT_ROOT / path).exists()
    )
    if matrix_path and (PROJECT_ROOT / matrix_path).exists():
        immutable_files.append(matrix_path)

    contract_path = run_dir / "TRAINING_CONTRACT.md"
    if not contract_path.exists():
        lines = [
            "# Training Contract",
            "",
            f"- Run ID: `{run_id}`",
            "- Objective: compare baseline DRL algorithms across configured Gym-Ocean scenarios.",
            "- Primary metric: evaluation mean_reward, higher is better.",
            "- Secondary metrics: success_rate, mean_length, wall_clock_sec, crash/OOM status.",
            f"- Algorithms: `{', '.join(algos)}`",
            f"- Scenarios: `{', '.join(scenarios)}`",
            f"- Pilot budget: `{timesteps}` timesteps, `{eval_episodes}` eval episodes.",
            f"- Seed policy: `{', '.join(str(seed) for seed in seeds)}`; aggregate all seeds.",
            "- Claim boundary: matrix results are training evidence, not paper claim by themselves.",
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
                "| `documents/experiments/` | experiment matrix and command notes only |",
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
        "algorithm_configs": algorithm_configs,
        "scenarios": scenarios,
        "seeds": seeds,
        "timesteps": timesteps,
        "eval_episodes": eval_episodes,
        "num_workers": num_jobs,
        "matrix_path": matrix_path,
        "jobs": build_jobs(algos, scenarios, seeds, timesteps, algorithm_configs),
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
    config_path = job.get("algorithm_config")
    config = load_yaml_file(PROJECT_ROOT / config_path) if config_path else None

    print("=" * 80, flush=True)
    print(f"[{now_iso()}] START {job_name}", flush=True)
    print(
        f"scenario={scenario} algo={algo} seed={seed} timesteps={timesteps} n_envs={n_envs}",
        flush=True,
    )

    started = time.perf_counter()
    row: Dict[str, Any] = {
        "job_id": job["job_id"],
        "worker": worker,
        "scenario": scenario,
        "algo": algo,
        "algorithm_config": config_path or "",
        "seed": seed,
        "timesteps": timesteps,
        "n_envs": n_envs,
        "status": "running",
    }
    append_tsv(
        run_dir / f"EXPERIMENT_TRACKER_worker_{worker}.tsv",
        TRACKER_FIELDS,
        {
            "id": job_name,
            "stage": "pilot",
            "claim": "baseline_matrix_probe",
            "variant": f"{scenario}:{algo}",
            "seed": seed,
            "budget": timesteps,
            "status": "running",
            "notes": "remote pilot job started",
        },
    )

    try:
        train_output_dir, model_path = train_single_scenario(
            scenario=scenario,
            algo=algo,
            total_timesteps=timesteps,
            n_envs=n_envs,
            seed=seed,
            config=config,
            config_path=config_path,
            progress_bar=progress_bar,
        )
        model_path_obj = normalize_model_path(model_path)
        model = ALGORITHMS[algo].load(str(model_path_obj))
        vec_normalize_path = model_path_obj.parent / "vec_normalize.pkl"
        vec_normalize_arg = str(vec_normalize_path) if vec_normalize_path.exists() else None
        eval_result = evaluate_model(
            model,
            scenario,
            n_episodes=eval_episodes,
            seed=seed + 10_000,
            render_mode=None,
            vec_normalize_path=vec_normalize_arg,
        )
        eval_dir.mkdir(parents=True, exist_ok=True)
        eval_result_path.write_text(
            json.dumps(eval_result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        single_result_dir = result_dir_for_output(train_output_dir)
        metrics_summary_path = write_single_run_evaluation_artifacts(
            result_dir=single_result_dir,
            scenario=scenario,
            algo=algo,
            model_path=model_path_obj,
            eval_result=eval_result,
            eval_episodes=eval_episodes,
            eval_seed=seed + 10_000,
            vec_normalize_path=vec_normalize_arg,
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
                "result_dir": str(single_result_dir),
                "model_path": str(model_path_obj),
                "vec_normalize_path": vec_normalize_arg or "",
                "vec_normalize_loaded": eval_result.get("vec_normalize_loaded", False),
                "eval_result_path": str(eval_result_path),
                "metrics_summary_path": str(metrics_summary_path),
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
    append_tsv(
        run_dir / f"EXPERIMENT_TRACKER_worker_{worker}.tsv",
        TRACKER_FIELDS,
        {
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
        },
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="运行 baseline DRL 任务-算法矩阵实验")
    parser.add_argument("--matrix", default=None, help="实验矩阵 YAML；优先读取 active_batch")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--algos", default=None)
    parser.add_argument("--scenarios", default=None)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--seeds", default=None, help="逗号分隔多 seed，例如 1,2,3")
    parser.add_argument("--n-envs", type=int, default=None, help="PPO 使用的并行环境数")
    parser.add_argument("--offpolicy-n-envs", type=int, default=None)
    parser.add_argument("--algorithm-config-dir", default=str(ALGORITHM_CONFIG_ROOT))
    parser.add_argument("--no-algo-config", action="store_true")
    parser.add_argument("--job-index", type=int, default=0)
    parser.add_argument("--num-jobs", type=int, default=1)
    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--progress-bar", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="只解析矩阵并打印 job，不写产物")
    args = parser.parse_args()

    matrix = load_matrix(args.matrix)
    batch = matrix_batch(matrix)

    run_id = (
        args.run_id
        or batch.get("run_id")
        or matrix.get("run_id")
        or (matrix.get("run") or {}).get("id")
        or datetime.now().strftime("baseline_drl_%Y%m%d_%H%M%S")
    )
    algos = normalize_string_list(
        args.algos, normalize_string_list(batch.get("algorithms"), DEFAULT_ALGOS)
    )
    algos = [algo.lower() for algo in algos]
    unknown_algos = [algo for algo in algos if algo not in ALGORITHMS]
    if unknown_algos:
        raise SystemExit(f"未知算法: {unknown_algos}; 可用算法: {sorted(ALGORITHMS)}")

    scenarios = normalize_scenarios(
        args.scenarios, normalize_scenarios(batch.get("scenarios"), DEFAULT_SCENARIOS)
    )
    if args.seeds is not None:
        seeds = parse_int_csv_arg(args.seeds)
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = normalize_seed_list(batch.get("seeds"), [42])
    timesteps = (
        args.timesteps if args.timesteps is not None else int(batch.get("timesteps", 100_000))
    )
    eval_episodes = (
        args.eval_episodes if args.eval_episodes is not None else int(batch.get("eval_episodes", 5))
    )
    n_envs_value = batch.get("n_envs")
    n_envs = (
        args.n_envs
        if args.n_envs is not None
        else resolve_n_envs(n_envs_value, key="ppo", default=8)
    )
    offpolicy_n_envs = (
        args.offpolicy_n_envs
        if args.offpolicy_n_envs is not None
        else resolve_n_envs(n_envs_value, key="sac", default=int(batch.get("offpolicy_n_envs", 1)))
    )
    algorithm_configs = resolve_algorithm_configs(
        algos,
        batch,
        config_dir=Path(args.algorithm_config_dir),
        use_algo_config=not args.no_algo_config,
    )
    all_jobs = build_jobs(algos, scenarios, seeds, timesteps, algorithm_configs)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "matrix": args.matrix,
                    "algorithms": algos,
                    "algorithm_configs": algorithm_configs,
                    "scenarios": scenarios,
                    "seeds": seeds,
                    "timesteps": timesteps,
                    "eval_episodes": eval_episodes,
                    "n_envs": n_envs,
                    "offpolicy_n_envs": offpolicy_n_envs,
                    "num_jobs": args.num_jobs,
                    "job_count": len(all_jobs),
                    "jobs": all_jobs,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    run_dir = RESULT_ROOT / run_id
    prepare_run_artifacts(
        run_dir,
        run_id=run_id,
        algos=algos,
        scenarios=scenarios,
        timesteps=timesteps,
        eval_episodes=eval_episodes,
        seeds=seeds,
        num_jobs=args.num_jobs,
        algorithm_configs=algorithm_configs,
        matrix_path=args.matrix,
    )

    worker_jobs = [
        job for job in all_jobs if int(job["job_id"]) % int(args.num_jobs) == int(args.job_index)
    ]
    if args.max_jobs is not None:
        worker_jobs = worker_jobs[: args.max_jobs]

    state: Dict[str, Any] = {
        "run_id": run_id,
        "worker": args.job_index,
        "num_workers": args.num_jobs,
        "started_at": now_iso(),
        "status": "running",
        "matrix": args.matrix,
        "algorithms": algos,
        "scenarios": scenarios,
        "seeds": seeds,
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
            eval_episodes=eval_episodes,
            onpolicy_n_envs=n_envs,
            offpolicy_n_envs=offpolicy_n_envs,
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
