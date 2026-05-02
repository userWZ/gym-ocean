#!/usr/bin/env python3
"""Run the four-task Residual RL paper experiment matrix.

Active tasks:
  PathFollowing, Hover, TrajectoryTracking, TerrainFollowing.

Docking is intentionally excluded from the default matrix according to
CURRENT_FOCUS.md because its baseline controller is not strong enough yet.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from gym_ocean.config import Config
from gym_ocean.envs.wrappers.residual import create_baseline_controller, wrap_residual_rl

from algorithms.residual_rl.evaluate import build_summary, run_episodes
from algorithms.residual_rl.registry import (
    DEFAULT_EVAL_EPISODES,
    DEFAULT_SEEDS,
    METHODS,
    METHOD_LABELS,
    OUTPUT_ROOT,
    QUICK_EVAL_EPISODES,
    RESULT_ROOT,
    get_config,
    get_task,
    get_timesteps,
    iter_experiment_grid,
    task_names,
)


N_ENVS = 4


def _progress_bar_available() -> bool:
    return (
        importlib.util.find_spec("tqdm") is not None
        and importlib.util.find_spec("rich") is not None
    )


def _make_pure_env(task: str, config_name: str, seed: int, rank: int = 0):
    def _init():
        cfg = Config.from_yaml(config_name)
        env = get_task(task).env_cls(env_config=cfg)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env

    set_random_seed(seed + rank)
    return _init


def _make_residual_env(
    task: str,
    config_name: str,
    baseline: str,
    mode: str,
    seed: int,
    rank: int = 0,
    scale: float = 0.3,
    gate_init_beta: float = -2.0,
    gate_scale: float = 10.0,
):
    def _init():
        cfg = Config.from_yaml(config_name)
        env = get_task(task).env_cls(env_config=cfg)
        env = wrap_residual_rl(
            env,
            baseline_name=baseline,
            residual_scale=scale,
            augment_obs=True,
            mode=mode,
            gate_init_beta=gate_init_beta,
            gate_scale=gate_scale,
        )
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env

    set_random_seed(seed + rank)
    return _init


def train_ppo(
    task: str,
    config_name: str,
    timesteps: int,
    output_dir: Path,
    seed: int,
    quick: bool = False,
) -> Path:
    """Train pure PPO on the native environment."""
    n_envs = 1 if quick else N_ENVS
    output_dir.mkdir(parents=True, exist_ok=True)

    train_env_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    train_env = train_env_cls([
        _make_pure_env(task, config_name, seed, i) for i in range(n_envs)
    ])
    eval_env = DummyVecEnv([_make_pure_env(task, config_name, seed + 1000, 0)])

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / "best_model"),
        log_path=str(output_dir / "eval_logs"),
        eval_freq=max(timesteps // (20 * n_envs), 2500),
        n_eval_episodes=5 if quick else 10,
        deterministic=True,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(timesteps // (10 * n_envs), 5000),
        save_path=str(output_dir / "checkpoints"),
        name_prefix="ppo",
    )

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        verbose=1,
        tensorboard_log=str(output_dir / "tb_logs"),
        seed=seed,
    )
    model.learn(
        total_timesteps=timesteps,
        callback=CallbackList([eval_callback, checkpoint_callback]),
        progress_bar=_progress_bar_available(),
    )
    model.save(str(output_dir / "final_model"))
    train_env.close()
    eval_env.close()
    return output_dir / "final_model.zip"


def train_residual(
    task: str,
    config_name: str,
    baseline: str,
    mode: str,
    timesteps: int,
    output_dir: Path,
    seed: int,
    quick: bool = False,
    scale: float = 0.3,
    gate_init_beta: float = -2.0,
    gate_scale: float = 10.0,
) -> Path:
    """Train Res-PPO or AR-PPO."""
    n_envs = 1 if quick else N_ENVS
    output_dir.mkdir(parents=True, exist_ok=True)

    train_env_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    train_env = train_env_cls([
        _make_residual_env(
            task,
            config_name,
            baseline,
            mode,
            seed,
            i,
            scale=scale,
            gate_init_beta=gate_init_beta,
            gate_scale=gate_scale,
        )
        for i in range(n_envs)
    ])
    eval_env = DummyVecEnv([
        _make_residual_env(
            task,
            config_name,
            baseline,
            mode,
            seed + 1000,
            0,
            scale=scale,
            gate_init_beta=gate_init_beta,
            gate_scale=gate_scale,
        )
    ])

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / "best_model"),
        log_path=str(output_dir / "eval_logs"),
        eval_freq=max(timesteps // (20 * n_envs), 2500),
        n_eval_episodes=5 if quick else 10,
        deterministic=True,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(timesteps // (10 * n_envs), 5000),
        save_path=str(output_dir / "checkpoints"),
        name_prefix="residual",
    )

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        verbose=1,
        tensorboard_log=str(output_dir / "tb_logs"),
        seed=seed,
    )
    model.learn(
        total_timesteps=timesteps,
        callback=CallbackList([eval_callback, checkpoint_callback]),
        progress_bar=_progress_bar_available(),
    )
    model.save(str(output_dir / "final_model"))
    train_env.close()
    eval_env.close()
    return output_dir / "final_model.zip"


def evaluate_pid(
    task: str,
    config_name: str,
    baseline: str,
    n_episodes: int,
    seed: int,
    output_dir: Path,
) -> Dict:
    cfg = Config.from_yaml(config_name)
    env = get_task(task).env_cls(env_config=cfg)
    ctrl = create_baseline_controller(baseline)
    results = run_episodes(env, task, n_episodes, seed, controller=ctrl)
    env.close()
    summary = build_summary("PID", task, config_name, results)
    _write_eval(output_dir, "pid", summary, results)
    return summary


def evaluate_trained_model(
    task: str,
    config_name: str,
    model_path: Path,
    baseline: Optional[str],
    mode: Optional[str],
    method_label: str,
    n_episodes: int,
    seed: int,
    output_dir: Path,
    scale: float = 0.3,
    gate_init_beta: float = -2.0,
    gate_scale: float = 10.0,
) -> Dict:
    cfg = Config.from_yaml(config_name)
    env = get_task(task).env_cls(env_config=cfg)
    if baseline and mode:
        env = wrap_residual_rl(
            env,
            baseline_name=baseline,
            residual_scale=scale,
            augment_obs=True,
            mode=mode,
            gate_init_beta=gate_init_beta,
            gate_scale=gate_scale,
        )
    model = PPO.load(str(model_path))
    results = run_episodes(env, task, n_episodes, seed, agent=model)
    env.close()
    summary = build_summary(method_label, task, config_name, results)
    _write_eval(output_dir, method_label.lower().replace("-", "_"), summary, results)
    return summary


def _write_eval(output_dir: Path, stem: str, summary: Dict, episodes: List[Dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / f"{stem}_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(output_dir / f"{stem}_episodes.json", "w") as f:
        json.dump(episodes, f, indent=2, ensure_ascii=False)


def run_experiment(
    task: str,
    difficulty: str,
    method: str,
    seed: int,
    quick: bool = False,
    scale: float = 0.3,
    gate_init_beta: float = -2.0,
    gate_scale: float = 10.0,
) -> Dict:
    spec = get_task(task)
    config_name = get_config(task, difficulty)
    timesteps = get_timesteps(task, difficulty, quick=quick)
    n_eval = QUICK_EVAL_EPISODES if quick else DEFAULT_EVAL_EPISODES

    output_dir = OUTPUT_ROOT / "paper" / task / difficulty / method / f"seed_{seed}"
    eval_dir = RESULT_ROOT / "paper" / task / difficulty / method / f"seed_{seed}"

    print(f"\n{'#' * 72}")
    print(f"Experiment: {task}/{difficulty}/{method}/seed_{seed}")
    print(f"Config:     {config_name}")
    print(f"Timesteps:  {timesteps:,}")
    print(f"Output:     {output_dir}")
    print(f"Eval:       {eval_dir}")
    print(f"{'#' * 72}")

    start = time.time()
    if method == "pid":
        summary = evaluate_pid(
            task,
            config_name,
            spec.baseline,
            n_eval,
            seed,
            eval_dir,
        )
    elif method == "ppo":
        model_path = train_ppo(task, config_name, timesteps, output_dir, seed, quick=quick)
        summary = evaluate_trained_model(
            task,
            config_name,
            model_path,
            None,
            None,
            "PPO",
            n_eval,
            seed,
            eval_dir,
        )
    elif method == "res_ppo":
        model_path = train_residual(
            task,
            config_name,
            spec.baseline,
            "additive",
            timesteps,
            output_dir,
            seed,
            quick=quick,
            scale=scale,
        )
        summary = evaluate_trained_model(
            task,
            config_name,
            model_path,
            spec.baseline,
            "additive",
            "Res-PPO",
            n_eval,
            seed,
            eval_dir,
            scale=scale,
        )
    elif method == "ar_ppo":
        model_path = train_residual(
            task,
            config_name,
            spec.baseline,
            "adaptive",
            timesteps,
            output_dir,
            seed,
            quick=quick,
            scale=scale,
            gate_init_beta=gate_init_beta,
            gate_scale=gate_scale,
        )
        summary = evaluate_trained_model(
            task,
            config_name,
            model_path,
            spec.baseline,
            "adaptive",
            "AR-PPO",
            n_eval,
            seed,
            eval_dir,
            scale=scale,
            gate_init_beta=gate_init_beta,
            gate_scale=gate_scale,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    summary["difficulty"] = difficulty
    summary["seed"] = seed
    summary["method_key"] = method
    summary["elapsed_seconds"] = time.time() - start
    print(
        f"Result: return={summary['return_mean']:.2f}±{summary['return_std']:.2f}, "
        f"success={summary['success_rate']:.1%}, "
        f"time={summary['elapsed_seconds']:.0f}s"
    )
    return summary


def _select_seeds(seed: Optional[int], seeds: Optional[List[int]], quick: bool) -> List[int]:
    if seeds:
        return seeds
    if seed is not None:
        return [seed]
    return [DEFAULT_SEEDS[0]] if quick else list(DEFAULT_SEEDS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Residual RL paper experiments")
    parser.add_argument("--all", action="store_true", help="Run the full four-task matrix")
    parser.add_argument("--task", nargs="+", default=None, choices=task_names())
    parser.add_argument("--difficulty", nargs="+", default=None, choices=["calm", "moderate", "rough"])
    parser.add_argument("--method", nargs="+", default=None, choices=list(METHODS))
    parser.add_argument("--quick", action="store_true", help="Reduced timesteps and one seed by default")
    parser.add_argument("--seed", type=int, default=None, help="Backward-compatible single seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--scale", type=float, default=0.3)
    parser.add_argument("--gate-init-beta", type=float, default=-2.0)
    parser.add_argument("--gate-scale", type=float, default=10.0)
    args = parser.parse_args()

    tasks = None if args.all else args.task
    methods = None if args.all else args.method
    seeds = _select_seeds(args.seed, args.seeds, args.quick)

    summaries: List[Dict] = []
    total_start = time.time()
    grid = list(iter_experiment_grid(tasks, args.difficulty, methods))

    print(f"\n{'=' * 72}")
    print("RESIDUAL RL PAPER EXPERIMENTS")
    print(f"Grid:        {len(grid)} task/difficulty/method combinations")
    print(f"Seeds:       {seeds}")
    print(f"Quick mode:  {args.quick}")
    print(f"{'=' * 72}")

    for idx, (task, difficulty, method) in enumerate(grid, start=1):
        for seed in seeds:
            print(f"\n[{idx}/{len(grid)}] seed={seed}")
            try:
                summaries.append(
                    run_experiment(
                        task,
                        difficulty,
                        method,
                        seed,
                        quick=args.quick,
                        scale=args.scale,
                        gate_init_beta=args.gate_init_beta,
                        gate_scale=args.gate_scale,
                    )
                )
            except Exception as exc:
                print(f"[ERROR] {task}/{difficulty}/{method}/seed_{seed}: {exc}")
                summaries.append(
                    {
                        "task": task,
                        "difficulty": difficulty,
                        "method": METHOD_LABELS.get(method, method),
                        "method_key": method,
                        "seed": seed,
                        "error": str(exc),
                    }
                )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    out = RESULT_ROOT / f"paper_summaries_{timestamp}.json"
    with open(out, "w") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 72}")
    print(f"All summaries saved to: {out}")
    print(f"Total elapsed: {(time.time() - total_start) / 60:.1f} min")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    main()
