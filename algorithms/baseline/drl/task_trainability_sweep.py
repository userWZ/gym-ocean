#!/usr/bin/env python3
"""
Run a PPO trainability sweep over all registered gym-ocean task defaults.

The sweep is intentionally task-level rather than scenario-group-level:
- evaluate a random policy on each default task config
- train one baseline policy per task
- evaluate the trained policy
- write an incremental JSON summary under algorithms/baseline/result/
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

# 产物仍落在 algorithms/baseline/ 下（parents[1]），与 AGENTS.md 约定一致。
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "output"
RESULT_ROOT = Path(__file__).resolve().parents[1] / "result"

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

import gym_ocean

TASK_CONFIGS: Dict[str, str] = {
    "path_following": "path_following/default",
    "hover": "hover/default",
    "trajectory_tracking": "trajectory_tracking/default",
    "docking": "docking/default",
    "data_collection": "data_collection/default",
    "terrain_following": "terrain_following/default",
    "tidal_nav": "tidal_nav/default",
    "waypoint_nav": "waypoint_nav/trainability/medium",
    "depth_tracking": "depth_tracking/default",
    "target_tracking": "target_tracking/default",
}

ALGORITHMS = {
    "ppo": PPO,
    "sac": SAC,
}


def save_model_vec_normalize(model: Any, path: Path) -> bool:
    """Save the model's VecNormalize statistics when normalization is active."""
    vec_normalize = model.get_vec_normalize_env()
    if vec_normalize is None:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    vec_normalize.save(str(path))
    return True


class EvalCallbackWithVecNormalize(EvalCallback):
    """EvalCallback variant that snapshots VecNormalize stats with best_model.zip."""

    def __init__(self, *args, best_vec_normalize_path: Optional[Path] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.best_vec_normalize_path = best_vec_normalize_path

    def _on_step(self) -> bool:
        previous_best = self.best_mean_reward
        continue_training = super()._on_step()
        if self.best_vec_normalize_path is not None and self.best_mean_reward > previous_best:
            save_model_vec_normalize(self.model, self.best_vec_normalize_path)
        return continue_training


def policy_delta(
    final_policy: Dict[str, Any], best_policy: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """Compare final and best policy metrics for trainability audit."""
    if best_policy is None:
        return {
            "best_available": False,
            "final_policy_regression": False,
        }

    reward_delta = best_policy["mean_reward"] - final_policy["mean_reward"]
    success_delta = best_policy["success_rate"] - final_policy["success_rate"]
    progress_delta = best_policy["mean_final_progress"] - final_policy["mean_final_progress"]
    return {
        "best_available": True,
        "best_minus_final_reward": float(reward_delta),
        "best_minus_final_success_rate": float(success_delta),
        "best_minus_final_progress": float(progress_delta),
        "final_policy_regression": bool(
            success_delta > 0.0 or reward_delta > 0.0 or progress_delta > 0.0
        ),
    }


def make_env(config_name: str, seed: int, rank: int, max_steps: Optional[int] = None):
    """Create one monitored environment thunk for SB3 vector envs."""

    def _init():
        overrides = {"max_steps": max_steps} if max_steps is not None else {}
        env = gym_ocean.make(config_name, **overrides)
        env.reset(seed=seed + rank)
        return Monitor(env)

    set_random_seed(seed)
    return _init


def create_vec_env(
    config_name: str,
    n_envs: int,
    seed: int,
    max_steps: Optional[int] = None,
):
    env_fns = [make_env(config_name, seed=seed, rank=i, max_steps=max_steps) for i in range(n_envs)]
    if n_envs == 1:
        return DummyVecEnv(env_fns)
    return SubprocVecEnv(env_fns)


def create_eval_env(config_name: str, max_steps: Optional[int] = None):
    overrides = {"max_steps": max_steps} if max_steps is not None else {}
    return gym_ocean.make(config_name, **overrides)


def maybe_wrap_vec_normalize(env, args: argparse.Namespace):
    """Optionally normalize raw physical observations/rewards for SB3."""
    if not (args.normalize_obs or args.normalize_reward):
        return env
    return VecNormalize(
        env,
        norm_obs=args.normalize_obs,
        norm_reward=args.normalize_reward,
        clip_obs=args.clip_obs,
        clip_reward=args.clip_reward,
        gamma=args.gamma,
    )


def maybe_create_eval_callback(
    config_name: str,
    args: argparse.Namespace,
    task_output_dir: Path,
):
    """Create an optional EvalCallback with matching VecNormalize settings."""
    if args.eval_freq <= 0:
        return None

    eval_env = create_vec_env(
        config_name=config_name,
        n_envs=1,
        seed=args.seed + 1000,
        max_steps=args.max_steps,
    )
    if args.normalize_obs or args.normalize_reward:
        eval_env = VecNormalize(
            eval_env,
            norm_obs=args.normalize_obs,
            norm_reward=False,
            clip_obs=args.clip_obs,
            gamma=args.gamma,
            training=False,
        )

    return EvalCallbackWithVecNormalize(
        eval_env,
        best_model_save_path=str(task_output_dir),
        best_vec_normalize_path=task_output_dir / "best_vec_normalize.pkl",
        log_path=str(task_output_dir / "eval"),
        eval_freq=max(args.eval_freq // max(args.n_envs, 1), 1),
        n_eval_episodes=args.n_eval_episodes,
        deterministic=True,
        render=False,
    )


def load_eval_curve(task_output_dir: Path) -> List[Dict[str, Any]]:
    eval_path = task_output_dir / "eval" / "evaluations.npz"
    if not eval_path.exists():
        return []
    data = np.load(eval_path)
    timesteps = data["timesteps"].tolist()
    results = data["results"]
    ep_lengths = data["ep_lengths"]
    curve = []
    for idx, timestep in enumerate(timesteps):
        rewards = np.asarray(results[idx], dtype=np.float64)
        lengths = np.asarray(ep_lengths[idx], dtype=np.float64)
        curve.append(
            {
                "timesteps": int(timestep),
                "mean_reward": float(np.mean(rewards)),
                "std_reward": float(np.std(rewards)),
                "mean_length": float(np.mean(lengths)),
            }
        )
    return curve


def normalize_eval_observation(
    obs: np.ndarray, vec_normalize: Optional[VecNormalize]
) -> np.ndarray:
    if vec_normalize is None or not vec_normalize.norm_obs:
        return obs
    normalized = vec_normalize.normalize_obs(np.asarray(obs)[None, :])
    return normalized[0]


def load_vec_normalize_for_eval(
    config_name: str,
    vec_normalize_path: Path,
    max_steps: Optional[int],
) -> Tuple[Optional[VecNormalize], Optional[Any]]:
    """Load VecNormalize statistics for manual single-env evaluation."""
    if not vec_normalize_path.exists():
        return None, None
    vec_env = create_vec_env(config_name=config_name, n_envs=1, seed=0, max_steps=max_steps)
    vec_normalize = VecNormalize.load(str(vec_normalize_path), vec_env)
    vec_normalize.training = False
    vec_normalize.norm_reward = False
    return vec_normalize, vec_env


def summarize_reward_health(
    config_name: str,
    seed: int,
    max_steps: Optional[int],
    n_steps: int,
) -> Dict[str, Any]:
    env = create_eval_env(config_name, max_steps=max_steps)
    reward_values: List[float] = []
    component_values: Dict[str, List[float]] = defaultdict(list)

    try:
        obs, _ = env.reset(seed=seed)
        for step in range(n_steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            reward_values.append(float(reward))
            for key, value in info.get("reward_terms", {}).items():
                if isinstance(value, (int, float, np.integer, np.floating)):
                    component_values[key].append(float(value))
            if terminated or truncated:
                obs, _ = env.reset(seed=seed + step + 1)
    finally:
        env.close()

    rewards = np.asarray(reward_values, dtype=np.float64)
    finite = bool(np.isfinite(rewards).all()) if rewards.size else False
    return {
        "reward_mean": float(np.mean(rewards)) if rewards.size else 0.0,
        "reward_std": float(np.std(rewards)) if rewards.size else 0.0,
        "reward_min": float(np.min(rewards)) if rewards.size else 0.0,
        "reward_max": float(np.max(rewards)) if rewards.size else 0.0,
        "reward_nonzero_ratio": float(np.mean(np.abs(rewards) > 1e-12)) if rewards.size else 0.0,
        "reward_finite": finite,
        "component_means": {
            key: float(np.mean(values)) for key, values in sorted(component_values.items())
        },
    }


def evaluate_policy(
    config_name: str,
    *,
    model: Optional[Any],
    vec_normalize: Optional[VecNormalize] = None,
    n_episodes: int,
    seed: int,
    max_steps: Optional[int],
) -> Dict[str, Any]:
    env = create_eval_env(config_name, max_steps=max_steps)
    rewards: List[float] = []
    lengths: List[int] = []
    successes: List[bool] = []
    final_progress: List[float] = []
    termination_reasons: Counter[str] = Counter()

    try:
        for episode in range(n_episodes):
            obs, _ = env.reset(seed=seed + episode)
            done = False
            episode_reward = 0.0
            episode_length = 0
            last_info: Dict[str, Any] = {}

            while not done:
                if model is None:
                    action = env.action_space.sample()
                else:
                    model_obs = normalize_eval_observation(obs, vec_normalize)
                    action, _ = model.predict(model_obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += float(reward)
                episode_length += 1
                done = bool(terminated or truncated)
                last_info = info

            termination = last_info.get("termination", {})
            episode_summary = last_info.get("episode_summary", last_info.get("episode", {}))
            task_metrics = last_info.get("task_metrics", {})

            success = bool(termination.get("success", episode_summary.get("success", False)))
            reason = str(
                termination.get("reason", episode_summary.get("termination_reason", "unknown"))
            )

            rewards.append(episode_reward)
            lengths.append(episode_length)
            successes.append(success)
            termination_reasons[reason] += 1
            final_progress.append(float(task_metrics.get("progress", 0.0)))
    finally:
        env.close()

    rewards_arr = np.asarray(rewards, dtype=np.float64)
    lengths_arr = np.asarray(lengths, dtype=np.float64)
    progress_arr = np.asarray(final_progress, dtype=np.float64)

    return {
        "mean_reward": float(np.mean(rewards_arr)),
        "std_reward": float(np.std(rewards_arr)),
        "min_reward": float(np.min(rewards_arr)),
        "max_reward": float(np.max(rewards_arr)),
        "success_rate": float(np.mean(successes)),
        "mean_episode_length": float(np.mean(lengths_arr)),
        "mean_final_progress": float(np.mean(progress_arr)),
        "termination_reasons": dict(sorted(termination_reasons.items())),
        "episode_rewards": [float(value) for value in rewards],
        "episode_lengths": [int(value) for value in lengths],
        "episode_successes": [bool(value) for value in successes],
    }


def algo_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    if args.algo == "ppo":
        return {
            "learning_rate": args.learning_rate,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "n_epochs": args.n_epochs,
            "gamma": args.gamma,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": args.ent_coef,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "policy_kwargs": {"net_arch": {"pi": [256, 256], "vf": [256, 256]}},
        }

    return {
        "learning_rate": args.learning_rate,
        "buffer_size": args.buffer_size,
        "learning_starts": min(args.learning_starts, max(args.timesteps // 10, 1)),
        "batch_size": args.batch_size,
        "tau": 0.005,
        "gamma": args.gamma,
        "train_freq": 1,
        "gradient_steps": 1,
        "ent_coef": "auto",
        "policy_kwargs": {"net_arch": {"pi": [256, 256], "qf": [256, 256]}},
    }


def parse_tasks(raw_tasks: Optional[str]) -> List[Tuple[str, str]]:
    if raw_tasks is None or raw_tasks.strip().lower() == "all":
        return list(TASK_CONFIGS.items())

    selected = []
    for task in [item.strip() for item in raw_tasks.split(",") if item.strip()]:
        if task not in TASK_CONFIGS:
            raise ValueError(f"未知 task: {task}. 可用任务: {sorted(TASK_CONFIGS)}")
        selected.append((task, TASK_CONFIGS[task]))
    return selected


def write_summary(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def train_one_task(
    task_name: str,
    config_name: str,
    args: argparse.Namespace,
    run_output_dir: Path,
) -> Dict[str, Any]:
    task_output_dir = run_output_dir / task_name
    task_output_dir.mkdir(parents=True, exist_ok=True)
    model_path = task_output_dir / f"{args.algo}_final_model"

    print(f"\n{'=' * 80}", flush=True)
    print(f"Task: {task_name} ({config_name})", flush=True)
    print(f"输出目录: {task_output_dir}", flush=True)
    print(f"{'=' * 80}", flush=True)

    reward_health = summarize_reward_health(
        config_name=config_name,
        seed=args.seed,
        max_steps=args.max_steps,
        n_steps=args.reward_health_steps,
    )
    print(
        "奖励健康: "
        f"mean={reward_health['reward_mean']:.3f}, "
        f"std={reward_health['reward_std']:.3f}, "
        f"finite={reward_health['reward_finite']}",
        flush=True,
    )

    random_policy = evaluate_policy(
        config_name,
        model=None,
        n_episodes=args.episodes,
        seed=args.seed,
        max_steps=args.max_steps,
    )
    print(
        "随机策略: "
        f"reward={random_policy['mean_reward']:.2f}, "
        f"success={random_policy['success_rate']:.2f}, "
        f"progress={random_policy['mean_final_progress']:.3f}",
        flush=True,
    )

    train_env = create_vec_env(
        config_name=config_name,
        n_envs=args.n_envs,
        seed=args.seed,
        max_steps=args.max_steps,
    )
    train_env = maybe_wrap_vec_normalize(train_env, args)
    vec_normalize = train_env if isinstance(train_env, VecNormalize) else None
    final_policy: Optional[Dict[str, Any]] = None
    best_policy: Optional[Dict[str, Any]] = None
    selected_policy_name = "final"
    selected_policy: Optional[Dict[str, Any]] = None
    final_vec_normalize_path = task_output_dir / "final_vec_normalize.pkl"
    legacy_vec_normalize_path = task_output_dir / "vec_normalize.pkl"
    best_model_path = task_output_dir / "best_model.zip"
    best_vec_normalize_path = task_output_dir / "best_vec_normalize.pkl"
    best_vec_normalize_source: Optional[str] = None
    try:
        model_cls = ALGORITHMS[args.algo]
        model = model_cls(
            policy="MlpPolicy",
            env=train_env,
            tensorboard_log=str(task_output_dir / "logs"),
            seed=args.seed,
            verbose=args.sb3_verbose,
            **algo_kwargs(args),
        )
        eval_callback = maybe_create_eval_callback(config_name, args, task_output_dir)
        model.learn(
            total_timesteps=args.timesteps,
            callback=eval_callback,
            progress_bar=args.progress_bar,
        )
        model.save(str(model_path))
        if isinstance(train_env, VecNormalize):
            train_env.save(str(final_vec_normalize_path))
            train_env.save(str(legacy_vec_normalize_path))

        final_policy = evaluate_policy(
            config_name,
            model=model,
            vec_normalize=vec_normalize,
            n_episodes=args.episodes,
            seed=args.seed + 10_000,
            max_steps=args.max_steps,
        )

        if best_model_path.exists():
            best_model = model_cls.load(str(best_model_path), device="cpu")
            best_vec_normalize = None
            best_vec_env = None
            if isinstance(train_env, VecNormalize):
                if best_vec_normalize_path.exists():
                    best_vec_normalize_source = "best"
                    best_vec_normalize, best_vec_env = load_vec_normalize_for_eval(
                        config_name, best_vec_normalize_path, args.max_steps
                    )
                else:
                    best_vec_normalize_source = "final_fallback"
                    best_vec_normalize, best_vec_env = load_vec_normalize_for_eval(
                        config_name, final_vec_normalize_path, args.max_steps
                    )
            try:
                best_policy = evaluate_policy(
                    config_name,
                    model=best_model,
                    vec_normalize=best_vec_normalize,
                    n_episodes=args.episodes,
                    seed=args.seed + 10_000,
                    max_steps=args.max_steps,
                )
            finally:
                if best_vec_normalize is not None:
                    best_vec_normalize.close()
                elif best_vec_env is not None:
                    best_vec_env.close()

        if best_policy is not None:
            selected_policy_name = "best"
            selected_policy = best_policy
        else:
            selected_policy = final_policy
    finally:
        train_env.close()

    assert final_policy is not None
    assert selected_policy is not None
    print(
        "最终策略: "
        f"reward={final_policy['mean_reward']:.2f}, "
        f"success={final_policy['success_rate']:.2f}, "
        f"progress={final_policy['mean_final_progress']:.3f}",
        flush=True,
    )
    if best_policy is not None:
        print(
            "最佳策略: "
            f"reward={best_policy['mean_reward']:.2f}, "
            f"success={best_policy['success_rate']:.2f}, "
            f"progress={best_policy['mean_final_progress']:.3f}",
            flush=True,
        )
    if selected_policy_name != "final":
        print(f"verdict 使用策略: {selected_policy_name}", flush=True)

    reward_improvement = selected_policy["mean_reward"] - random_policy["mean_reward"]
    success_improvement = selected_policy["success_rate"] - random_policy["success_rate"]
    progress_improvement = (
        selected_policy["mean_final_progress"] - random_policy["mean_final_progress"]
    )

    effective_completion = selected_policy["success_rate"] >= args.success_threshold
    trainability_signal = (
        reward_health["reward_finite"]
        and reward_improvement > args.min_reward_improvement
        and selected_policy["success_rate"] >= random_policy["success_rate"]
    )

    task_summary = {
        "task": task_name,
        "config": config_name,
        "model_path": str(
            best_model_path if selected_policy_name == "best" else model_path.with_suffix(".zip")
        ),
        "selected_policy": selected_policy_name,
        "final_model_path": str(model_path.with_suffix(".zip")),
        "best_model_path": str(best_model_path) if best_model_path.exists() else None,
        "final_vec_normalize_path": (
            str(final_vec_normalize_path) if final_vec_normalize_path.exists() else None
        ),
        "best_vec_normalize_path": (
            str(best_vec_normalize_path) if best_vec_normalize_path.exists() else None
        ),
        "best_vec_normalize_source": best_vec_normalize_source,
        "reward_health": reward_health,
        "random_policy": random_policy,
        "trained_policy": selected_policy,
        "final_policy": final_policy,
        "best_policy": best_policy,
        "policy_delta": policy_delta(final_policy, best_policy),
        "eval_curve": load_eval_curve(task_output_dir),
        "reward_improvement": float(reward_improvement),
        "success_improvement": float(success_improvement),
        "progress_improvement": float(progress_improvement),
        "effective_completion": bool(effective_completion),
        "trainability_signal": bool(trainability_signal),
    }

    with open(task_output_dir / "summary.yaml", "w") as f:
        yaml.safe_dump(task_summary, f, allow_unicode=True, sort_keys=False)

    return task_summary


def build_summary(
    args: argparse.Namespace,
    run_id: str,
    output_dir: Path,
    result_path: Path,
    reports: List[Dict[str, Any]],
    failures: List[Dict[str, str]],
) -> Dict[str, Any]:
    completed = [r for r in reports if r.get("effective_completion")]
    trainable = [r for r in reports if r.get("trainability_signal")]

    return {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "algorithm": args.algo,
        "timesteps": args.timesteps,
        "n_envs": args.n_envs,
        "episodes": args.episodes,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "normalize_obs": args.normalize_obs,
        "normalize_reward": args.normalize_reward,
        "success_threshold": args.success_threshold,
        "output_dir": str(output_dir),
        "result_path": str(result_path),
        "n_reports": len(reports),
        "n_failures": len(failures),
        "n_effective_completion": len(completed),
        "n_trainability_signal": len(trainable),
        "effective_completion_tasks": [r["task"] for r in completed],
        "trainability_signal_tasks": [r["task"] for r in trainable],
        "failures": failures,
        "reports": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baseline trainability sweep for all task defaults."
    )
    parser.add_argument("--tasks", type=str, default="all", help="逗号分隔 task 列表，默认 all")
    parser.add_argument("--algo", choices=sorted(ALGORITHMS), default="ppo")
    parser.add_argument("--timesteps", type=int, default=50_000, help="每个 task 的训练步数")
    parser.add_argument("--n-envs", type=int, default=8, help="并行环境数量")
    parser.add_argument("--episodes", type=int, default=5, help="随机/训练策略评估 episode 数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-steps", type=int, default=None, help="覆盖环境 max_steps，默认用配置值"
    )
    parser.add_argument("--reward-health-steps", type=int, default=512)
    parser.add_argument("--success-threshold", type=float, default=0.6)
    parser.add_argument("--min-reward-improvement", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--normalize-obs", action="store_true")
    parser.add_argument("--normalize-reward", action="store_true")
    parser.add_argument("--clip-obs", type=float, default=10.0)
    parser.add_argument("--clip-reward", type=float, default=10.0)
    parser.add_argument("--eval-freq", type=int, default=0)
    parser.add_argument("--n-eval-episodes", type=int, default=5)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--learning-starts", type=int, default=1000)
    parser.add_argument("--sb3-verbose", type=int, default=0)
    parser.add_argument("--progress-bar", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args()

    tasks = parse_tasks(args.tasks)
    run_id = args.run_id or datetime.now().strftime("all_tasks_%Y%m%d_%H%M%S")
    output_dir = OUTPUT_ROOT / "task_trainability" / run_id
    result_path = RESULT_ROOT / f"task_trainability_{run_id}.json"
    reports: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    output_dir.mkdir(parents=True, exist_ok=True)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)

    metadata_path = output_dir / "run_config.yaml"
    with open(metadata_path, "w") as f:
        yaml.safe_dump(vars(args), f, allow_unicode=True, sort_keys=False)

    print(f"Run ID: {run_id}", flush=True)
    print(f"任务数: {len(tasks)}", flush=True)
    print(f"训练步数/task: {args.timesteps}", flush=True)
    print(f"结果 JSON: {result_path}", flush=True)

    write_summary(
        result_path,
        build_summary(args, run_id, output_dir, result_path, reports, failures),
    )

    for task_name, config_name in tasks:
        try:
            report = train_one_task(task_name, config_name, args, output_dir)
            reports.append(report)
        except Exception as exc:
            print(f"\n任务失败: {task_name}: {exc}", flush=True)
            import traceback

            traceback.print_exc()
            failures.append({"task": task_name, "config": config_name, "error": str(exc)})
            if args.stop_on_error:
                break
        finally:
            write_summary(
                result_path,
                build_summary(args, run_id, output_dir, result_path, reports, failures),
            )

    summary = build_summary(args, run_id, output_dir, result_path, reports, failures)
    write_summary(result_path, summary)

    print("\n" + "=" * 80, flush=True)
    print("Sweep 完成", flush=True)
    print(f"有效完成 task: {summary['n_effective_completion']}/{summary['n_reports']}", flush=True)
    print(
        f"有可训练信号 task: {summary['n_trainability_signal']}/{summary['n_reports']}", flush=True
    )
    print(f"失败 task: {summary['n_failures']}", flush=True)
    print(f"结果: {result_path}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
