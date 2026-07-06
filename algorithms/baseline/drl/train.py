#!/usr/bin/env python3
from __future__ import annotations

"""
统一的 DRL 训练脚本

功能：
- 支持单场景和场景组训练
- 支持 PPO/SAC/TD3/DDPG 算法
- 支持从预训练模型继续训练
- 支持从 YAML 配置文件加载超参数
- 支持多 GPU 训练配置

Usage:
    # 训练单个场景
    python algorithms/baseline/drl/train.py --scenario terrain_following/default

    # 训练场景组
    python algorithms/baseline/drl/train.py --scenario-group core
    python algorithms/baseline/drl/train.py --scenario-group docking

    # 使用配置文件
    python algorithms/baseline/drl/train.py --scenario-group core --config algorithms/baseline/drl/configs/ppo.yaml

    # 从预训练模型继续训练
    python algorithms/baseline/drl/train.py --scenario docking/benchmarks/sac_terminal_v2 \\
        --pretrained results/.../best_model.zip

    # 快速测试训练
    python algorithms/baseline/drl/train.py --scenario terrain_following/default \\
        --timesteps 10000 --n-envs 2
"""

import argparse
import hashlib
import json
import shlex
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
import numpy as np

# Add project root to path（drl/ 在 algorithms/baseline/ 下，repo root 为 parents[3]）
project_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(project_root))

# 产物仍落在 algorithms/baseline/ 下（parents[1]），与 AGENTS.md 的 <method>/output 约定一致。
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "output"
RESULT_ROOT = Path(__file__).resolve().parents[1] / "result"

from stable_baselines3 import DDPG, PPO, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    BaseCallback,
    EvalCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

import gym_ocean
from gym_ocean.config import CONFIG_DIR, compose_config, load_config as load_env_config

# ==============================================================================
# 算法映射
# ==============================================================================

ALGORITHMS = {
    "ppo": PPO,
    "sac": SAC,
    "td3": TD3,
    "ddpg": DDPG,
}


# ==============================================================================
# 预定义场景组
# ==============================================================================

SCENARIO_GROUPS = {
    # 当前保留的核心任务预设
    "core": [
        "data_collection/default",
        "depth_tracking/default",
        "docking/default",
        "hover/default",
        "target_tracking/default",
        "terrain_following/default",
        "tidal_nav/default",
        "trajectory_tracking/default",
        "waypoint_nav/trainability/medium",
    ],
    # Docking SAC smoke / terminal benchmark
    "docking": [
        "docking/benchmarks/sac_easy_v1",
        "docking/benchmarks/sac_terminal_v1",
        "docking/benchmarks/sac_terminal_v2",
    ],
    "terrain_following": [
        "terrain_following/default",
        "terrain_following/benchmarks/complex_no_obstacles",
        "terrain_following/benchmarks/stress_rough_clearance",
    ],
}


# ==============================================================================
# 场景训练步数建议
# ==============================================================================

SCENARIO_TIMESTEPS = {
    "terrain_following/default": 500_000,
    "terrain_following/benchmarks/complex_no_obstacles": 800_000,
    "terrain_following/benchmarks/stress_rough_clearance": 1_200_000,
    "docking/default": 200_000,
    "waypoint_nav/trainability/medium": 300_000,
    "docking/benchmarks/sac_easy_v1": 200_000,
    "docking/benchmarks/sac_terminal_v1": 150_000,
    "docking/benchmarks/sac_terminal_v2": 150_000,
}


# ==============================================================================
# 默认超参数
# ==============================================================================

DEFAULT_PPO_CONFIG = {
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 128,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "policy_kwargs": {"net_arch": {"pi": [256, 256], "vf": [256, 256]}},
}

DEFAULT_SAC_CONFIG = {
    "learning_rate": 3e-4,
    "buffer_size": 1_000_000,
    "learning_starts": 1000,
    "batch_size": 256,
    "tau": 0.005,
    "gamma": 0.99,
    "train_freq": 1,
    "gradient_steps": 1,
    "ent_coef": "auto",
    "policy_kwargs": {"net_arch": {"pi": [256, 256], "qf": [256, 256]}},
}

DEFAULT_TD3_CONFIG = {
    "learning_rate": 1e-3,
    "buffer_size": 1_000_000,
    "learning_starts": 1000,
    "batch_size": 256,
    "tau": 0.005,
    "gamma": 0.99,
    "train_freq": 1,
    "gradient_steps": 1,
    "policy_delay": 2,
    "target_policy_noise": 0.2,
    "target_noise_clip": 0.5,
    "policy_kwargs": {"net_arch": {"pi": [256, 256], "qf": [256, 256]}},
}

DEFAULT_DDPG_CONFIG = {
    "learning_rate": 1e-3,
    "buffer_size": 1_000_000,
    "learning_starts": 1000,
    "batch_size": 256,
    "tau": 0.005,
    "gamma": 0.99,
    "train_freq": 1,
    "gradient_steps": 1,
    "policy_kwargs": {"net_arch": {"pi": [256, 256], "qf": [256, 256]}},
}


# ==============================================================================
# DRL gate contracts
# ==============================================================================


def get_vec_normalize_contract(config: Optional[Dict], gamma: float) -> Dict[str, Any]:
    """Return the train/eval VecNormalize contract used by this script."""
    config = config or {}
    normalize_obs = bool(config.get("normalize_obs", True))
    normalize_reward = bool(config.get("normalize_reward", False))
    return {
        "enabled": bool(normalize_obs or normalize_reward),
        "normalize_obs": normalize_obs,
        "normalize_reward": normalize_reward,
        "train_norm_reward": normalize_reward,
        "eval_norm_reward": False,
        "eval_training": False,
        "clip_obs": float(config.get("clip_obs", 10.0)),
        "clip_reward": float(config.get("clip_reward", 10.0)),
        "gamma": float(gamma),
        "best_stats_file": "vec_normalize.pkl",
        "final_stats_file": "vec_normalize_final.pkl",
        "contract": (
            "vec_normalize.pkl must match best_model.zip; "
            "vec_normalize_final.pkl must match final_model.zip"
        ),
    }


# ==============================================================================
# 环境创建函数
# ==============================================================================


def make_env(scenario: str, seed: int = 0, rank: int = 0):
    """Create environment from scenario config."""

    def _init():
        env = gym_ocean.make(scenario)
        env.reset(seed=seed + rank)
        return Monitor(env)

    set_random_seed(seed)
    return _init


def create_vec_env(scenario: str, n_envs: int = 1, seed: int = 0):
    """Create vectorized environment."""
    if n_envs == 1:
        return DummyVecEnv([make_env(scenario, seed=seed, rank=0)])
    else:
        return SubprocVecEnv([make_env(scenario, seed=seed, rank=i) for i in range(n_envs)])


def maybe_wrap_vec_normalize(
    train_env,
    eval_env,
    config: Optional[Dict],
    gamma: float,
    pretrained_vecnormalize_path: Optional[Path] = None,
):
    """Wrap VecNormalize 以归一化原始物理观测/奖励。

    自 6ff343e (2026-04-14) 起 gym_ocean 环境只输出 raw 物理量
    （含 energy 维度量级 [0, 10000]），训练侧必须显式归一化才能让 policy
    学到合理映射。因此 normalize_obs 的默认值为 True；如需关闭，请在
    config 中显式设置 normalize_obs=false。

    normalize_reward 默认 False：on-policy（PPO）开启通常有益，但 off-policy
    （SAC/TD3/DDPG）的 replay buffer 反归一化复杂，需手动评估收益。
    """
    contract = get_vec_normalize_contract(config, gamma)
    normalize_obs = contract["normalize_obs"]
    normalize_reward = contract["normalize_reward"]
    print(f"[VecNormalize] normalize_obs={normalize_obs}, " f"normalize_reward={normalize_reward}")
    if not (normalize_obs or normalize_reward):
        return train_env, eval_env

    clip_obs = contract["clip_obs"]
    clip_reward = contract["clip_reward"]
    if pretrained_vecnormalize_path is not None:
        print(f"[VecNormalize] loading pretrained stats: {pretrained_vecnormalize_path}")
        train_env = VecNormalize.load(str(pretrained_vecnormalize_path), train_env)
        train_env.training = True
        train_env.norm_obs = normalize_obs
        train_env.norm_reward = normalize_reward
        train_env.clip_obs = clip_obs
        train_env.clip_reward = clip_reward
        train_env.gamma = gamma

        eval_env = VecNormalize.load(str(pretrained_vecnormalize_path), eval_env)
        eval_env.training = False
        eval_env.norm_obs = normalize_obs
        eval_env.norm_reward = False
        eval_env.clip_obs = clip_obs
        eval_env.gamma = gamma
        return train_env, eval_env

    train_env = VecNormalize(
        train_env,
        norm_obs=normalize_obs,
        norm_reward=normalize_reward,
        clip_obs=clip_obs,
        clip_reward=clip_reward,
        gamma=gamma,
    )
    eval_env = VecNormalize(
        eval_env,
        norm_obs=normalize_obs,
        norm_reward=False,
        clip_obs=clip_obs,
        gamma=gamma,
        training=False,
    )
    return train_env, eval_env


class SaveVecNormalizeCallback(BaseCallback):
    """在 EvalCallback 找到新 best_model 时，同步保存当时的 VecNormalize 统计。

    作为 ``EvalCallback(callback_on_new_best=...)`` 使用：每次刷新 best_model 时，
    把 *当前训练步* 的 ``obs_rms`` / ``ret_rms`` 落盘，确保 ``vec_normalize.pkl``
    与 ``best_model.zip`` 的归一化统计时点严格一致（否则 best_model 配的是训练
    结束时的统计，离线评估会有偏差）。
    """

    def __init__(self, save_path: str, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = save_path

    def _on_step(self) -> bool:
        vec_env = self.model.get_vec_normalize_env()
        if vec_env is not None:
            vec_env.save(self.save_path)
            if self.verbose:
                print(f"  [VecNormalize] 已随 best_model 保存统计: {self.save_path}")
        return True


# ==============================================================================
# 配置加载
# ==============================================================================


def load_config(config_path: str) -> Dict[str, Any]:
    """Load training configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config or {}


def json_safe(value: Any) -> Any:
    """Convert common scientific Python values into JSON/YAML-safe data."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def write_yaml(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(json_safe(data), f, sort_keys=False, allow_unicode=True)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_safe(data), f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: Optional[Path]) -> Optional[str]:
    if path is None or not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def find_env_preset_path(scenario: str) -> Optional[Path]:
    for suffix in (".yaml", ".yml"):
        candidate = CONFIG_DIR / f"{scenario}{suffix}"
        if candidate.exists():
            return candidate
    return None


def build_training_command(
    scenario: str,
    algo: str,
    total_timesteps: int,
    n_envs: int,
    seed: int,
    config_path: Optional[str],
    pretrained_model: Optional[str],
    pretrained_vecnormalize: Optional[str],
    pretrained_lr: Optional[float],
    progress_bar: bool,
) -> str:
    cmd = [
        "python",
        "algorithms/baseline/drl/train.py",
        "--scenario",
        scenario,
        "--algo",
        algo,
        "--timesteps",
        str(total_timesteps),
        "--n-envs",
        str(n_envs),
        "--seed",
        str(seed),
    ]
    if config_path:
        cmd.extend(["--config", config_path])
    if pretrained_model:
        cmd.extend(["--pretrained", pretrained_model])
    if pretrained_vecnormalize:
        cmd.extend(["--pretrained-vecnormalize", pretrained_vecnormalize])
    if pretrained_lr is not None:
        cmd.extend(["--pretrained-lr", str(pretrained_lr)])
    if progress_bar:
        cmd.append("--progress-bar")
    return shlex.join(cmd)


def resolve_pretrained_vecnormalize_path(
    pretrained_model: Optional[str],
    pretrained_vecnormalize: Optional[str],
    *,
    vec_enabled: bool,
) -> Optional[Path]:
    """Resolve the VecNormalize snapshot that must travel with a pretrained model."""
    if not pretrained_model:
        return None

    model_path = Path(pretrained_model)
    if not model_path.exists():
        raise FileNotFoundError(f"Pretrained model does not exist: {model_path}")

    if not vec_enabled:
        return None

    stats_path = (
        Path(pretrained_vecnormalize)
        if pretrained_vecnormalize
        else model_path.parent / "vec_normalize.pkl"
    )
    if not stats_path.exists():
        raise FileNotFoundError(
            "VecNormalize stats are required with --pretrained when normalize_obs/"
            f"normalize_reward is enabled. Missing: {stats_path}. Use "
            "--pretrained-vecnormalize to point at the matching stats file."
        )
    return stats_path


def infer_run_mode(total_timesteps: int) -> str:
    if total_timesteps <= 10_000:
        return "daily_smoke"
    if total_timesteps <= 100_000:
        return "pilot"
    return "formal_candidate"


def render_training_contract(
    run_id: str,
    scenario: str,
    algo: str,
    total_timesteps: int,
    n_envs: int,
    seed: int,
    vec_contract: Dict[str, Any],
) -> str:
    return f"""# Training Contract

- run_id: `{run_id}`
- scenario: `{scenario}`
- algorithm: `{algo}`
- total_timesteps: `{total_timesteps}`
- n_envs: `{n_envs}`
- seed: `{seed}`

## DRL Gate Checks

- VecNormalize enabled: `{vec_contract["enabled"]}`
- normalize_obs: `{vec_contract["normalize_obs"]}`
- normalize_reward(train): `{vec_contract["train_norm_reward"]}`
- normalize_reward(eval): `{vec_contract["eval_norm_reward"]}`
- best model stats: `vec_normalize.pkl` must match `best_model.zip`
- final model stats: `vec_normalize_final.pkl` must match `final_model.zip`
- success source: evaluation must record the exact `info` field used for success
- multi seed: one seed is observation only; formal conclusion needs seed aggregation
"""


def render_run_note(
    run_id: str,
    scenario: str,
    algo: str,
    status: str,
    output_dir: Path,
    total_timesteps: Optional[int] = None,
    n_envs: Optional[int] = None,
    seed: Optional[int] = None,
    best_model_path: Optional[Path] = None,
    final_model_path: Optional[Path] = None,
    vecnormalize_summary: Optional[Dict[str, Any]] = None,
) -> str:
    lines = [
        "# Run Note",
        "",
        f"- run_id: `{run_id}`",
        f"- status: `{status}`",
        f"- scenario: `{scenario}`",
        f"- algorithm: `{algo}`",
        f"- output_dir: `{output_dir}`",
    ]
    if total_timesteps is not None:
        lines.append(f"- total_timesteps: `{total_timesteps}`")
    if n_envs is not None:
        lines.append(f"- n_envs: `{n_envs}`")
    if seed is not None:
        lines.append(f"- seed: `{seed}`")
    lines.append("- command: 见 `commands.sh`")
    if best_model_path:
        lines.append(f"- best_model: `{best_model_path}`")
    if final_model_path:
        lines.append(f"- final_model: `{final_model_path}`")
    if vecnormalize_summary:
        lines.extend(
            [
                "",
                "## VecNormalize Gate",
                "",
                f"- enabled: `{vecnormalize_summary.get('enabled')}`",
                f"- best_stats_exists: `{vecnormalize_summary.get('best_stats_exists')}`",
                f"- final_stats_exists: `{vecnormalize_summary.get('final_stats_exists')}`",
                f"- best_stats_aligned: `{vecnormalize_summary.get('best_stats_aligned')}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Next",
            "",
            "- Run evaluate.py to produce episode evidence, success source, and evaluation summary.",
            "- Do not draw formal conclusions from a single seed.",
        ]
    )
    return "\n".join(lines) + "\n"


def initialize_run_artifacts(
    result_dir: Path,
    output_dir: Path,
    scenario: str,
    algo: str,
    algo_kwargs: Dict[str, Any],
    total_timesteps: int,
    n_envs: int,
    seed: int,
    config: Optional[Dict[str, Any]],
    config_path: Optional[str],
    pretrained_model: Optional[str],
    pretrained_vecnormalize: Optional[str],
    pretrained_lr: Optional[float],
    progress_bar: bool,
    vec_contract: Dict[str, Any],
    env_validation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Create the current run layout and initial gate artifacts."""
    run_id = output_dir.name
    created_at = now_iso()
    result_dir.mkdir(parents=True, exist_ok=True)
    for subdir in (
        "config",
        "remote_runs",
        "evaluations",
        "metrics",
        "reports",
        "audit",
        "claims",
    ):
        (result_dir / subdir).mkdir(parents=True, exist_ok=True)

    command = build_training_command(
        scenario,
        algo,
        total_timesteps,
        n_envs,
        seed,
        config_path,
        pretrained_model,
        pretrained_vecnormalize,
        pretrained_lr,
        progress_bar,
    )
    run_mode = infer_run_mode(total_timesteps)
    env_preset_path = find_env_preset_path(scenario)
    config_path_obj = Path(config_path) if config_path else None

    algorithm_snapshot = {
        "source_config_path": str(config_path_obj) if config_path_obj else None,
        "raw_config": config or {},
        "effective": {
            "scenario": scenario,
            "algorithm": algo,
            "algo_kwargs": algo_kwargs,
            "total_timesteps": total_timesteps,
            "n_envs": n_envs,
            "seed": seed,
            "pretrained_model": pretrained_model,
            "pretrained_vecnormalize": pretrained_vecnormalize,
            "pretrained_lr": pretrained_lr,
            "progress_bar": progress_bar,
            "vec_normalize": vec_contract,
        },
    }
    algorithm_snapshot_path = result_dir / "config" / "algorithm.yaml"
    write_yaml(algorithm_snapshot_path, algorithm_snapshot)

    try:
        env_preset_snapshot = {
            "source_path": str(env_preset_path) if env_preset_path else None,
            "raw_config": load_env_config(scenario),
        }
    except Exception as exc:
        env_preset_snapshot = {
            "source_path": str(env_preset_path) if env_preset_path else None,
            "error": str(exc),
        }
    env_preset_snapshot_path = result_dir / "config" / "env_preset.yaml"
    write_yaml(env_preset_snapshot_path, env_preset_snapshot)

    try:
        resolved_env_snapshot = compose_config(scenario)
    except Exception as exc:
        resolved_env_snapshot = {"error": str(exc), "scenario": scenario}
    resolved_env_path = result_dir / "config" / "resolved_env.yaml"
    write_yaml(resolved_env_path, resolved_env_snapshot)

    cli_overrides = {
        "scenario": scenario,
        "algorithm": algo,
        "total_timesteps": total_timesteps,
        "n_envs": n_envs,
        "seed": seed,
        "pretrained_model": pretrained_model,
        "pretrained_vecnormalize": pretrained_vecnormalize,
        "pretrained_lr": pretrained_lr,
        "progress_bar": progress_bar,
    }
    cli_overrides_path = result_dir / "config" / "cli_overrides.yaml"
    write_yaml(cli_overrides_path, cli_overrides)

    source_rows = [
        ("algorithm_snapshot", algorithm_snapshot_path),
        ("env_preset_snapshot", env_preset_snapshot_path),
        ("resolved_env_snapshot", resolved_env_path),
        ("cli_overrides", cli_overrides_path),
        ("source_algorithm_config", config_path_obj),
        ("source_env_preset", env_preset_path),
        ("output_config", output_dir / "config.yaml"),
    ]
    source_lines = [
        "# Config Sources",
        "",
        "| name | path | sha256 |",
        "| --- | --- | --- |",
    ]
    for name, path in source_rows:
        source_lines.append(
            f"| {name} | `{path if path else 'n/a'}` | `{sha256_file(path) or 'n/a'}` |"
        )
    write_text(result_dir / "config" / "config_sources.md", "\n".join(source_lines) + "\n")

    run_context = {
        "run_id": run_id,
        "mode": run_mode,
        "status": "running",
        "created_at": created_at,
        "updated_at": created_at,
        "method": "baseline",
        "scenario": scenario,
        "algorithm": algo,
        "total_timesteps": total_timesteps,
        "n_envs": n_envs,
        "seeds": [seed],
        "seed_policy": {
            "current_seed": seed,
            "single_seed_is_observation_only": True,
            "formal_min_seed_count": 3,
            "recommended_seed_set": [seed, seed + 1, seed + 2],
        },
        "paths": {
            "output_dir": str(output_dir),
            "result_dir": str(result_dir),
        },
        "vec_normalize": vec_contract,
        "success_contract": {
            "source": "environment info",
            "evaluation_must_record_source": True,
            "allowed_sources": [
                "termination.success",
                "episode_summary.success",
                "episode.success",
            ],
        },
    }
    write_json(result_dir / "RUN_CONTEXT.json", run_context)

    method_context = {
        "method": "baseline",
        "algorithm": algo,
        "algo_kwargs": algo_kwargs,
        "library": "stable-baselines3",
        "vec_env": "SubprocVecEnv" if n_envs > 1 else "DummyVecEnv",
        "monitor_wrapper": True,
        "tensorboard_log": str(output_dir / "logs"),
    }
    write_json(result_dir / "METHOD_CONTEXT.json", method_context)

    env_dependencies = {
        "scenario": scenario,
        "env_validation_id": env_validation_id or "unverified",
        "validation_verdict": "unverified_by_train_script",
        "env_preset_path": str(env_preset_path) if env_preset_path else None,
        "resolved_env_snapshot": str(resolved_env_path),
        "config_hashes": {
            "env_preset": sha256_file(env_preset_path),
            "env_preset_snapshot": sha256_file(env_preset_snapshot_path),
            "resolved_env_snapshot": sha256_file(resolved_env_path),
            "algorithm_snapshot": sha256_file(algorithm_snapshot_path),
            "cli_overrides": sha256_file(cli_overrides_path),
        },
        "success_info_sources": [
            "termination.success",
            "episode_summary.success",
            "episode.success",
        ],
        "note": "Run random rollout and short smoke after reward/termination/observation changes.",
    }
    write_json(result_dir / "ENV_DEPENDENCIES.json", env_dependencies)

    write_text(
        result_dir / "TRAINING_CONTRACT.md",
        render_training_contract(
            run_id, scenario, algo, total_timesteps, n_envs, seed, vec_contract
        ),
    )
    write_text(
        result_dir / "commands.sh",
        f"#!/usr/bin/env bash\nset -euo pipefail\n\n{command}\n",
    )

    metrics = {
        "run_id": run_id,
        "status": "running",
        "scenario": scenario,
        "algorithm": algo,
        "total_timesteps": total_timesteps,
        "n_envs": n_envs,
        "seeds": [seed],
        "single_seed_is_observation_only": True,
        "vec_normalize": vec_contract,
        "output_dir": str(output_dir),
        "result_dir": str(result_dir),
    }
    write_json(result_dir / "metrics.json", metrics)
    write_json(
        result_dir / "metrics" / "results_summary.json",
        {
            "run_id": run_id,
            "status": "running",
            "evaluations": [],
            "summary": {},
            "vec_normalize": vec_contract,
        },
    )
    write_text(
        result_dir / "reports" / "TRAINING_MONITOR.md",
        f"# Training Monitor\n\n- status: `running`\n- created_at: `{created_at}`\n",
    )
    write_text(
        result_dir / "RUN_NOTE.md",
        render_run_note(
            run_id,
            scenario,
            algo,
            "running",
            output_dir,
            total_timesteps=total_timesteps,
            n_envs=n_envs,
            seed=seed,
        ),
    )

    index = {
        "run_id": run_id,
        "status": "running",
        "created_at": created_at,
        "files": {
            "run_context": "RUN_CONTEXT.json",
            "method_context": "METHOD_CONTEXT.json",
            "env_dependencies": "ENV_DEPENDENCIES.json",
            "training_contract": "TRAINING_CONTRACT.md",
            "metrics": "metrics.json",
            "results_summary": "metrics/results_summary.json",
            "monitor": "reports/TRAINING_MONITOR.md",
            "config_sources": "config/config_sources.md",
        },
    }
    write_json(result_dir / "index.json", index)
    return {
        "run_id": run_id,
        "result_dir": result_dir,
        "run_mode": run_mode,
        "command": command,
        "vec_normalize": vec_contract,
    }


def update_run_artifacts_after_training(
    result_dir: Path,
    output_dir: Path,
    scenario: str,
    algo: str,
    total_timesteps: int,
    n_envs: int,
    seed: int,
    best_model_path: Path,
    final_model_path: Path,
    vec_contract: Dict[str, Any],
    interrupted: bool,
) -> None:
    """Update run artifacts after model files and VecNormalize stats are written."""
    run_id = output_dir.name
    updated_at = now_iso()
    status = "interrupted" if interrupted else "completed"
    best_stats_path = output_dir / "vec_normalize.pkl"
    final_stats_path = output_dir / "vec_normalize_final.pkl"
    vec_enabled = bool(vec_contract.get("enabled"))
    vecnormalize_summary = {
        "enabled": vec_enabled,
        "best_stats_path": str(best_stats_path),
        "final_stats_path": str(final_stats_path),
        "best_stats_exists": best_stats_path.exists(),
        "final_stats_exists": final_stats_path.exists(),
        "best_stats_sha256": sha256_file(best_stats_path),
        "final_stats_sha256": sha256_file(final_stats_path),
        "best_stats_aligned": (not vec_enabled)
        or (best_model_path.exists() and best_stats_path.exists()),
        "final_stats_aligned": (not vec_enabled)
        or (final_model_path.exists() and final_stats_path.exists()),
        "best_model_path": str(best_model_path),
        "final_model_path": str(final_model_path),
        "best_model_sha256": sha256_file(best_model_path),
        "final_model_sha256": sha256_file(final_model_path),
    }

    run_context = read_json(result_dir / "RUN_CONTEXT.json")
    run_context.update(
        {
            "status": status,
            "updated_at": updated_at,
            "model_artifacts": {
                "best_model": str(best_model_path),
                "final_model": str(final_model_path),
                "best_model_sha256": sha256_file(best_model_path),
                "final_model_sha256": sha256_file(final_model_path),
            },
            "vec_normalize_gate": vecnormalize_summary,
        }
    )
    write_json(result_dir / "RUN_CONTEXT.json", run_context)

    metrics = read_json(result_dir / "metrics.json")
    metrics.update(
        {
            "status": status,
            "updated_at": updated_at,
            "best_model": str(best_model_path),
            "final_model": str(final_model_path),
            "vec_normalize_gate": vecnormalize_summary,
        }
    )
    write_json(result_dir / "metrics.json", metrics)
    write_json(
        result_dir / "metrics" / "results_summary.json",
        {
            "run_id": run_id,
            "status": status,
            "scenario": scenario,
            "algorithm": algo,
            "total_timesteps": total_timesteps,
            "n_envs": n_envs,
            "seeds": [seed],
            "evaluations": [],
            "summary": {},
            "vec_normalize_gate": vecnormalize_summary,
        },
    )

    write_text(
        result_dir / "reports" / "TRAINING_MONITOR.md",
        f"""# Training Monitor

- status: `{status}`
- updated_at: `{updated_at}`
- best_model: `{best_model_path}`
- final_model: `{final_model_path}`
- vec_normalize_best_stats_exists: `{vecnormalize_summary["best_stats_exists"]}`
- vec_normalize_best_stats_aligned: `{vecnormalize_summary["best_stats_aligned"]}`
""",
    )
    write_text(
        result_dir / "RUN_NOTE.md",
        render_run_note(
            run_id,
            scenario,
            algo,
            status,
            output_dir,
            total_timesteps=total_timesteps,
            n_envs=n_envs,
            seed=seed,
            best_model_path=best_model_path,
            final_model_path=final_model_path,
            vecnormalize_summary=vecnormalize_summary,
        ),
    )

    index = read_json(result_dir / "index.json")
    index.update(
        {
            "status": status,
            "updated_at": updated_at,
            "model_artifacts": {
                "best_model": str(best_model_path),
                "final_model": str(final_model_path),
            },
        }
    )
    write_json(result_dir / "index.json", index)


def get_algo_kwargs(algo: str, config: Optional[Dict] = None) -> Dict[str, Any]:
    """Get algorithm-specific hyperparameters."""
    if algo == "ppo":
        base_config = DEFAULT_PPO_CONFIG.copy()
    elif algo == "sac":
        base_config = DEFAULT_SAC_CONFIG.copy()
    elif algo == "td3":
        base_config = DEFAULT_TD3_CONFIG.copy()
    elif algo == "ddpg":
        base_config = DEFAULT_DDPG_CONFIG.copy()
    else:
        raise ValueError(f"Unknown algorithm: {algo}")

    # Override with custom config
    if config:
        for key in [
            "learning_rate",
            "batch_size",
            "n_steps",
            "n_epochs",
            "gamma",
            "gae_lambda",
            "clip_range",
            "ent_coef",
            "vf_coef",
            "max_grad_norm",
            "buffer_size",
            "tau",
            "train_freq",
            "gradient_steps",
            "learning_starts",
            "policy_delay",
            "target_policy_noise",
            "target_noise_clip",
        ]:
            if key in config:
                if key in base_config:
                    base_config[key] = config[key]

        if "policy_kwargs" in config:
            base_config["policy_kwargs"] = config["policy_kwargs"]

    return base_config


# ==============================================================================
# 训练函数
# ==============================================================================


def train_single_scenario(
    scenario: str,
    algo: str = "ppo",
    total_timesteps: int = 200_000,
    n_envs: int = 8,
    seed: int = 42,
    pretrained_model: Optional[str] = None,
    pretrained_vecnormalize: Optional[str] = None,
    config: Optional[Dict] = None,
    config_path: Optional[str] = None,
    pretrained_lr: Optional[float] = None,
    env_validation_id: Optional[str] = None,
    verbose: bool = True,
    progress_bar: bool = False,
) -> tuple[str, str]:
    """
    Train on a single scenario.

    Args:
        scenario: Scenario config path
        algo: Algorithm name ('ppo' or 'sac')
        total_timesteps: Total training timesteps
        n_envs: Number of parallel environments
        seed: Random seed
        pretrained_model: Path to pretrained model for transfer learning
        pretrained_vecnormalize: Path to matching VecNormalize stats for transfer learning
        config: Custom hyperparameter config
        config_path: Optional source YAML path for artifact snapshots
        pretrained_lr: Optional learning rate used when loading a pretrained model
        verbose: Print training info
        progress_bar: Enable stable-baselines3 progress bar

    Returns:
        Tuple of (results_dir, best_model_path)
    """
    # Get algorithm kwargs
    algo_kwargs = get_algo_kwargs(algo, config)
    vec_contract = get_vec_normalize_contract(
        config,
        gamma=float(algo_kwargs.get("gamma", 0.99)),
    )

    # Optionally adjust learning rate when continuing from a pretrained model.
    if pretrained_model and pretrained_lr is not None:
        algo_kwargs["learning_rate"] = pretrained_lr

    pretrained_vecnormalize_path = resolve_pretrained_vecnormalize_path(
        pretrained_model,
        pretrained_vecnormalize,
        vec_enabled=bool(vec_contract.get("enabled")),
    )

    # Create results directory with hierarchical structure
    # e.g., docking/benchmarks/sac_terminal_v2
    #       -> output/docking/benchmarks/sac_terminal_v2_ppo_20251226_xxx
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    scenario_path = Path(scenario)
    scenario_base = scenario_path.name  # 最后一级作为基础名称
    scenario_parent = scenario_path.parent  # 父目录路径保持层级结构
    results_dir = OUTPUT_ROOT / scenario_parent / f"{scenario_base}_{algo}_seed{seed}_{timestamp}"
    result_dir = RESULT_ROOT / scenario_parent / results_dir.name
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = results_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    log_dir = results_dir / "logs"
    log_dir.mkdir(exist_ok=True)

    # Save configuration
    with open(results_dir / "config.yaml", "w") as f:
        yaml.dump(
            {
                "scenario": scenario,
                "algo": algo,
                "algo_kwargs": algo_kwargs,
                "total_timesteps": total_timesteps,
                "n_envs": n_envs,
                "seed": seed,
                "pretrained_model": pretrained_model,
                "pretrained_vecnormalize": (
                    str(pretrained_vecnormalize_path) if pretrained_vecnormalize_path else None
                ),
                "vec_normalize": vec_contract,
            },
            f,
            default_flow_style=False,
        )

    initialize_run_artifacts(
        result_dir=result_dir,
        output_dir=results_dir,
        scenario=scenario,
        algo=algo,
        algo_kwargs=algo_kwargs,
        total_timesteps=total_timesteps,
        n_envs=n_envs,
        seed=seed,
        config=config,
        config_path=config_path,
        pretrained_model=pretrained_model,
        pretrained_vecnormalize=(
            str(pretrained_vecnormalize_path) if pretrained_vecnormalize_path else None
        ),
        pretrained_lr=pretrained_lr,
        progress_bar=progress_bar,
        vec_contract=vec_contract,
        env_validation_id=env_validation_id,
    )

    if verbose:
        print("=" * 70)
        print(f"训练场景: {scenario}")
        print("=" * 70)
        print(f"算法: {algo.upper()}")
        print(f"总步数: {total_timesteps:,}")
        print(f"并行环境数: {n_envs}")
        print(f"结果目录: {results_dir}")
        if pretrained_model:
            print(f"🔄 迁移学习: 从 {pretrained_model} 加载")
            print(f"   VecNormalize: {pretrained_vecnormalize_path}")
            print(f"   学习率: {algo_kwargs['learning_rate']}")
        print("=" * 70)

    # Create environments
    train_env = create_vec_env(scenario, n_envs=n_envs, seed=seed)
    eval_env = create_vec_env(scenario, n_envs=1, seed=seed + 1000)
    train_env, eval_env = maybe_wrap_vec_normalize(
        train_env,
        eval_env,
        config,
        gamma=float(algo_kwargs.get("gamma", 0.99)),
        pretrained_vecnormalize_path=pretrained_vecnormalize_path,
    )

    # Create or load model
    algo_class = ALGORITHMS[algo]

    if pretrained_model:
        if verbose:
            print(f"\n🔄 加载预训练模型: {pretrained_model}")
        model = algo_class.load(
            pretrained_model,
            env=train_env,
            tensorboard_log=str(log_dir),
            seed=seed,
            learning_rate=algo_kwargs["learning_rate"],
        )
    else:
        model = algo_class(
            policy="MlpPolicy",
            env=train_env,
            tensorboard_log=str(log_dir),
            seed=seed,
            verbose=1 if verbose else 0,
            **algo_kwargs,
        )

    if verbose:
        print(f"\n模型架构:")
        print(model.policy)
        print()

    # Setup callbacks
    eval_freq = config.get("eval_freq", 10000) if config else 10000
    save_freq = config.get("save_freq", 50000) if config else 50000
    n_eval_episodes = config.get("n_eval_episodes", 5) if config else 5

    # 在刷新 best_model 时同步保存当时的 VecNormalize 统计到 vec_normalize.pkl，
    # 使其与 best_model.zip（evaluate.py 默认评估对象）时点一致。
    save_vecnorm_callback = None
    if isinstance(train_env, VecNormalize):
        save_vecnorm_callback = SaveVecNormalizeCallback(
            str(results_dir / "vec_normalize.pkl"),
            verbose=1 if verbose else 0,
        )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(results_dir),
        log_path=str(log_dir),
        eval_freq=max(eval_freq // n_envs, 1),
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        render=False,
        callback_on_new_best=save_vecnorm_callback,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(save_freq // n_envs, 1),
        save_path=str(checkpoint_dir),
        name_prefix=f"{algo}_checkpoint",
    )

    callbacks = CallbackList([eval_callback, checkpoint_callback])

    # Train
    interrupted = False
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=progress_bar,
        )
    except KeyboardInterrupt:
        interrupted = True
        print("\n⚠️ 训练被用户中断")

    # Save final model
    final_model_base = results_dir / "final_model"
    model.save(str(final_model_base))
    final_model_path = final_model_base.with_suffix(".zip")

    # 归一化统计落盘契约：
    #   - vec_normalize.pkl       ↔ best_model.zip（由 SaveVecNormalizeCallback 在
    #                               找到新 best 时写入，时点与 best_model 一致）
    #   - vec_normalize_final.pkl ↔ final_model.zip（训练结束时的最终统计）
    # 若整个训练没有产出 best_model（eval 从未触发/未刷新），best_model_path 会
    # 回退到 final_model，此时把最终统计也写到 vec_normalize.pkl，保证 evaluate.py
    # 默认加载到的统计与被评估的模型一致。
    vec_normalize_path = results_dir / "vec_normalize.pkl"
    if isinstance(train_env, VecNormalize):
        train_env.save(str(results_dir / "vec_normalize_final.pkl"))

    # Determine best model path
    best_model_path = results_dir / "best_model.zip"
    if not best_model_path.exists():
        best_model_path = final_model_path
        if isinstance(train_env, VecNormalize):
            train_env.save(str(vec_normalize_path))

    update_run_artifacts_after_training(
        result_dir=result_dir,
        output_dir=results_dir,
        scenario=scenario,
        algo=algo,
        total_timesteps=total_timesteps,
        n_envs=n_envs,
        seed=seed,
        best_model_path=best_model_path,
        final_model_path=final_model_path,
        vec_contract=vec_contract,
        interrupted=interrupted,
    )

    # Cleanup
    train_env.close()
    eval_env.close()

    if verbose:
        print("\n" + "=" * 70)
        print("训练完成!")
        print(f"最佳模型: {results_dir}/best_model.zip")
        print(f"检查点: {checkpoint_dir}")
        print(f"日志: {log_dir}")
        print("=" * 70)

        # 输出后续命令
        print("\n📋 后续操作命令（可直接复制执行）:")
        print("-" * 70)

        # TensorBoard 命令
        print(f"\n# 查看训练曲线")
        print(f"tensorboard --logdir {log_dir}")

        # 评估命令
        eval_run_dir = result_dir
        eval_media_dir = result_dir / "evaluations" / "media"
        print(f"\n# 评估模型（5个episode，保存图片）")
        print(f"python algorithms/baseline/drl/evaluate.py \\")
        print(f"    --model {results_dir}/best_model.zip \\")
        print(f"    --scenario {scenario} \\")
        print(f"    --n-episodes 5 \\")
        print(f"    --save-plots \\")
        print(f"    --run-dir {eval_run_dir} \\")
        print(f"    --media-dir {eval_media_dir}")

        # 实时渲染评估命令
        print(f"\n# 评估模型（实时渲染）")
        print(f"python algorithms/baseline/drl/evaluate.py \\")
        print(f"    --model {results_dir}/best_model.zip \\")
        print(f"    --scenario {scenario} \\")
        print(f"    --n-episodes 3 \\")
        print(f"    --render pyvista")

        print("-" * 70)

    return str(results_dir), str(best_model_path)


def train_scenario_group(
    scenario_group: str,
    algo: str = "ppo",
    total_timesteps: int = 200_000,
    n_envs: int = 8,
    seed: int = 42,
    config: Optional[Dict] = None,
    config_path: Optional[str] = None,
    use_recommended_timesteps: bool = False,
    continue_on_error: bool = False,
    progress_bar: bool = False,
) -> Dict[str, Dict]:
    """
    Train on a group of scenarios.

    Args:
        scenario_group: Name of scenario group
        algo: Algorithm name
        total_timesteps: Default timesteps per scenario
        n_envs: Number of parallel environments
        seed: Random seed
        config: Custom hyperparameter config
        config_path: Optional source YAML path for artifact snapshots
        use_recommended_timesteps: Use recommended timesteps for each scenario
        continue_on_error: Continue to next scenario if one fails
        progress_bar: Enable stable-baselines3 progress bar

    Returns:
        Dictionary of results for each scenario
    """
    if scenario_group not in SCENARIO_GROUPS:
        print(f"错误: 未知的场景组 '{scenario_group}'")
        print(f"可用的场景组: {list(SCENARIO_GROUPS.keys())}")
        return {}

    scenarios = SCENARIO_GROUPS[scenario_group]

    print(f"\n{'='*70}")
    print(f"批量训练场景组: {scenario_group}")
    print(f"包含 {len(scenarios)} 个场景")
    if use_recommended_timesteps:
        print(f"📊 使用推荐训练步数")
    print(f"{'='*70}\n")

    results = {}

    for i, scenario in enumerate(scenarios, 1):
        print(f"\n\n{'#'*70}")
        print(f"# 场景 {i}/{len(scenarios)}: {scenario}")
        print(f"{'#'*70}\n")

        # Determine timesteps
        if use_recommended_timesteps and scenario in SCENARIO_TIMESTEPS:
            scenario_timesteps = SCENARIO_TIMESTEPS[scenario]
        else:
            scenario_timesteps = total_timesteps

        try:
            result_dir, best_model = train_single_scenario(
                scenario=scenario,
                algo=algo,
                total_timesteps=scenario_timesteps,
                n_envs=n_envs,
                seed=seed,
                config=config,
                config_path=config_path,
                progress_bar=progress_bar,
            )
            results[scenario] = {
                "status": "success",
                "dir": result_dir,
                "model": best_model,
                "timesteps": scenario_timesteps,
            }

        except Exception as e:
            print(f"\n❌ 场景 {scenario} 训练失败: {e}")
            import traceback

            traceback.print_exc()
            results[scenario] = {"status": "failed", "error": str(e)}
            if not continue_on_error:
                break

    # Print summary
    print(f"\n\n{'='*70}")
    print("训练总结")
    print(f"{'='*70}")
    for scenario, result in results.items():
        status = "✅" if result["status"] == "success" else "❌"
        print(f"{status} {scenario}: {result['status']}")
        if result["status"] == "success":
            print(f"   📁 模型: {result.get('model', 'N/A')}")
            print(f"   📊 步数: {result.get('timesteps', 'N/A'):,}")

    # 输出评估命令
    print(f"\n📋 评估命令（可直接复制执行）:")
    print("-" * 70)

    for scenario, result in results.items():
        if result["status"] == "success":
            model_path = result.get("model", "N/A")
            scenario_path = Path(scenario)
            eval_run_dir = RESULT_ROOT / scenario_path.parent / Path(model_path).parent.name
            eval_media_dir = eval_run_dir / "evaluations" / "media"
            print(f"\n# 评估 {scenario}")
            print(f"python algorithms/baseline/drl/evaluate.py \\")
            print(f"    --model {model_path} \\")
            print(f"    --scenario {scenario} \\")
            print(f"    --n-episodes 5 --save-plots \\")
            print(f"    --run-dir {eval_run_dir} \\")
            print(f"    --media-dir {eval_media_dir}")

    print("-" * 70)
    print(f"{'='*70}\n")

    return results


# ==============================================================================
# 主函数
# ==============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="统一的 DRL 训练脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 训练单个场景
  python algorithms/baseline/drl/train.py --scenario terrain_following/default

  # 训练场景组
  python algorithms/baseline/drl/train.py --scenario-group core

  # 从预训练模型继续训练
  python algorithms/baseline/drl/train.py --scenario docking/benchmarks/sac_terminal_v2 \\
      --pretrained results/.../best_model.zip

可用场景组:
  core              - 当前保留的核心任务预设
  docking           - Docking SAC smoke / terminal benchmark 预设
  terrain_following - Terrain-following v2 main benchmark 预设
        """,
    )

    # 场景参数
    parser.add_argument(
        "--scenario", type=str, help="单个场景配置路径 (e.g., terrain_following/default)"
    )
    parser.add_argument(
        "--scenario-group", type=str, choices=list(SCENARIO_GROUPS.keys()), help="场景组名称"
    )

    # 算法参数
    parser.add_argument(
        "--algo",
        type=str,
        default=None,
        choices=list(ALGORITHMS.keys()),
        help="强化学习算法 (默认: ppo；config 中 algorithm 字段也可指定)",
    )
    parser.add_argument(
        "--config",
        type=str,
        help="配置文件路径 (YAML)。可自包含 scenario/algorithm/total_timesteps/"
        "n_envs/seed 及超参；CLI 显式参数优先级更高",
    )

    # 训练参数（默认 None，便于区分“用户未传”与“用 config / 内置默认”）
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="每个场景的总训练步数 (默认: config.total_timesteps 或 200000)",
    )
    parser.add_argument(
        "--n-envs", type=int, default=None, help="并行环境数量 (默认: config.n_envs 或 32)"
    )
    parser.add_argument("--seed", type=int, default=None, help="随机种子 (默认: config.seed 或 42)")
    parser.add_argument(
        "--env-validation-id",
        type=str,
        default=None,
        help="env-validation skill 产出的环境验证 id;缺省写占位 'unverified'，正式档需真实 id",
    )

    # 场景步数参数
    parser.add_argument(
        "--use-recommended-timesteps", action="store_true", help="使用每个场景的推荐训练步数"
    )

    # 迁移学习参数
    parser.add_argument("--pretrained", type=str, help="预训练模型路径")
    parser.add_argument(
        "--pretrained-vecnormalize",
        type=str,
        default=None,
        help="与 --pretrained 模型匹配的 VecNormalize 统计路径；默认使用模型同目录 vec_normalize.pkl",
    )
    parser.add_argument(
        "--pretrained-lr", type=float, default=None, help="从预训练模型继续训练时使用的学习率"
    )

    # 其他参数
    parser.add_argument(
        "--continue-on-error", action="store_true", help="批量训练时，遇到错误继续下一个场景"
    )
    parser.add_argument(
        "--progress-bar",
        action="store_true",
        help="启用 stable-baselines3 进度条（远程 tmux 中默认关闭）",
    )
    parser.add_argument("--list-scenarios", action="store_true", help="列出所有可用场景组")

    args = parser.parse_args()

    # List scenarios
    if args.list_scenarios:
        print("\n可用的场景组:")
        print("=" * 70)
        for group, scenarios in SCENARIO_GROUPS.items():
            print(f"\n{group}:")
            for s in scenarios:
                timesteps = SCENARIO_TIMESTEPS.get(s, args.timesteps or 200_000)
                print(f"    - {s} ({timesteps:,} 步)")
        print()
        return

    # Load config if provided
    config = None
    if args.config:
        config = load_config(args.config)

    # 解析有效参数：CLI 显式值 > config 字段 > 内置默认。
    cfg = config or {}
    scenario = args.scenario or cfg.get("scenario")
    algo = (args.algo or cfg.get("algorithm") or "ppo").lower()
    total_timesteps = (
        args.timesteps if args.timesteps is not None else int(cfg.get("total_timesteps", 200_000))
    )
    n_envs = args.n_envs if args.n_envs is not None else int(cfg.get("n_envs", 32))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))

    # Validate arguments
    if not scenario and not args.scenario_group:
        parser.print_help()
        print("\n错误: 必须指定 --scenario / --scenario-group，或在 --config 中提供 scenario")
        sys.exit(1)
    if algo not in ALGORITHMS:
        print(f"\n错误: 未知算法 '{algo}'，可选: {list(ALGORITHMS.keys())}")
        sys.exit(1)

    # Train
    if args.scenario_group:
        train_scenario_group(
            scenario_group=args.scenario_group,
            algo=algo,
            total_timesteps=total_timesteps,
            n_envs=n_envs,
            seed=seed,
            config=config,
            config_path=args.config,
            use_recommended_timesteps=args.use_recommended_timesteps,
            continue_on_error=args.continue_on_error,
            progress_bar=args.progress_bar,
        )
    else:
        train_single_scenario(
            scenario=scenario,
            algo=algo,
            total_timesteps=total_timesteps,
            n_envs=n_envs,
            seed=seed,
            pretrained_model=args.pretrained,
            pretrained_vecnormalize=args.pretrained_vecnormalize,
            config=config,
            config_path=args.config,
            pretrained_lr=args.pretrained_lr,
            progress_bar=args.progress_bar,
            env_validation_id=args.env_validation_id,
        )


if __name__ == "__main__":
    main()
