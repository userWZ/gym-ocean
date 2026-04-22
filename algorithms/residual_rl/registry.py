"""Shared registry for Residual RL experiments.

This module is the single source of truth for the active Residual RL
research matrix.  Docking configs may remain in the repository as parked
assets, but the default paper experiments intentionally exclude Docking
until its baseline controller is strong enough.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from gym_ocean.envs import (
    HoverEnv,
    PathFollowingEnv,
    TerrainFollowingEnv,
    TrajectoryTrackingEnv,
)


ALGO_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = ALGO_DIR / "output"
RESULT_ROOT = ALGO_DIR / "result"

DEFAULT_SEEDS = (42, 43, 44)
DEFAULT_EVAL_EPISODES = 50
QUICK_EVAL_EPISODES = 10

DIFFICULTIES = ("calm", "moderate", "rough")
METHODS = ("pid", "ppo", "res_ppo", "ar_ppo")
METHOD_LABELS = {
    "pid": "PID",
    "ppo": "PPO",
    "res_ppo": "Res-PPO",
    "ar_ppo": "AR-PPO",
    "res_ppo_bc": "Res-PPO-BC",
}
METHOD_DIRS = {
    "PID": "pid",
    "PPO": "ppo",
    "Res-PPO": "res_ppo",
    "AR-PPO": "ar_ppo",
    "Res-PPO-BC": "res_ppo_bc",
}


@dataclass(frozen=True)
class TaskSpec:
    name: str
    label: str
    env_cls: type
    baseline: str
    configs: Dict[str, str]
    timesteps: Dict[str, int]
    quick_timesteps: Dict[str, int]
    stress_difficulties: Sequence[str] = ()

    @property
    def difficulties(self) -> Sequence[str]:
        return tuple(self.configs.keys())


TASKS: Dict[str, TaskSpec] = {
    "path_following": TaskSpec(
        name="path_following",
        label="Path Following",
        env_cls=PathFollowingEnv,
        baseline="pid",
        configs={
            "calm": "residual_rl/pf_calm",
            "moderate": "residual_rl/pf_moderate",
            "rough": "residual_rl/pf_rough",
        },
        timesteps={"calm": 500_000, "moderate": 500_000, "rough": 1_000_000},
        quick_timesteps={"calm": 50_000, "moderate": 50_000, "rough": 100_000},
    ),
    "hover": TaskSpec(
        name="hover",
        label="Hover",
        env_cls=HoverEnv,
        baseline="hover_pid",
        configs={
            "calm": "residual_rl/hover_calm",
            "moderate": "residual_rl/hover_moderate",
            "rough": "residual_rl/hover_strong",
        },
        timesteps={"calm": 500_000, "moderate": 1_000_000, "rough": 1_000_000},
        quick_timesteps={"calm": 50_000, "moderate": 50_000, "rough": 100_000},
    ),
    "trajectory_tracking": TaskSpec(
        name="trajectory_tracking",
        label="Trajectory Tracking",
        env_cls=TrajectoryTrackingEnv,
        baseline="trajectory_tracking",
        configs={
            "calm": "residual_rl/tt_calm",
            "moderate": "residual_rl/tt_moderate",
            "rough": "residual_rl/tt_rough",
        },
        timesteps={"calm": 500_000, "moderate": 500_000, "rough": 1_000_000},
        quick_timesteps={"calm": 50_000, "moderate": 50_000, "rough": 100_000},
    ),
    "terrain_following": TaskSpec(
        name="terrain_following",
        label="Terrain Following",
        env_cls=TerrainFollowingEnv,
        baseline="los_pid",
        configs={
            "calm": "residual_rl/tf_calm",
            "moderate": "residual_rl/tf_moderate",
            "rough": "residual_rl/tf_rough",
        },
        timesteps={"calm": 1_000_000, "moderate": 1_000_000, "rough": 1_500_000},
        quick_timesteps={"calm": 50_000, "moderate": 50_000, "rough": 100_000},
        stress_difficulties=("rough",),
    ),
}


def task_names() -> List[str]:
    return list(TASKS.keys())


def get_task(task: str) -> TaskSpec:
    if task not in TASKS:
        raise ValueError(f"Unknown residual RL task '{task}'. Available: {task_names()}")
    return TASKS[task]


def get_config(task: str, difficulty: str) -> str:
    spec = get_task(task)
    if difficulty not in spec.configs:
        raise ValueError(
            f"Task '{task}' has no difficulty '{difficulty}'. "
            f"Available: {list(spec.configs.keys())}"
        )
    return spec.configs[difficulty]


def get_timesteps(task: str, difficulty: str, quick: bool = False) -> int:
    spec = get_task(task)
    table = spec.quick_timesteps if quick else spec.timesteps
    return table[difficulty]


def normalize_tasks(tasks: Sequence[str] | None) -> List[str]:
    return list(tasks) if tasks else task_names()


def normalize_difficulties(task: str, difficulties: Sequence[str] | None) -> List[str]:
    spec = get_task(task)
    if difficulties is None:
        return list(spec.difficulties)
    return [d for d in difficulties if d in spec.configs]


def normalize_methods(methods: Sequence[str] | None) -> List[str]:
    return list(methods) if methods else list(METHODS)


def iter_experiment_grid(
    tasks: Sequence[str] | None = None,
    difficulties: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
) -> Iterable[tuple[str, str, str]]:
    for task in normalize_tasks(tasks):
        for difficulty in normalize_difficulties(task, difficulties):
            for method in normalize_methods(methods):
                yield task, difficulty, method
