#!/usr/bin/env python3
"""WaypointNavigation 环境有效性验证脚本。"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np

import gym_ocean
from gym_ocean.config import Config
from gym_ocean.envs.wrappers.safe_rl_wrapper import SafeRLWrapper


def validate() -> dict:
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "checks": {},
    }

    env = gym_ocean.make("waypoint_navigation/default")
    obs, info = env.reset(seed=42)
    obs2, reward, terminated, truncated, info2 = env.step(env.action_space.sample())
    report["checks"]["factory_make"] = {
        "ok": True,
        "obs_shape": list(obs.shape),
        "action_shape": list(env.action_space.shape),
        "contains_reset_obs": bool(env.observation_space.contains(obs)),
        "contains_step_obs": bool(env.observation_space.contains(obs2)),
        "step_reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "obs_min": float(np.min(obs2)),
        "obs_max": float(np.max(obs2)),
    }
    env.close()

    env = gym.make("Ocean-WaypointNavigation-v0")
    obs, info = env.reset(seed=42)
    obs2, reward, terminated, truncated, info2 = env.step(env.action_space.sample())
    report["checks"]["gym_registration"] = {
        "ok": True,
        "contains_reset_obs": bool(env.observation_space.contains(obs)),
        "contains_step_obs": bool(env.observation_space.contains(obs2)),
        "obs_min": float(np.min(obs2)),
        "obs_max": float(np.max(obs2)),
    }
    env.close()

    cfg = Config.from_yaml("waypoint_navigation/safe_rl/low_clearance")
    base_env = gym_ocean.make(cfg)
    safe_env = SafeRLWrapper(base_env, cost_limit=10.0, auto_detect_limits=True)
    obs, info = safe_env.reset(seed=42)
    obs2, reward, terminated, truncated, info2 = safe_env.step(safe_env.action_space.sample())
    report["checks"]["safe_wrapper"] = {
        "ok": True,
        "contains_step_obs": bool(safe_env.observation_space.contains(obs2)),
        "has_cost": "cost" in info2,
        "cost": float(info2.get("cost", 0.0)),
    }
    safe_env.close()

    report["all_passed"] = all(item.get("ok", False) for item in report["checks"].values())
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate waypoint navigation environment")
    parser.add_argument(
        "--output",
        type=str,
        default="safe_rl/results/validation_20260302/waypoint_environment_validation.json",
        help="验证结果输出路径",
    )
    args = parser.parse_args()

    report = validate()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
