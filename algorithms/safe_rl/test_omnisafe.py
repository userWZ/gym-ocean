#!/usr/bin/env python3
"""Quick OmniSafe integration smoke checks."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch


def _require_omnisafe() -> bool:
    try:
        import omnisafe  # noqa: F401
        return True
    except ModuleNotFoundError:
        print("OmniSafe is not installed; skipping OmniSafe smoke checks.")
        return False


def test_cmdp_wrapper() -> bool:
    print("=" * 70)
    print("Test 1: GymOceanCMDP wrapper")
    print("=" * 70)

    from gym_ocean.envs.wrappers import GymOceanCMDP

    env = GymOceanCMDP(
        env_id='GymOcean-terrain_following/safe_rl/stage4_obstacles',
        device='cpu',
        cost_limit=25.0,
    )
    obs, info = env.reset(seed=42)
    assert isinstance(obs, torch.Tensor)

    action = torch.as_tensor(env.action_space.sample(), dtype=torch.float32)
    obs, reward, cost, terminated, truncated, info = env.step(action)
    assert isinstance(cost, torch.Tensor)
    cost_terms = info.get('cost_terms', {})
    assert float(cost.item()) == float(cost_terms.get('total', cost.item()))
    assert 'normalized_components' in cost_terms
    assert 'hard_violation' in cost_terms

    env.close()
    print("  OK: CMDP wrapper returns (obs, reward, cost, terminated, truncated, info)")
    return True


def test_direct_wrapper_cost_contract() -> bool:
    print("=" * 70)
    print("Test 2: OmniSafeWrapper cost_terms contract")
    print("=" * 70)

    from gym_ocean.config import Config
    from gym_ocean.envs import PathFollowingEnv
    from gym_ocean.envs.wrappers import OmniSafeWrapper

    config = Config.from_yaml('path_following/safe_rl/constrained_navigation')
    env = OmniSafeWrapper(PathFollowingEnv(env_config=config), cost_limit=25.0)
    obs, info = env.reset(seed=123)
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    obs, reward, cost, terminated, truncated, info = env.step(action)
    assert isinstance(cost, float)
    assert info['cost'] == info['cost_terms']['total']
    assert 'components' in info['cost_terms']
    assert 'limits' in info['cost_terms']
    env.close()
    print("  OK: direct wrapper exposes scalar cost and vector cost_terms")
    return True


def test_supported_envs() -> bool:
    print("=" * 70)
    print("Test 3: registered Gym-Ocean OmniSafe scenarios")
    print("=" * 70)

    from gym_ocean.envs.wrappers import register_gym_ocean_envs

    env_ids = register_gym_ocean_envs()
    required = {
        'GymOcean-terrain_following/safe_rl/stage4_obstacles',
        'GymOcean-terrain_following/safe_rl/stress_constraints',
        'GymOcean-path_following/safe_rl/constrained_navigation',
        'GymOcean-path_following/safe_rl/stress_constraints',
        'GymOcean-hover/safe_rl/hover_with_constraints',
        'GymOcean-hover/safe_rl/stress_constraints',
        'GymOcean-docking/safe_rl/docking_with_constraints',
        'GymOcean-docking/safe_rl/stress_constraints',
        'GymOcean-depth_tracking/safe_rl/depth_with_constraints',
        'GymOcean-depth_tracking/safe_rl/stress_constraints',
    }
    missing = required - set(env_ids)
    assert not missing, f"Missing OmniSafe env registrations: {sorted(missing)}"
    print("  OK: safe_rl scenarios are registered")
    return True


def main() -> None:
    if not _require_omnisafe():
        return
    tests = [test_cmdp_wrapper, test_direct_wrapper_cost_contract, test_supported_envs]
    for fn in tests:
        fn()
    print("=" * 70)
    print("All OmniSafe smoke checks passed")


if __name__ == '__main__':
    main()
