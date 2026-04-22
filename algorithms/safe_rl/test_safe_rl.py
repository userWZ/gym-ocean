#!/usr/bin/env python3
"""Quick smoke checks for the in-repo Safe-RL stack."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def test_safe_wrapper() -> bool:
    print("\n" + "=" * 60)
    print("Test 1: SafeRLWrapper cost_terms contract")
    print("=" * 60)

    from algorithms.safe_rl.train import make_safe_env

    env = make_safe_env(
        'terrain_following/safe_rl/stage4_obstacles',
        cost_limit=25.0,
        seed=42,
        rank=0,
    )()
    obs, info = env.reset(seed=42)
    assert obs is not None

    for step in range(10):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        cost_terms = info.get('cost_terms', {})
        assert 'components' in cost_terms
        assert 'normalized_components' in cost_terms
        assert 'limits' in cost_terms
        assert 'priorities' in cost_terms
        assert 'hard_violation' in cost_terms
        if terminated or truncated:
            env.reset()

    print("  OK: SafeRLWrapper returned unified cost_terms for 10 steps")
    env.close()
    return True


def test_ca_mt_safe_ppo() -> bool:
    print("\n" + "=" * 60)
    print("Test 2: CA-MT-SafePPO short training")
    print("=" * 60)

    from stable_baselines3.common.vec_env import DummyVecEnv

    from algorithms.safe_rl.algorithms import CAMTSafePPO
    from algorithms.safe_rl.train import make_safe_env
    from gym_ocean.config import Config

    scenario = 'path_following/safe_rl/constrained_navigation'
    config = Config.from_yaml(scenario)
    constraints = config.constraints
    env = DummyVecEnv([
        make_safe_env(scenario, cost_limit=25.0, seed=100 + idx, rank=idx)
        for idx in range(2)
    ])

    model = CAMTSafePPO(
        'MlpPolicy',
        env,
        constraint_names=list(constraints.enabled),
        constraint_limits={name: constraints.limit(name) for name in constraints.enabled},
        constraint_priorities={name: constraints.priority(name) for name in constraints.enabled},
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        lagrangian_init=0.1,
        verbose=0,
    )
    model.learn(total_timesteps=128, progress_bar=False)
    stats = model.get_safe_rl_stats()
    assert all(value >= 0.0 for value in stats['lagrangian_multipliers'].values())
    print(f"  OK: short training completed, lambda={stats['lagrangian_multipliers']}")
    env.close()
    return True


def test_cacrl_manager() -> bool:
    print("\n" + "=" * 60)
    print("Test 3: CACRL stage names")
    print("=" * 60)

    from algorithms.safe_rl.curriculum import CACRLManager, DEFAULT_CACRL_STAGES
    from gym_ocean.config import Config

    manager = CACRLManager(stages=DEFAULT_CACRL_STAGES, verbose=0)
    for stage in manager.stages:
        Config.from_yaml(stage.terrain_config)
        print(f"  OK: {stage.stage_id} -> {stage.terrain_config}")
    return True


def main() -> None:
    tests = [
        ('safe_wrapper', test_safe_wrapper),
        ('ca_mt_safe_ppo', test_ca_mt_safe_ppo),
        ('cacrl_manager', test_cacrl_manager),
    ]
    failed = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:
            failed.append(name)
            print(f"  FAIL: {name}: {exc}")

    print("\n" + "=" * 60)
    if failed:
        print(f"Failed: {', '.join(failed)}")
        raise SystemExit(1)
    print("All Safe-RL smoke checks passed")


if __name__ == '__main__':
    main()
