"""
Validate all three task environments + Residual RL wrapper.

Tests:
1. Config loads correctly for all 9 configurations
2. Environment resets and steps without errors
3. PID baseline controller produces valid actions
4. Residual RL wrapper (additive mode) works end-to-end
5. Adaptive Residual RL wrapper works end-to-end
6. PID baseline can run full episodes (checking for early termination)
"""

import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gym_ocean.config import Config
from gym_ocean.envs.path_following.env import PathFollowingEnv
from gym_ocean.envs.trajectory_tracking.env import TrajectoryTrackingEnv
from gym_ocean.envs.docking.env import DockingEnv
from gym_ocean.envs.wrappers.residual import wrap_residual_rl


TASK_MAP = {
    'path_following': {
        'env_cls': PathFollowingEnv,
        'baseline': 'pid',
        'configs': ['residual_rl/pf_calm', 'residual_rl/pf_moderate', 'residual_rl/pf_rough'],
    },
    'trajectory_tracking': {
        'env_cls': TrajectoryTrackingEnv,
        'baseline': 'trajectory_tracking',
        'configs': ['residual_rl/tt_calm', 'residual_rl/tt_moderate', 'residual_rl/tt_rough'],
    },
    'docking': {
        'env_cls': DockingEnv,
        'baseline': 'docking_pid',
        'configs': ['residual_rl/dock_calm', 'residual_rl/dock_moderate', 'residual_rl/dock_rough'],
    },
}

MAX_TEST_STEPS = 200


def test_config_load(config_name: str) -> Config:
    """Test that a config loads without error."""
    cfg = Config.from_yaml(config_name)
    assert cfg is not None, f"Config {config_name} returned None"
    return cfg


def test_env_basic(env_cls, cfg: Config, n_steps: int = 10) -> dict:
    """Test env reset/step cycle."""
    env = env_cls(env_config=cfg)
    obs, info = env.reset(seed=42)
    assert obs is not None, "reset() returned None obs"
    assert obs.shape == env.observation_space.shape, (
        f"obs shape {obs.shape} != space {env.observation_space.shape}"
    )

    total_reward = 0.0
    for step in range(n_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break

    env.close()
    return {
        'obs_shape': obs.shape,
        'action_shape': env.action_space.shape,
        'steps': step + 1,
        'total_reward': total_reward,
        'terminated': terminated,
        'truncated': truncated,
    }


def test_pid_baseline(env_cls, cfg: Config, baseline_name: str,
                      n_steps: int = MAX_TEST_STEPS) -> dict:
    """Test PID baseline running on the env."""
    from gym_ocean.envs.wrappers.residual.baseline_adapters import create_baseline_controller

    env = env_cls(env_config=cfg)
    controller = create_baseline_controller(baseline_name)
    obs, info = env.reset(seed=42)
    controller.reset()

    total_reward = 0.0
    terminated = False
    truncated = False
    for step in range(n_steps):
        action = controller.compute_action(env)
        action = np.asarray(action, dtype=np.float32)
        assert action.shape == env.action_space.shape, (
            f"PID action shape {action.shape} != env {env.action_space.shape}"
        )
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break

    env.close()
    return {
        'steps': step + 1,
        'total_reward': total_reward,
        'avg_reward': total_reward / (step + 1),
        'terminated': terminated,
        'truncated': truncated,
    }


def test_residual_wrapper(env_cls, cfg: Config, baseline_name: str,
                          mode: str = 'additive', n_steps: int = MAX_TEST_STEPS) -> dict:
    """Test Residual RL wrapper."""
    env = env_cls(env_config=cfg)

    kwargs = dict(baseline_name=baseline_name, augment_obs=True, mode=mode)
    if mode == 'additive':
        kwargs['residual_scale'] = 0.3
    env = wrap_residual_rl(env, **kwargs)

    obs, info = env.reset(seed=42)
    assert obs.shape == env.observation_space.shape, (
        f"Wrapped obs shape {obs.shape} != space {env.observation_space.shape}"
    )

    total_reward = 0.0
    gate_values = []
    terminated = False
    truncated = False
    for step in range(n_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if 'gate_value' in info:
            gate_values.append(info['gate_value'])
        if terminated or truncated:
            break

    env.close()
    result = {
        'mode': mode,
        'obs_shape': obs.shape,
        'steps': step + 1,
        'total_reward': total_reward,
        'terminated': terminated,
        'truncated': truncated,
    }
    if gate_values:
        result['mean_gate'] = float(np.mean(gate_values))
    return result


def run_all_tests():
    results = {}
    total_tests = 0
    passed = 0
    failed = 0

    for task_name, task_info in TASK_MAP.items():
        env_cls = task_info['env_cls']
        baseline = task_info['baseline']

        for config_name in task_info['configs']:
            short_name = config_name.split('/')[-1]
            print(f"\n{'='*60}")
            print(f"  {task_name} / {short_name}")
            print(f"{'='*60}")

            # Test 1: Config load
            total_tests += 1
            try:
                cfg = test_config_load(config_name)
                print(f"  [PASS] Config load: max_steps={cfg.max_steps}, "
                      f"min_reward={cfg.min_reward}")
                passed += 1
            except Exception as e:
                print(f"  [FAIL] Config load: {e}")
                traceback.print_exc()
                failed += 1
                continue

            # Test 2: Basic env
            total_tests += 1
            try:
                result = test_env_basic(env_cls, cfg)
                print(f"  [PASS] Basic env: obs={result['obs_shape']}, "
                      f"action={result['action_shape']}, "
                      f"steps={result['steps']}, "
                      f"reward={result['total_reward']:.2f}")
                passed += 1
            except Exception as e:
                print(f"  [FAIL] Basic env: {e}")
                traceback.print_exc()
                failed += 1

            # Test 3: PID baseline
            total_tests += 1
            try:
                result = test_pid_baseline(env_cls, cfg, baseline)
                status = "terminated" if result['terminated'] else (
                    "truncated" if result['truncated'] else "running")
                print(f"  [PASS] PID baseline: steps={result['steps']}/{MAX_TEST_STEPS}, "
                      f"avg_r={result['avg_reward']:.3f}, status={status}")
                passed += 1

                if result['steps'] < 50:
                    print(f"  [WARN] PID terminated very early at step {result['steps']}")
            except Exception as e:
                print(f"  [FAIL] PID baseline: {e}")
                traceback.print_exc()
                failed += 1

            # Test 4: Additive residual wrapper
            total_tests += 1
            try:
                result = test_residual_wrapper(env_cls, cfg, baseline, mode='additive')
                print(f"  [PASS] Additive wrapper: obs={result['obs_shape']}, "
                      f"steps={result['steps']}")
                passed += 1
            except Exception as e:
                print(f"  [FAIL] Additive wrapper: {e}")
                traceback.print_exc()
                failed += 1

            # Test 5: Adaptive residual wrapper
            total_tests += 1
            try:
                result = test_residual_wrapper(env_cls, cfg, baseline, mode='adaptive')
                gate_str = f", gate={result.get('mean_gate', 'N/A')}" if 'mean_gate' in result else ""
                print(f"  [PASS] Adaptive wrapper: obs={result['obs_shape']}, "
                      f"steps={result['steps']}{gate_str}")
                passed += 1
            except Exception as e:
                print(f"  [FAIL] Adaptive wrapper: {e}")
                traceback.print_exc()
                failed += 1

            results[f"{task_name}/{short_name}"] = True

    print(f"\n{'='*60}")
    print(f"  SUMMARY: {passed}/{total_tests} passed, {failed} failed")
    print(f"{'='*60}")
    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
