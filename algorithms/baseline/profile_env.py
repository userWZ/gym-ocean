#!/usr/bin/env python3
"""
环境性能 Profiling 脚本。

精确测量 gym-ocean 环境各环节的耗时占比，
为优化决策提供数据支撑。

Usage:
    python algorithms/baseline/profile_env.py
    python algorithms/baseline/profile_env.py --scenario terrain_following/curriculum/stage1_basic
    python algorithms/baseline/profile_env.py --n-envs 8 --use-subproc
"""

import argparse
import sys
import time
from pathlib import Path
from collections import defaultdict

import numpy as np

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

import gym_ocean


def profile_single_env(scenario: str, n_steps: int = 500):
    """
    Profile a single environment, measuring each component separately.
    """
    print(f"\n{'='*70}")
    print(f"SINGLE ENV PROFILING: {scenario}")
    print(f"Steps: {n_steps}")
    print(f"{'='*70}\n")

    env = gym_ocean.make(scenario)

    # Warm-up reset
    obs, info = env.reset(seed=42)
    action_dim = env.action_space.shape[0]

    timings = defaultdict(list)

    # Access internal components for fine-grained timing
    base = env.unwrapped if hasattr(env, 'unwrapped') else env

    for step in range(n_steps):
        action = env.action_space.sample()

        # ---- Total step time ----
        t_total_start = time.perf_counter()

        # ---- 1. Action preparation ----
        t0 = time.perf_counter()
        if hasattr(base, '_prepare_action'):
            full_action, action_for_reward = base._prepare_action(action)
        else:
            full_action = action
            action_for_reward = action
        timings['1_action_prep'].append(time.perf_counter() - t0)

        # ---- 2. Ocean current ----
        t0 = time.perf_counter()
        if hasattr(base, '_simulate_current'):
            current_velocity = base._simulate_current()
        else:
            current_velocity = np.zeros(6)
        timings['2_ocean_current'].append(time.perf_counter() - t0)

        # ---- 3. Moving obstacles update ----
        t0 = time.perf_counter()
        if hasattr(base, '_update_moving_obstacles'):
            base._update_moving_obstacles(current_velocity)
        timings['3_obstacle_update'].append(time.perf_counter() - t0)

        # ---- 4. Vehicle dynamics (integrator + dynamics) ----
        t0 = time.perf_counter()
        dt = base._env_config.step_size if hasattr(base, '_env_config') else 0.1
        base.vehicle.step(full_action, dt, current_velocity)
        timings['4_vehicle_dynamics'].append(time.perf_counter() - t0)

        # ---- 5. Sensor update ----
        t0 = time.perf_counter()
        if hasattr(base, '_update_sensors'):
            base._update_sensors()
        timings['5_sensor_update'].append(time.perf_counter() - t0)

        # ---- 6. Collision detection ----
        t0 = time.perf_counter()
        if hasattr(base, 'collision_detector'):
            collision_info = base.collision_detector.check_collisions(
                base.vehicle.state, base.obstacles, base.terrain
            )
        else:
            collision_info = {'collided': False}
        timings['6_collision_detect'].append(time.perf_counter() - t0)

        # ---- 7. Build state dict ----
        t0 = time.perf_counter()
        if hasattr(base, '_build_base_state'):
            base_state = base._build_base_state(collision_info)
        timings['7_build_state'].append(time.perf_counter() - t0)

        # ---- 8. Task step (path following, waypoints, etc.) ----
        t0 = time.perf_counter()
        progress, task_step_info = base._task_step(base_state)
        timings['8_task_step'].append(time.perf_counter() - t0)

        # ---- 9. Reward computation ----
        t0 = time.perf_counter()
        if hasattr(base, '_compute_reward'):
            task_state = base._build_task_state(base_state, progress, task_step_info)
            base_state.update(task_state)
            state_dict = base_state
            reward, reward_info = base._compute_reward(state_dict, action_for_reward)
        timings['9_reward'].append(time.perf_counter() - t0)

        # ---- 10. Get observation ----
        t0 = time.perf_counter()
        if hasattr(base, '_get_observation'):
            obs = base._get_observation()
        timings['10_observation'].append(time.perf_counter() - t0)

        # ---- 11. Termination check ----
        t0 = time.perf_counter()
        if hasattr(base, '_is_terminated') and hasattr(base, '_is_truncated'):
            terminated = base._is_terminated(state_dict)
            truncated = base._is_truncated(state_dict)
        timings['11_termination'].append(time.perf_counter() - t0)

        timings['TOTAL_step'].append(time.perf_counter() - t_total_start)

        # Update step count
        base._step_count += 1
        base.current_time += dt
        if hasattr(base, '_last_action'):
            base._last_action = full_action.copy()

        # Reset if done
        if (hasattr(base, '_is_terminated') and
            (base._is_terminated(state_dict) or base._is_truncated(state_dict))):
            obs, info = env.reset()

    env.close()

    # Print results
    print(f"{'Component':<30} {'Mean (ms)':>10} {'Std (ms)':>10} {'% Total':>10}")
    print("-" * 65)

    total_mean = np.mean(timings['TOTAL_step']) * 1000
    for key in sorted(timings.keys()):
        if key == 'TOTAL_step':
            continue
        mean_ms = np.mean(timings[key]) * 1000
        std_ms = np.std(timings[key]) * 1000
        pct = (mean_ms / total_mean * 100) if total_mean > 0 else 0
        print(f"  {key:<28} {mean_ms:>10.4f} {std_ms:>10.4f} {pct:>9.1f}%")

    print("-" * 65)
    print(f"  {'TOTAL_step':<28} {total_mean:>10.4f} {np.std(timings['TOTAL_step'])*1000:>10.4f} {'100.0%':>10}")
    print(f"\n  Throughput: {n_steps / sum(timings['TOTAL_step']):.0f} steps/sec (single env)")

    return timings


def profile_vec_env(scenario: str, n_envs: int, use_subproc: bool, n_steps: int = 200):
    """
    Profile vectorized environment (SubprocVecEnv or DummyVecEnv).
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.utils import set_random_seed

    vec_type = "SubprocVecEnv" if use_subproc else "DummyVecEnv"
    print(f"\n{'='*70}")
    print(f"VEC ENV PROFILING: {scenario}")
    print(f"Type: {vec_type}, n_envs: {n_envs}, Steps: {n_steps}")
    print(f"{'='*70}\n")

    def make_env(rank):
        def _init():
            env = gym_ocean.make(scenario)
            env.reset(seed=42 + rank)
            return Monitor(env)
        set_random_seed(42 + rank)
        return _init

    VecClass = SubprocVecEnv if use_subproc else DummyVecEnv
    env = VecClass([make_env(i) for i in range(n_envs)])

    obs = env.reset()
    action_space = env.action_space

    timings = []
    reset_count = 0

    for step in range(n_steps):
        actions = np.array([action_space.sample() for _ in range(n_envs)])

        t0 = time.perf_counter()
        obs, rewards, dones, infos = env.step(actions)
        elapsed = time.perf_counter() - t0
        timings.append(elapsed)

        reset_count += sum(dones)

    env.close()

    mean_ms = np.mean(timings) * 1000
    std_ms = np.std(timings) * 1000
    total_steps = n_steps * n_envs
    total_time = sum(timings)
    throughput = total_steps / total_time

    print(f"  Mean step time:      {mean_ms:.2f} ms (±{std_ms:.2f})")
    print(f"  Per-env step time:   {mean_ms / n_envs:.4f} ms")
    print(f"  Total env steps:     {total_steps}")
    print(f"  Resets:              {reset_count}")
    print(f"  Throughput:          {throughput:.0f} steps/sec")
    print(f"  Throughput per env:  {throughput / n_envs:.0f} steps/sec/env")

    return throughput


def profile_training_loop(scenario: str, n_envs: int, n_steps: int = 2048):
    """
    Profile a full PPO training iteration (data collection + network update).
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.utils import set_random_seed

    print(f"\n{'='*70}")
    print(f"PPO TRAINING LOOP PROFILING: {scenario}")
    print(f"n_envs: {n_envs}, n_steps (rollout): {n_steps}")
    print(f"{'='*70}\n")

    def make_env(rank):
        def _init():
            env = gym_ocean.make(scenario)
            env.reset(seed=42 + rank)
            return Monitor(env)
        set_random_seed(42 + rank)
        return _init

    if n_envs == 1:
        vec_env = DummyVecEnv([make_env(0)])
    else:
        vec_env = SubprocVecEnv([make_env(i) for i in range(n_envs)])

    model = PPO(
        "MlpPolicy", vec_env,
        n_steps=n_steps,
        batch_size=128,
        n_epochs=10,
        learning_rate=3e-4,
        verbose=0,
        device='cuda',
    )

    # Warm up
    model.learn(total_timesteps=n_envs * n_steps)

    # Profile 3 rollout + update cycles
    for iteration in range(3):
        # Data collection (env stepping)
        t_collect_start = time.perf_counter()
        model.collect_rollouts(
            model.env,
            model.rollout_buffer,
            n_rollout_steps=n_steps,
            callback=model._setup_learn(n_envs * n_steps, None)[1],
        )
        t_collect = time.perf_counter() - t_collect_start

        # Network update (GPU)
        t_train_start = time.perf_counter()
        model.train()
        t_train = time.perf_counter() - t_train_start

        total = t_collect + t_train
        env_steps = n_envs * n_steps

        print(f"  Iteration {iteration + 1}:")
        print(f"    Data collection: {t_collect:.2f}s ({t_collect/total*100:.1f}%) "
              f"= {env_steps/t_collect:.0f} steps/sec")
        print(f"    Network update:  {t_train:.2f}s ({t_train/total*100:.1f}%)")
        print(f"    Total:           {total:.2f}s")
        print(f"    GPU utilization during collection: ~{t_train/total*100:.0f}% idle")

    vec_env.close()


def main():
    parser = argparse.ArgumentParser(description='Profile gym-ocean environment')
    parser.add_argument('--scenario', default='terrain_following/curriculum/stage1_basic')
    parser.add_argument('--n-steps', type=int, default=500, help='Steps per profile run')
    parser.add_argument('--n-envs', type=int, default=8, help='Number of parallel envs')
    parser.add_argument('--skip-single', action='store_true', help='Skip single env profiling')
    parser.add_argument('--skip-vec', action='store_true', help='Skip vec env profiling')
    parser.add_argument('--skip-training', action='store_true', help='Skip training loop profiling')
    args = parser.parse_args()

    scenario = args.scenario

    # 1. Single env detailed profiling
    if not args.skip_single:
        try:
            profile_single_env(scenario, n_steps=args.n_steps)
        except Exception as e:
            print(f"Single env profiling failed: {e}")
            import traceback
            traceback.print_exc()

    # 2. VecEnv throughput comparison
    if not args.skip_vec:
        print(f"\n\n{'='*70}")
        print("VECTORIZED ENV THROUGHPUT COMPARISON")
        print(f"{'='*70}")

        configs = [
            (1, False, "DummyVecEnv x1"),
            (4, False, "DummyVecEnv x4"),
            (4, True, "SubprocVecEnv x4"),
            (args.n_envs, True, f"SubprocVecEnv x{args.n_envs}"),
        ]
        if args.n_envs > 8:
            configs.append((args.n_envs, True, f"SubprocVecEnv x{args.n_envs}"))

        results = {}
        for n, subproc, label in configs:
            try:
                tp = profile_vec_env(scenario, n, subproc, n_steps=200)
                results[label] = tp
            except Exception as e:
                print(f"  {label} failed: {e}")

        if results:
            print(f"\n{'='*70}")
            print("THROUGHPUT SUMMARY")
            print(f"{'='*70}")
            baseline = list(results.values())[0]
            for label, tp in results.items():
                speedup = tp / baseline if baseline > 0 else 0
                print(f"  {label:<30} {tp:>8.0f} steps/sec  ({speedup:.1f}x)")

    # 3. Full training loop profiling
    if not args.skip_training:
        try:
            profile_training_loop(scenario, n_envs=args.n_envs, n_steps=512)
        except Exception as e:
            print(f"Training loop profiling failed: {e}")
            import traceback
            traceback.print_exc()


if __name__ == '__main__':
    main()
