#!/usr/bin/env python3
"""
Pilot Experiment: Quick validation on PathFollowing.

Trains and evaluates:
  1. Pure PPO (no wrapper, direct environment)
  2. Residual-PPO (additive, scale=0.3)
  3. PID baseline (no training)

Uses shorter timesteps (200K) for fast iteration.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from gym_ocean.config import Config
from gym_ocean.envs import PathFollowingEnv
from gym_ocean.envs.wrappers.residual import wrap_residual_rl, create_baseline_controller


def make_base_env(config_preset: str, seed: int, rank: int, log_dir: str = None):
    """Factory for pure RL environment (no wrapper)."""
    def _init():
        config = Config.from_yaml(config_preset)
        env = PathFollowingEnv(env_config=config)
        if log_dir:
            env = Monitor(env, filename=str(Path(log_dir) / f'env_{rank}'))
        else:
            env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    set_random_seed(seed + rank)
    return _init


def make_residual_env(
    config_preset: str, seed: int, rank: int, log_dir: str = None,
    scale: float = 0.3, augment_obs: bool = True,
):
    """Factory for residual RL environment."""
    def _init():
        config = Config.from_yaml(config_preset)
        env = PathFollowingEnv(env_config=config)
        env = wrap_residual_rl(
            env, baseline_name='pid',
            residual_scale=scale, augment_obs=augment_obs,
            mode='additive',
        )
        if log_dir:
            env = Monitor(env, filename=str(Path(log_dir) / f'env_{rank}'))
        else:
            env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    set_random_seed(seed + rank)
    return _init


def evaluate_model(model, env, n_episodes: int = 50, deterministic: bool = True):
    """Evaluate a trained model."""
    returns, lengths = [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=1000 + ep)
        done, ep_ret, ep_len = False, 0.0, 0
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, r, terminated, truncated, info = env.step(action)
            ep_ret += r
            ep_len += 1
            done = terminated or truncated
        returns.append(ep_ret)
        lengths.append(ep_len)
    return returns, lengths


def evaluate_pid(config_preset: str, n_episodes: int = 50):
    """Evaluate PID baseline."""
    config = Config.from_yaml(config_preset)
    env = PathFollowingEnv(env_config=config)
    ctrl = create_baseline_controller('pid')
    returns, lengths = [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=1000 + ep)
        ctrl.reset()
        done, ep_ret, ep_len = False, 0.0, 0
        while not done:
            action = ctrl.compute_action(env)
            obs, r, terminated, truncated, info = env.step(action)
            ep_ret += r
            ep_len += 1
            done = terminated or truncated
        returns.append(ep_ret)
        lengths.append(ep_len)
    env.close()
    return returns, lengths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timesteps', type=int, default=200_000)
    parser.add_argument('--n-envs', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eval-episodes', type=int, default=50)
    parser.add_argument('--config', default='path_following/curriculum/intermediate')
    args = parser.parse_args()

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    base_dir = Path(f'results/residual_rl/pilot_{ts}')
    base_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print(f"PILOT EXPERIMENT — PathFollowing")
    print(f"  Timesteps: {args.timesteps:,}")
    print(f"  Config:    {args.config}")
    print(f"  Seed:      {args.seed}")
    print(f"  Output:    {base_dir}")
    print("=" * 65)

    # ── 1. Train Pure PPO ──────────────────────────────────────────
    print("\n[1/3] Training Pure PPO...")
    pure_dir = base_dir / 'pure_ppo'
    pure_dir.mkdir(parents=True, exist_ok=True)

    train_env = SubprocVecEnv([
        make_base_env(args.config, args.seed, i, str(pure_dir / 'logs'))
        for i in range(args.n_envs)
    ])
    eval_env = DummyVecEnv([make_base_env(args.config, args.seed + 100, 0)])

    eval_cb = EvalCallback(
        eval_env, best_model_save_path=str(pure_dir / 'best'),
        log_path=str(pure_dir / 'eval_logs'),
        eval_freq=max(args.timesteps // 20, 2500),
        n_eval_episodes=10, deterministic=True, verbose=0,
    )

    t0 = time.time()
    pure_model = PPO(
        'MlpPolicy', train_env,
        learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=0, seed=args.seed,
    )
    pure_model.learn(total_timesteps=args.timesteps, callback=eval_cb, progress_bar=True)
    pure_time = time.time() - t0
    pure_model.save(str(pure_dir / 'final_model'))
    train_env.close()
    eval_env.close()
    print(f"  Pure PPO training done in {pure_time:.0f}s")

    # ── 2. Train Res-PPO ──────────────────────────────────────────
    print("\n[2/3] Training Residual-PPO (additive, scale=0.3)...")
    res_dir = base_dir / 'res_ppo'
    res_dir.mkdir(parents=True, exist_ok=True)

    train_env = SubprocVecEnv([
        make_residual_env(args.config, args.seed, i, str(res_dir / 'logs'))
        for i in range(args.n_envs)
    ])
    eval_env = DummyVecEnv([
        make_residual_env(args.config, args.seed + 100, 0)
    ])

    eval_cb = EvalCallback(
        eval_env, best_model_save_path=str(res_dir / 'best'),
        log_path=str(res_dir / 'eval_logs'),
        eval_freq=max(args.timesteps // 20, 2500),
        n_eval_episodes=10, deterministic=True, verbose=0,
    )

    t0 = time.time()
    res_model = PPO(
        'MlpPolicy', train_env,
        learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=0, seed=args.seed,
    )
    res_model.learn(total_timesteps=args.timesteps, callback=eval_cb, progress_bar=True)
    res_time = time.time() - t0
    res_model.save(str(res_dir / 'final_model'))
    train_env.close()
    eval_env.close()
    print(f"  Res-PPO training done in {res_time:.0f}s")

    # ── 3. Evaluate All ──────────────────────────────────────────
    print(f"\n[3/3] Evaluating ({args.eval_episodes} episodes each)...")

    # PID
    pid_rets, pid_lens = evaluate_pid(args.config, args.eval_episodes)

    # Pure PPO
    eval_env_pure = DummyVecEnv([make_base_env(args.config, 0, 0)])
    best_pure = PPO.load(str(pure_dir / 'best' / 'best_model'))
    pure_rets, pure_lens = evaluate_model(best_pure, eval_env_pure, args.eval_episodes)
    eval_env_pure.close()

    # Res-PPO
    eval_env_res = DummyVecEnv([make_residual_env(args.config, 0, 0)])
    best_res = PPO.load(str(res_dir / 'best' / 'best_model'))
    res_rets, res_lens = evaluate_model(best_res, eval_env_res, args.eval_episodes)
    eval_env_res.close()

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("RESULTS SUMMARY")
    print("=" * 65)
    header = f"{'Method':<22} {'Return (mean±std)':>20} {'Length (mean)':>15} {'Train Time':>12}"
    print(header)
    print("-" * len(header))

    def fmt_row(name, rets, lens, train_t=None):
        t_str = f"{train_t:.0f}s" if train_t else "—"
        print(f"{name:<22} {np.mean(rets):>8.1f} ± {np.std(rets):<8.1f} {np.mean(lens):>12.0f} {t_str:>12}")

    fmt_row("PID Baseline", pid_rets, pid_lens)
    fmt_row("Pure PPO", pure_rets, pure_lens, pure_time)
    fmt_row("Res-PPO (α=0.3)", res_rets, res_lens, res_time)

    improvement = np.mean(res_rets) - np.mean(pid_rets)
    improvement_pct = improvement / abs(np.mean(pid_rets)) * 100 if np.mean(pid_rets) != 0 else 0
    print(f"\nRes-PPO vs PID: {improvement:+.1f} ({improvement_pct:+.1f}%)")
    improvement2 = np.mean(res_rets) - np.mean(pure_rets)
    print(f"Res-PPO vs Pure PPO: {improvement2:+.1f}")

    # Save
    np.savez(
        str(base_dir / 'pilot_results.npz'),
        pid_returns=pid_rets, pid_lengths=pid_lens,
        pure_returns=pure_rets, pure_lengths=pure_lens,
        res_returns=res_rets, res_lengths=res_lens,
    )
    print(f"\nResults saved to {base_dir / 'pilot_results.npz'}")


if __name__ == '__main__':
    main()
