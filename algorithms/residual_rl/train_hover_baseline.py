#!/usr/bin/env python3
"""
Residual RL 研究 — Hover 基准实验

在 hover_calm 上训练 Pure PPO 和 Res-PPO，验证基础框架有效性。

Usage:
    python residual_rl/train_hover_baseline.py --config calm --timesteps 200000
    python residual_rl/train_hover_baseline.py --config moderate --timesteps 300000
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from gym_ocean.config import Config
from gym_ocean.envs import HoverEnv
from gym_ocean.envs.wrappers.residual import wrap_residual_rl, create_baseline_controller


CONFIG_MAP = {
    'calm': 'residual_rl/hover_calm',
    'moderate': 'residual_rl/hover_moderate',
    'strong': 'residual_rl/hover_strong',
}

EVAL_EPISODES = 20


def make_env(config_name: str, seed: int = 0, rank: int = 0):
    def _init():
        cfg = Config.from_yaml(config_name)
        env = HoverEnv(env_config=cfg)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    set_random_seed(seed + rank)
    return _init


def make_residual_env(config_name: str, seed: int = 0, rank: int = 0, scale: float = 0.3):
    def _init():
        cfg = Config.from_yaml(config_name)
        env = HoverEnv(env_config=cfg)
        env = wrap_residual_rl(env, baseline_name='hover_pid', mode='additive', residual_scale=scale)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    set_random_seed(seed + rank)
    return _init


def evaluate(env_factory, model=None, controller=None, n_episodes=EVAL_EPISODES, seed=1000):
    """Evaluate a model or controller."""
    env = env_factory()
    returns, lengths, successes = [], [], []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        if controller is not None:
            controller.reset()

        total_r = 0.0
        steps = 0
        done = False
        while not done:
            if model is not None:
                action, _ = model.predict(obs, deterministic=True)
            elif controller is not None:
                inner = env
                while hasattr(inner, 'env'):
                    inner = inner.env
                action = controller.compute_action(inner)
            else:
                action = env.action_space.sample()
            obs, r, term, trunc, info = env.step(action)
            total_r += r
            steps += 1
            done = term or trunc

        returns.append(total_r)
        lengths.append(steps)
        ep_info = info.get('episode', {})
        successes.append(ep_info.get('success', False))

    env.close()
    return {
        'mean_return': np.mean(returns),
        'std_return': np.std(returns),
        'mean_length': np.mean(lengths),
        'success_rate': np.mean(successes),
    }


def train_method(method, config_name, output_dir, timesteps, seed, n_envs, scale=0.3):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_dir = str(out / 'logs')
    Path(log_dir).mkdir(exist_ok=True)

    if method == 'res_ppo':
        train_env = DummyVecEnv([
            make_residual_env(config_name, seed=seed, rank=i, scale=scale)
            for i in range(n_envs)
        ])
        eval_env = DummyVecEnv([
            make_residual_env(config_name, seed=seed + 100, rank=0, scale=scale)
        ])
    else:
        train_env = DummyVecEnv([
            make_env(config_name, seed=seed, rank=i)
            for i in range(n_envs)
        ])
        eval_env = DummyVecEnv([
            make_env(config_name, seed=seed + 100, rank=0)
        ])

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(out / 'best'),
        log_path=str(out / 'eval_logs'),
        eval_freq=max(timesteps // 20, 2048),
        n_eval_episodes=10,
        deterministic=True,
        verbose=0,
    )

    model = PPO(
        'MlpPolicy', train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        verbose=0,
        seed=seed,
        tensorboard_log=log_dir,
    )

    t0 = time.time()
    model.learn(total_timesteps=timesteps, callback=eval_cb, progress_bar=True)
    elapsed = time.time() - t0

    model.save(str(out / 'final_model'))
    train_env.close()
    eval_env.close()

    return model, elapsed


def main():
    parser = argparse.ArgumentParser(description='Hover baseline experiment')
    parser.add_argument('--config', default='calm', choices=['calm', 'moderate', 'strong'])
    parser.add_argument('--timesteps', type=int, default=200_000)
    parser.add_argument('--n-envs', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--scale', type=float, default=0.3)
    parser.add_argument('--output-dir', type=str, default=None)
    args = parser.parse_args()

    config_name = CONFIG_MAP[args.config]
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    if args.output_dir:
        base_dir = Path(args.output_dir)
    else:
        base_dir = Path(f'results/residual_rl/hover_{args.config}_{ts}')
    base_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print(f"  Residual RL — Hover Baseline Experiment")
    print(f"  Config: {args.config} ({config_name})")
    print(f"  Timesteps: {args.timesteps:,}")
    print(f"  Envs: {args.n_envs}, Seed: {args.seed}")
    print(f"  Output: {base_dir}")
    print("=" * 65)

    # ── 1. PID Baseline ──
    print("\n[1/3] Evaluating PID baseline...")
    ctrl = create_baseline_controller("hover_pid")

    def pid_env_factory():
        cfg = Config.from_yaml(config_name)
        env = HoverEnv(env_config=cfg)
        return Monitor(env)

    pid_result = evaluate(pid_env_factory, controller=ctrl)
    print(f"  PID: return={pid_result['mean_return']:.1f} ± {pid_result['std_return']:.1f}, "
          f"length={pid_result['mean_length']:.0f}, success={pid_result['success_rate']:.0%}")

    # ── 2. Train Pure PPO ──
    print(f"\n[2/3] Training Pure PPO ({args.timesteps:,} steps)...")
    pure_model, pure_time = train_method(
        'pure_ppo', config_name, str(base_dir / 'pure_ppo'),
        args.timesteps, args.seed, args.n_envs,
    )
    print(f"  Training time: {pure_time:.0f}s")

    def pure_env_factory():
        cfg = Config.from_yaml(config_name)
        env = HoverEnv(env_config=cfg)
        return Monitor(env)

    pure_result = evaluate(pure_env_factory, model=pure_model)
    print(f"  Pure PPO: return={pure_result['mean_return']:.1f} ± {pure_result['std_return']:.1f}, "
          f"length={pure_result['mean_length']:.0f}, success={pure_result['success_rate']:.0%}")

    # ── 3. Train Res-PPO ──
    print(f"\n[3/3] Training Res-PPO ({args.timesteps:,} steps, scale={args.scale})...")
    res_model, res_time = train_method(
        'res_ppo', config_name, str(base_dir / 'res_ppo'),
        args.timesteps, args.seed, args.n_envs, scale=args.scale,
    )
    print(f"  Training time: {res_time:.0f}s")

    def res_env_factory():
        cfg = Config.from_yaml(config_name)
        env = HoverEnv(env_config=cfg)
        env = wrap_residual_rl(env, baseline_name='hover_pid', mode='additive', residual_scale=args.scale)
        return Monitor(env)

    res_result = evaluate(res_env_factory, model=res_model)
    print(f"  Res-PPO: return={res_result['mean_return']:.1f} ± {res_result['std_return']:.1f}, "
          f"length={res_result['mean_length']:.0f}, success={res_result['success_rate']:.0%}")

    # ── Summary ──
    print(f"\n{'='*65}")
    print(f"  Hover ({args.config}) — Results Summary")
    print(f"{'='*65}")
    pid_r = pid_result['mean_return']
    print(f"  {'Method':<15} {'Return':>18} {'Length':>10} {'Success':>10} {'vs PID':>10}")
    print(f"  {'-'*63}")
    for name, res in [('PID', pid_result), ('Pure PPO', pure_result), ('Res-PPO', res_result)]:
        r = res['mean_return']
        s = res['std_return']
        l = res['mean_length']
        sr = res['success_rate']
        imp = (r - pid_r) / abs(pid_r) * 100 if pid_r != 0 else 0
        print(f"  {name:<15} {r:>8.1f} ± {s:<7.1f} {l:>8.0f} {sr:>9.0%} {imp:>+9.1f}%")

    # Save summary
    import json
    summary = {
        'config': args.config,
        'timesteps': args.timesteps,
        'seed': args.seed,
        'scale': args.scale,
        'pid': pid_result,
        'pure_ppo': pure_result,
        'res_ppo': res_result,
    }
    with open(base_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=float)

    print(f"\n  Results saved to: {base_dir}")


if __name__ == '__main__':
    main()
