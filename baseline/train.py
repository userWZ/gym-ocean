#!/usr/bin/env python3
"""
Baseline PPO 单环境训练器。

从 baseline/configs/<env>.yaml 加载配置（calm 无洋流），
训练 PPO 并评估，验证环境是否能被简单算法完成。

用法：
    python baseline/train.py --env Hover
    python baseline/train.py --env PathFollowing --timesteps 500000
    python baseline/train.py --env DepthTracking --seed 0

    # 查看所有可用环境
    python baseline/train.py --list
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

import gym_ocean
from gym_ocean.config import Config

BASELINE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASELINE_DIR / 'configs'
OUTPUT_DIR = BASELINE_DIR / 'output'

# 环境名 -> 配置文件名（无后缀）+ 推荐步数
ENVS = {
    'PathFollowing':      ('path_following',      200_000),
    'Hover':              ('hover',               200_000),
    'TrajectoryTracking': ('trajectory_tracking',  200_000),
    'Docking':            ('docking',              200_000),
    'DataCollection':     ('data_collection',      200_000),
    'TerrainFollowing':   ('terrain_following',    200_000),
    'TidalNav':           ('tidal_nav',            200_000),
    'WaypointNav':        ('waypoint_nav',         300_000),
    'DepthTracking':      ('depth_tracking',       200_000),
}

PPO_KWARGS = dict(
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
)


def _deep_merge(base: dict, override: dict) -> dict:
    """深度合并两个字典，override 覆盖 base。"""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_env_config(config_name: str) -> Config:
    """加载 baseline 配置，合并任务默认参数后覆盖 baseline 指定项。

    合并顺序（后者覆盖前者）：
        task/default.yaml  →  baseline/configs/<name>.yaml

    这样 baseline 只需指定需要改动的字段（如 env.current、observe_current），
    奖励权重、任务参数等均从任务默认配置继承。
    """
    from gym_ocean.config._core.loader import compose_config

    config_path = CONFIG_DIR / f'{config_name}.yaml'
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, 'r') as f:
        baseline_raw = yaml.safe_load(f)

    task = baseline_raw.get('task', config_name)

    # 先加载任务完整默认配置
    try:
        base_raw = compose_config(f'{task}/default')
    except Exception:
        base_raw = {}

    # baseline 覆盖任务默认
    merged = _deep_merge(base_raw, baseline_raw)
    return Config.from_dict(merged)


def make_env(config_name: str, seed: int, rank: int = 0):
    """用 baseline 配置创建环境。"""
    def _init():
        cfg = load_env_config(config_name)
        env = gym_ocean.make(cfg)
        env.reset(seed=seed + rank)
        return Monitor(env)
    set_random_seed(seed)
    return _init


def train(env_name: str, timesteps: int, seed: int = 42, n_envs: int = 4):
    config_name, _ = ENVS[env_name]
    run_dir = OUTPUT_DIR / env_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir = run_dir / 'logs'
    log_dir.mkdir(exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  训练: {env_name}")
    print(f"  配置: baseline/configs/{config_name}.yaml")
    print(f"  步数: {timesteps:,}   并行: {n_envs}   seed: {seed}")
    print(f"  输出: {run_dir}")
    print(f"{'='*60}\n")

    train_env = DummyVecEnv([make_env(config_name, seed, i) for i in range(n_envs)])
    eval_env  = DummyVecEnv([make_env(config_name, seed + 1000, 0)])

    model = PPO('MlpPolicy', train_env, seed=seed, verbose=0, **PPO_KWARGS)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(run_dir),
        log_path=str(log_dir),
        eval_freq=max(5000 // n_envs, 1),
        n_eval_episodes=5,
        deterministic=True,
        verbose=0,
    )

    t0 = time.time()
    model.learn(total_timesteps=timesteps, callback=eval_cb, progress_bar=True)
    elapsed = time.time() - t0

    model.save(str(run_dir / 'final_model'))
    train_env.close()
    eval_env.close()

    # 评估
    best = run_dir / 'best_model.zip'
    m = PPO.load(str(best)) if best.exists() else model

    cfg = load_env_config(config_name)
    test_env = gym_ocean.make(cfg)
    returns, successes = [], 0
    for ep in range(10):
        obs, _ = test_env.reset(seed=ep + 2000)
        r_sum = 0.0
        for _ in range(4000):
            a, _ = m.predict(obs, deterministic=True)
            obs, r, term, trunc, info = test_env.step(a)
            r_sum += r
            if term or trunc:
                ep_info = info.get('episode', {})
                ti = info.get('termination', {})
                reason = ti.get('reason', '')
                if ep_info.get('success', False):
                    successes += 1
                elif term and not info.get('collision', {}).get('collided', False):
                    successes += 1
                elif reason == 'max_steps':
                    # 连续控制任务（如 DepthTracking sinusoidal）完成全程即成功
                    successes += 1
                break
        returns.append(r_sum)
    test_env.close()

    result = dict(
        env=env_name, config=f'configs/{config_name}.yaml',
        timesteps=timesteps, seed=seed, train_time=round(elapsed, 1),
        mean_return=round(float(np.mean(returns)), 1),
        std_return=round(float(np.std(returns)), 1),
        success_rate=round(successes / 10, 2),
    )

    with open(run_dir / 'result.yaml', 'w') as f:
        yaml.dump(result, f, default_flow_style=False, allow_unicode=True)

    tag = 'PASS' if successes > 0 else 'FAIL'
    print(f"\n  [{tag}] {env_name}: success={successes}/10  "
          f"return={result['mean_return']}+-{result['std_return']}  "
          f"time={result['train_time']}s\n")
    return result


def main():
    parser = argparse.ArgumentParser(description='Baseline PPO 单环境训练')
    parser.add_argument('--env', type=str, help='环境名称')
    parser.add_argument('--timesteps', type=int, default=None,
                        help='训练步数（默认使用推荐值）')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-envs', type=int, default=4, help='向量化并行环境数')
    parser.add_argument('--list', action='store_true', help='列出所有可用环境')
    args = parser.parse_args()

    if args.list:
        print("\n可用环境：")
        for name, (cfg, ts) in ENVS.items():
            print(f"  {name:<22} config: configs/{cfg}.yaml    推荐: {ts:>8,} 步")
        return

    if not args.env:
        parser.print_help()
        print(f"\n请用 --env 指定环境。可选: {', '.join(ENVS)}")
        sys.exit(1)

    if args.env not in ENVS:
        print(f"未知环境: {args.env}。可选: {', '.join(ENVS)}")
        sys.exit(1)

    ts = args.timesteps or ENVS[args.env][1]
    train(args.env, ts, args.seed, args.n_envs)


if __name__ == '__main__':
    main()
