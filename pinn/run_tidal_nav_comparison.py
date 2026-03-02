"""
TidalNavEnv 对比实验：全知 / PINN / 盲飞 三种模式

用法：
    # 快速验证（随机 agent，检查奖励分布）
    conda run -n auv-sb3 python pinn/run_tidal_nav_comparison.py --mode smoke

    # 全知模式训练（理论上界）
    conda run -n auv-sb3 python pinn/run_tidal_nav_comparison.py --mode train --agent omniscient

    # PINN 感知模式训练
    conda run -n auv-sb3 python pinn/run_tidal_nav_comparison.py --mode train --agent pinn \
        --checkpoint pinn/checkpoints/exp_A_final.pt

    # 盲飞模式训练（不观测洋流）
    conda run -n auv-sb3 python pinn/run_tidal_nav_comparison.py --mode train --agent blind

    # 三模式评估对比
    conda run -n auv-sb3 python pinn/run_tidal_nav_comparison.py --mode eval
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# SB3
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor

# 项目
from gym_ocean.envs.tidal_nav import TidalNavEnv
from gym_ocean.config import Config


# ------------------------------------------------------------------
# 工具函数
# ------------------------------------------------------------------

CHECKPOINT_PATH = "pinn/checkpoints/exp_A_final.pt"
RESULTS_DIR = Path("pinn/results/tidal_nav")
MODELS_DIR = RESULTS_DIR / "models"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def make_env(agent_mode: str, pinn_checkpoint: str = CHECKPOINT_PATH) -> TidalNavEnv:
    """
    根据模式创建环境。

    agent_mode:
        - 'omniscient': 直接读取真实洋流（全知，理论上界）
        - 'pinn':        机载 PINN 估计洋流（现实场景）
        - 'blind':       不观测洋流（下界）
    """
    # 加载任务专属配置（包含正确的 enabled_rewards 和 reward_weights）
    cfg = Config.from_yaml('tidal_nav/default')
    cfg.observe_current = (agent_mode != 'blind')

    env = TidalNavEnv(env_config=cfg)

    if agent_mode == 'pinn':
        env.enable_pinn_sensing(
            checkpoint_path=pinn_checkpoint,
            device='cpu',
            update_interval=50,
        )
    return env


# ------------------------------------------------------------------
# 奖励统计回调
# ------------------------------------------------------------------

class EpisodeStatsCallback(BaseCallback):
    """记录每个 episode 的关键指标。"""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.success_count = 0
        self.total_episodes = 0

    def _on_step(self) -> bool:
        for info in self.locals.get('infos', []):
            if 'episode' in info:
                ep = info['episode']
                self.episode_rewards.append(ep['r'])
                self.episode_lengths.append(ep['l'])
                self.total_episodes += 1
                # 成功 = terminated（到达目标）而非 truncated
                if info.get('TimeLimit.truncated') is False and ep['r'] > 40:
                    self.success_count += 1
        return True

    @property
    def success_rate(self) -> float:
        return self.success_count / max(self.total_episodes, 1)


# ------------------------------------------------------------------
# 冒烟测试（随机 agent）
# ------------------------------------------------------------------

def run_smoke_test(n_episodes: int = 10):
    """随机 agent 跑三种模式，检查奖励信号是否合理。"""
    print("=" * 60)
    print("冒烟测试（随机 agent × 200步）")
    print("=" * 60)

    for mode in ['blind', 'omniscient', 'pinn']:
        env = make_env(mode)
        rewards = []
        for ep in range(n_episodes):
            obs, info = env.reset(seed=ep)
            ep_r = 0.0
            for _ in range(200):
                obs, r, term, trunc, _ = env.step(env.action_space.sample())
                ep_r += r
                if term or trunc:
                    break
            rewards.append(ep_r)
        env.close()

        print(f"  [{mode:>12}] 平均奖励={np.mean(rewards):.2f} ± {np.std(rewards):.2f}")

    print()


# ------------------------------------------------------------------
# 训练
# ------------------------------------------------------------------

def train_agent(
    agent_mode: str,
    total_timesteps: int = 200_000,
    pinn_checkpoint: str = CHECKPOINT_PATH,
    n_envs: int = 4,
) -> PPO:
    """训练指定模式的 PPO agent。"""
    print(f"\n{'='*60}")
    print(f"训练 [{agent_mode}] 模式  ({total_timesteps:,} 步)")
    print(f"{'='*60}")

    def _make():
        env = make_env(agent_mode, pinn_checkpoint)
        return Monitor(env)

    vec_env = make_vec_env(_make, n_envs=n_envs)

    # PPO 超参
    model = PPO(
        'MlpPolicy',
        vec_env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log=str(RESULTS_DIR / "tb"),
    )

    callback = EpisodeStatsCallback()
    t0 = time.time()
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        tb_log_name=agent_mode,
        reset_num_timesteps=True,
    )
    elapsed = time.time() - t0

    save_path = str(MODELS_DIR / f"ppo_{agent_mode}")
    model.save(save_path)

    print(f"\n训练完成（用时 {elapsed/60:.1f} min）")
    print(f"  成功率（训练期间）: {callback.success_rate*100:.1f}%")
    print(f"  最近 50 ep 平均奖励: {np.mean(callback.episode_rewards[-50:]):.2f}")
    print(f"  模型已保存: {save_path}.zip")

    vec_env.close()
    return model


# ------------------------------------------------------------------
# 评估
# ------------------------------------------------------------------

def evaluate_agent(
    agent_mode: str,
    n_episodes: int = 100,
    pinn_checkpoint: str = CHECKPOINT_PATH,
) -> dict:
    """加载并评估指定模式的 agent。"""
    model_path = str(MODELS_DIR / f"ppo_{agent_mode}.zip")
    if not os.path.exists(model_path):
        print(f"  [{agent_mode}] 模型不存在，跳过: {model_path}")
        return {}

    model = PPO.load(model_path)
    env = make_env(agent_mode, pinn_checkpoint)

    rewards, lengths, successes = [], [], []
    current_assists = []  # 洋流助力分量统计

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep + 1000)
        ep_r, ep_steps, ep_assist = 0.0, 0, 0.0
        terminated = False

        for step in range(2000):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            ep_r += r
            ep_steps += 1
            ep_assist += float(info.get('rewards', {}).get('current_assist', 0.0))

            if term or trunc:
                terminated = term
                break

        rewards.append(ep_r)
        lengths.append(ep_steps)
        successes.append(float(terminated))
        current_assists.append(ep_assist / max(ep_steps, 1))

    env.close()

    results = {
        'mode': agent_mode,
        'success_rate': np.mean(successes),
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'mean_steps': np.mean(lengths),
        'mean_current_assist': np.mean(current_assists),
    }

    print(f"  [{agent_mode:>12}] "
          f"成功率={results['success_rate']*100:.1f}%  "
          f"奖励={results['mean_reward']:.1f}±{results['std_reward']:.1f}  "
          f"步数={results['mean_steps']:.0f}  "
          f"洋流助力={results['mean_current_assist']:.3f}")

    return results


def run_evaluation(modes: list, pinn_checkpoint: str = CHECKPOINT_PATH):
    """对比评估所有模式，输出表格和图表。"""
    print(f"\n{'='*60}")
    print(f"评估对比（各 100 episodes）")
    print(f"{'='*60}")

    all_results = []
    for mode in modes:
        r = evaluate_agent(mode, pinn_checkpoint=pinn_checkpoint)
        if r:
            all_results.append(r)

    if len(all_results) < 2:
        print("可评估的模式不足，跳过图表生成")
        return

    # 生成对比图表
    _plot_comparison(all_results)
    print(f"\n图表已保存至: {RESULTS_DIR}/comparison.png")


def _plot_comparison(results: list):
    """生成三组对比柱状图。"""
    modes = [r['mode'] for r in results]
    colors = {'blind': '#e74c3c', 'omniscient': '#2ecc71', 'pinn': '#3498db'}
    bar_colors = [colors.get(m, '#95a5a6') for m in modes]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle('TidalNavEnv 三模式对比实验', fontsize=13, fontweight='bold')

    def _bar(ax, values, title, ylabel, fmt='.1f'):
        bars = ax.bar(modes, values, color=bar_colors, width=0.5, alpha=0.85)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_ylim(0, max(values) * 1.3 if max(values) > 0 else 1)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{v:{fmt}}', ha='center', va='bottom', fontsize=10)
        ax.tick_params(axis='x', labelsize=9)
        ax.spines[['top', 'right']].set_visible(False)

    _bar(axes[0], [r['success_rate'] * 100 for r in results],
         '到达成功率', '成功率 (%)', '.1f')

    _bar(axes[1], [r['mean_steps'] for r in results],
         '平均到达步数（越少越好）', '步数', '.0f')

    # 洋流助力（可为负，限制在 0 以上显示绝对值）
    assist_vals = [max(r['mean_current_assist'], 0) for r in results]
    _bar(axes[2], assist_vals,
         '洋流助力均值', '流速正向分量 (m/s)', '.3f')

    plt.tight_layout()
    plt.savefig(str(RESULTS_DIR / 'comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()


# ------------------------------------------------------------------
# 入口
# ------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="TidalNavEnv 对比实验")
    parser.add_argument('--mode', choices=['smoke', 'train', 'eval', 'all'],
                        default='smoke', help='运行模式')
    parser.add_argument('--agent', choices=['blind', 'omniscient', 'pinn'],
                        default='omniscient', help='训练的 agent 模式（仅 train 时用）')
    parser.add_argument('--checkpoint', default=CHECKPOINT_PATH,
                        help='PINN 检查点路径')
    parser.add_argument('--timesteps', type=int, default=200_000,
                        help='训练总步数')
    parser.add_argument('--n_envs', type=int, default=4,
                        help='并行环境数')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    if args.mode == 'smoke':
        run_smoke_test()

    elif args.mode == 'train':
        train_agent(
            agent_mode=args.agent,
            total_timesteps=args.timesteps,
            pinn_checkpoint=args.checkpoint,
            n_envs=args.n_envs,
        )

    elif args.mode == 'eval':
        run_evaluation(
            modes=['blind', 'omniscient', 'pinn'],
            pinn_checkpoint=args.checkpoint,
        )

    elif args.mode == 'all':
        run_smoke_test()
        for agent in ['blind', 'omniscient', 'pinn']:
            train_agent(
                agent_mode=agent,
                total_timesteps=args.timesteps,
                pinn_checkpoint=args.checkpoint,
                n_envs=args.n_envs,
            )
        run_evaluation(
            modes=['blind', 'omniscient', 'pinn'],
            pinn_checkpoint=args.checkpoint,
        )
