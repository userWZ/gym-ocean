#!/usr/bin/env python3
"""
Baseline 模型评估器（加载 baseline/configs/ 配置）。

用法：
    python algorithms/baseline/evaluate_single.py --env Hover
    python algorithms/baseline/evaluate_single.py --all
    python algorithms/baseline/evaluate_single.py --all --episodes 20
    python algorithms/baseline/evaluate_single.py --env PathFollowing --viz
    python algorithms/baseline/evaluate_single.py --all --viz
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

import matplotlib
matplotlib.use('Agg')

from stable_baselines3 import PPO
import gym_ocean
from gym_ocean.config import Config
from gym_ocean.visualization import AUVVisualizer

BASELINE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASELINE_DIR / 'configs' / 'envs'
OUTPUT_DIR = BASELINE_DIR / 'output'
RESULT_DIR = BASELINE_DIR / 'result'

ENVS = {
    'PathFollowing':      'path_following',
    'Hover':              'hover',
    'TrajectoryTracking': 'trajectory_tracking',
    'Docking':            'docking',
    'DataCollection':     'data_collection',
    'TerrainFollowing':   'terrain_following',
    'TidalNav':           'tidal_nav',
    'WaypointNav':        'waypoint_nav',
    'DepthTracking':      'depth_tracking',
}


def _deep_merge(base: dict, override: dict) -> dict:
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_cfg(config_name: str) -> Config:
    from gym_ocean.config._core.loader import compose_config
    with open(CONFIG_DIR / f'{config_name}.yaml') as f:
        baseline_raw = yaml.safe_load(f)
    task = baseline_raw.get('task', config_name)
    try:
        base_raw = compose_config(f'{task}/default')
    except Exception:
        base_raw = {}
    return Config.from_dict(_deep_merge(base_raw, baseline_raw))


def run_policy(env, model, n_episodes):
    returns, lengths, successes = [], [], 0
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep + 3000)
        r_sum, steps = 0.0, 0
        for _ in range(4000):
            a = model.predict(obs, deterministic=True)[0] if model else env.action_space.sample()
            obs, r, term, trunc, info = env.step(a)
            r_sum += r
            steps += 1
            if term or trunc:
                ep_info = info.get('episode', {})
                if ep_info.get('success', False):
                    successes += 1
                break
        returns.append(r_sum)
        lengths.append(steps)
    return returns, lengths, successes


def visualize_one(env_name: str, model, cfg: Config):
    """用 AUVVisualizer 对单个环境跑一个 episode 并生成完整分析图表。"""
    env = gym_ocean.make(cfg)
    viz = AUVVisualizer()

    obs, _ = env.reset(seed=42)

    save_dir = str(RESULT_DIR / 'figures' / env_name)
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fig = viz.plot_initial_state(env, save_path=f'{save_dir}/initial_state.png')
    import matplotlib.pyplot as plt
    plt.close(fig)

    term, trunc, info = False, False, {}
    for step in range(5000):
        a, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        viz.update(env, a)
        if term or trunc:
            break

    termination_info = info.get('termination', {})
    ep_info = info.get('episode', {})
    figures = viz.plot_rollout_results(
        save_dir=save_dir,
        show=False,
        termination_reason=termination_info.get('reason', 'max_steps' if trunc else 'unknown'),
        termination_details=termination_info,
        is_success=ep_info.get('success', False),
    )

    for fig in figures.values():
        plt.close(fig)

    env.close()
    print(f"    可视化完成 → {save_dir}/ ({len(figures)} 张图表)")


def evaluate_one(env_name: str, n_episodes: int = 10, viz: bool = False):
    config_name = ENVS[env_name]
    best = OUTPUT_DIR / env_name / 'best_model.zip'
    final = OUTPUT_DIR / env_name / 'final_model.zip'
    model_path = best if best.exists() else final

    if not model_path.exists():
        print(f"  {env_name}: 无模型（先运行 python baseline/train.py --env {env_name}）")
        return None

    model = PPO.load(str(model_path))
    cfg = load_cfg(config_name)
    env = gym_ocean.make(cfg)

    model_obs = model.observation_space.shape
    env_obs = env.observation_space.shape
    if model_obs != env_obs:
        print(f"  {env_name}: 观测空间不匹配！模型={model_obs}, 环境={env_obs}")
        print(f"    请检查 baseline/configs/{config_name}.yaml 的传感器/观测配置")
        env.close()
        return None

    ppo_ret, ppo_len, ppo_succ = run_policy(env, model, n_episodes)
    rand_ret, _, _ = run_policy(env, None, n_episodes)
    env.close()

    result = dict(
        env=env_name, config=f'configs/{config_name}.yaml',
        ppo_return=round(float(np.mean(ppo_ret)), 1),
        ppo_std=round(float(np.std(ppo_ret)), 1),
        ppo_success=round(ppo_succ / n_episodes, 2),
        ppo_length=round(float(np.mean(ppo_len)), 0),
        random_return=round(float(np.mean(rand_ret)), 1),
        improvement=round(float(np.mean(ppo_ret)) - float(np.mean(rand_ret)), 1),
    )

    tag = 'PASS' if ppo_succ > 0 else 'FAIL'
    print(f"  [{tag}] {env_name:<22} success={result['ppo_success']:.0%}  "
          f"PPO={result['ppo_return']:>8.1f}  Random={result['random_return']:>8.1f}  "
          f"Delta={result['improvement']:>+8.1f}  steps={result['ppo_length']:.0f}")

    if viz:
        visualize_one(env_name, model, cfg)

    return result


def main():
    parser = argparse.ArgumentParser(description='Baseline 模型评估')
    parser.add_argument('--env', type=str)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--viz', action='store_true',
                        help='使用 AUVVisualizer 生成 rollout 分析图表')
    args = parser.parse_args()

    if not args.env and not args.all:
        parser.print_help()
        print(f"\n请用 --env 或 --all。可选: {', '.join(ENVS)}")
        sys.exit(1)

    keys = list(ENVS) if args.all else [args.env]
    print(f"\n{'='*75}")
    print(f"  Baseline PPO 评估（{args.episodes} episodes, calm 无洋流）")
    if args.viz:
        print(f"  📊 可视化模式：将生成 rollout 分析图表")
    print(f"{'='*75}")

    results = []
    for k in keys:
        if ENVS.get(k) is None:
            print(f"  未知环境: {k}，可选: {', '.join(ENVS)}")
            continue
        r = evaluate_one(k, args.episodes, viz=args.viz)
        if r:
            results.append(r)

    if results:
        n_pass = sum(1 for r in results if r['ppo_success'] > 0)
        print(f"{'='*75}")
        print(f"  可完成任务: {n_pass}/{len(results)}")
        print(f"{'='*75}\n")
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        with open(RESULT_DIR / 'evaluation.yaml', 'w') as f:
            yaml.dump(results, f, default_flow_style=False, allow_unicode=True)


if __name__ == '__main__':
    main()
