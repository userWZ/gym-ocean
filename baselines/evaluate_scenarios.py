#!/usr/bin/env python3
"""
评估训练好的模型在不同场景上的表现

Usage:
    # 评估单个模型
    python baselines/evaluate_scenarios.py --model results/.../best_model.zip
    
    # 评估所有test场景
    python baselines/evaluate_scenarios.py --model-dir results/ --scenario-group tests
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np
import yaml
import time
import matplotlib.pyplot as plt

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO, SAC
from gym_ocean.config import create_env_from_config
from gym_ocean.utils.visualization.ocean_visualization import OceanEnvironmentVisualizer

SCENARIO_GROUPS = {
    'tests': [
        'path_following/tests/test_path',
        'path_following/tests/test_path_current',
        'path_following/tests/test_with_obstacle',
        'path_following/tests/horizontal_wall',
        'path_following/tests/vertical_wall',
    ],
    'curriculum': [
        'path_following/curriculum/beginner',
        'path_following/curriculum/intermediate',
        'path_following/curriculum/proficient',
        'path_following/curriculum/advanced',
        'path_following/curriculum/expert',
    ],
}


def evaluate_model(model, scenario: str, n_episodes: int = 10, seed: int = 0, 
                   render: bool = False, save_plots: bool = False, output_dir: str = None):
    """评估模型在单个场景上的表现"""
    env = create_env_from_config(scenario, render_mode='human' if render else None)
    
    all_rewards = []
    all_lengths = []
    successes = 0
    episode_trajectories = []  # 保存轨迹用于后续可视化
    
    for episode in range(n_episodes):
        obs, info = env.reset(seed=seed + episode)
        episode_reward = 0
        episode_length = 0
        done = False
        
        # 记录轨迹
        trajectory = {
            'positions': [],
            'path': env.path if hasattr(env, 'path') else None,
            'obstacles': env.obstacles if hasattr(env, 'obstacles') else None,
        }
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            
            # 记录位置
            if hasattr(env, 'vehicle'):
                trajectory['positions'].append(env.vehicle.position.copy())
            
            if render:
                env.render()
                time.sleep(0.05)
            episode_reward += reward
            episode_length += 1
            done = terminated or truncated
            if done:
                break
        
        trajectory['positions'] = np.array(trajectory['positions'])
        trajectory['reward'] = episode_reward
        trajectory['success'] = info.get('task', {}).get('success', False)
        episode_trajectories.append(trajectory)
        
        all_rewards.append(episode_reward)
        all_lengths.append(episode_length)
        
        # 检查是否成功（根据task status）
        if info.get('task', {}).get('success', False):
            successes += 1
    
    # 保存轨迹图
    if save_plots and output_dir and len(episode_trajectories) > 0:
        save_trajectory_plots(episode_trajectories, scenario, output_dir)
    
    env.close()
    
    return {
        'mean_reward': np.mean(all_rewards),
        'std_reward': np.std(all_rewards),
        'min_reward': np.min(all_rewards),
        'max_reward': np.max(all_rewards),
        'mean_length': np.mean(all_lengths),
        'success_rate': successes / n_episodes,
        'trajectories': episode_trajectories,
    }


def save_trajectory_plots(trajectories: List[Dict], scenario: str, output_dir: str):
    """保存轨迹可视化图"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 为每个episode生成3D轨迹图
    for i, traj in enumerate(trajectories):
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        
        # 绘制AUV轨迹
        positions = traj['positions']
        ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
                'r-', linewidth=2, label='AUV Trajectory', alpha=0.8)
        
        # 标记起点和终点
        ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2],
                  c='green', s=100, marker='o', label='Start')
        ax.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2],
                  c='red', s=100, marker='x', label='End')
        
        # 绘制参考路径
        if traj['path'] is not None:
            path = traj['path']
            if hasattr(path, 'length') and hasattr(path, 'us'):
                # QPMI路径
                u_samples = np.linspace(path.us[0], path.us[-1], 200)
                path_points = np.array([path(u) for u in u_samples])
                ax.plot(path_points[:, 0], path_points[:, 1], path_points[:, 2],
                       'g--', linewidth=2, label='Reference Path', alpha=0.6)
            elif hasattr(path, 'waypoints'):
                # 航点路径
                waypoints = np.array(path.waypoints)
                ax.plot(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2],
                       'g--', linewidth=2, label='Reference Path', alpha=0.6)
        
        # 绘制障碍物
        if traj['obstacles'] is not None and len(traj['obstacles']) > 0:
            for obs in traj['obstacles']:
                if hasattr(obs, 'center') and hasattr(obs, 'radius'):
                    # 球形障碍物
                    u = np.linspace(0, 2 * np.pi, 20)
                    v = np.linspace(0, np.pi, 20)
                    x = obs.center[0] + obs.radius * np.outer(np.cos(u), np.sin(v))
                    y = obs.center[1] + obs.radius * np.outer(np.sin(u), np.sin(v))
                    z = obs.center[2] + obs.radius * np.outer(np.ones(np.size(u)), np.cos(v))
                    ax.plot_surface(x, y, z, color='purple', alpha=0.3)
        
        # 设置标签和标题
        ax.set_xlabel('North (m)')
        ax.set_ylabel('East (m)')
        ax.set_zlabel('Depth (m)')
        success_str = "Success" if traj['success'] else "Failed"
        ax.set_title(f'{scenario} - Episode {i+1} ({success_str})\nReward: {traj["reward"]:.2f}')
        ax.legend()
        
        # 反转z轴（深度向下）
        ax.invert_zaxis()
        
        # 保存图像
        scenario_name = scenario.replace('/', '_')
        filename = f"{scenario_name}_episode_{i+1}.png"
        plt.savefig(output_path / filename, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  保存轨迹图: {filename}")


def main():
    parser = argparse.ArgumentParser(description='评估训练好的模型')
    parser.add_argument(
        '--model',
        type=str,
        help='模型文件路径 (.zip)'
    )
    parser.add_argument(
        '--model-dir',
        type=str,
        help='模型目录（自动查找best_model.zip）'
    )
    parser.add_argument(
        '--scenario',
        type=str,
        help='单个场景'
    )
    parser.add_argument(
        '--scenario-group',
        type=str,
        choices=list(SCENARIO_GROUPS.keys()),
        help='场景组'
    )
    parser.add_argument(
        '--n-episodes',
        type=int,
        default=10,
        help='每个场景评估的episode数'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子'
    )
    parser.add_argument(
        '--save-results',
        type=str,
        help='保存结果到YAML文件'
    )
    parser.add_argument(
        '--render',
        action='store_true',
        help='启用实时可视化渲染（动画）'
    )
    parser.add_argument(
        '--save-plots',
        action='store_true',
        help='保存轨迹图像（静态图）'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='evaluation_plots',
        help='轨迹图像保存目录'
    )
    
    args = parser.parse_args()
    
    # 加载模型
    if args.model:
        model_path = Path(args.model)
    elif args.model_dir:
        model_dir = Path(args.model_dir)
        model_path = model_dir / 'best_model.zip'
        if not model_path.exists():
            print(f"错误: 未找到 {model_path}")
            return
    else:
        print("错误: 必须指定 --model 或 --model-dir")
        return
    
    print(f"加载模型: {model_path}")
    
    # 尝试加载PPO或SAC
    try:
        model = PPO.load(str(model_path))
        algo = 'PPO'
    except:
        try:
            model = SAC.load(str(model_path))
            algo = 'SAC'
        except Exception as e:
            print(f"错误: 无法加载模型: {e}")
            return
    
    print(f"算法: {algo}\n")
    
    # 确定要评估的场景
    if args.scenario:
        scenarios = [args.scenario]
    elif args.scenario_group:
        scenarios = SCENARIO_GROUPS[args.scenario_group]
    else:
        print("错误: 必须指定 --scenario 或 --scenario-group")
        return
    
    # 评估
    print("=" * 70)
    print(f"评估 {len(scenarios)} 个场景")
    print("=" * 70)
    
    all_results = {}
    
    for i, scenario in enumerate(scenarios, 1):
        print(f"\n[{i}/{len(scenarios)}] 评估场景: {scenario}")
        print("-" * 70)
        
        results = evaluate_model(
            model, 
            scenario, 
            n_episodes=args.n_episodes,
            seed=args.seed,
            render=args.render,
            save_plots=args.save_plots,
            output_dir=args.output_dir
        )
        
        all_results[scenario] = results
        
        print(f"  平均奖励: {results['mean_reward']:8.2f} ± {results['std_reward']:.2f}")
        print(f"  奖励范围: [{results['min_reward']:8.2f}, {results['max_reward']:8.2f}]")
        print(f"  平均长度: {results['mean_length']:8.1f} steps")
        print(f"  成功率:   {results['success_rate']*100:6.1f}%")
    
    # 打印总结
    print("\n" + "=" * 70)
    print("评估总结")
    print("=" * 70)
    
    mean_rewards = [r['mean_reward'] for r in all_results.values()]
    success_rates = [r['success_rate'] for r in all_results.values()]
    
    print(f"\n整体表现:")
    print(f"  平均奖励: {np.mean(mean_rewards):.2f} ± {np.std(mean_rewards):.2f}")
    print(f"  平均成功率: {np.mean(success_rates)*100:.1f}%")
    
    print(f"\n各场景排名（按平均奖励）:")
    sorted_results = sorted(all_results.items(), key=lambda x: x[1]['mean_reward'], reverse=True)
    for i, (scenario, results) in enumerate(sorted_results, 1):
        status = "✅" if results['success_rate'] > 0.8 else "⚠️" if results['success_rate'] > 0.5 else "❌"
        print(f"  {i}. {status} {scenario:50s} {results['mean_reward']:8.2f} ({results['success_rate']*100:.0f}%)")
    
    # 保存结果
    if args.save_results:
        save_path = Path(args.save_results)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w') as f:
            yaml.dump({
                'model': str(model_path),
                'algorithm': algo,
                'n_episodes': args.n_episodes,
                'results': all_results,
                'summary': {
                    'mean_reward': float(np.mean(mean_rewards)),
                    'mean_success_rate': float(np.mean(success_rates)),
                }
            }, f)
        
        print(f"\n结果已保存到: {save_path}")
    
    print("=" * 70)


if __name__ == '__main__':
    main()

