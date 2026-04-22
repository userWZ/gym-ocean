#!/usr/bin/env python3
"""
演示：经典控制器逐步控制 TerrainFollowingEnv

展示如何将 PID 控制器接入环境，实现逐步控制，并可视化结果。

Usage:
    python algorithms/baseline/classical/terrain_following/demo.py
    python algorithms/baseline/classical/terrain_following/demo.py --render
    python algorithms/baseline/classical/terrain_following/demo.py --episodes 5 --verbose
    python algorithms/baseline/classical/terrain_following/demo.py --save-plots --output-dir ./results
"""

import argparse
import sys
from pathlib import Path

import numpy as np

# Add project root to path
project_root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(project_root))

from gym_ocean.envs.terrain_following import TerrainFollowingEnv
from gym_ocean.visualization import AUVVisualizer
from algorithms.baseline.classical.terrain_following.pid import PIDController


def run_demo(args):
    """运行控制器演示。"""
    print("=" * 60)
    print("Terrain Following PID Controller Demo")
    print("=" * 60)

    # 创建环境
    env = TerrainFollowingEnv()
    print(f"Environment: {env.task_name}")
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")

    # 创建控制器
    controller = PIDController(
        Kp_speed=0.8,
        Kp_heading=0.6,
        Kp_pitch=0.6,
        use_clearance_control=args.clearance_control,
    )
    print(f"Controller: PID (clearance_control={args.clearance_control})")
    
    # 创建可视化器
    viz = AUVVisualizer()
    
    # 准备输出目录
    output_path = None
    if args.save_plots and args.output_dir:
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {output_path}")
    
    print("=" * 60)

    all_rewards = []
    all_lengths = []
    all_successes = []

    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        controller.reset()
        viz.reset()  # 重置可视化器

        done = False
        episode_reward = 0.0
        step = 0

        if args.verbose:
            print(f"\n--- Episode {ep + 1} ---")
            print(f"Target clearance: {env._target_clearance:.1f} m")
            print(f"Path length: {env.path.length:.1f} m")

        while not done:
            # ===== 核心：控制器逐步计算动作 =====
            action = controller.get_action(env)

            # 执行动作
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # 更新可视化器数据
            viz.update(env, action)

            episode_reward += reward
            step += 1

            # 显示详细信息
            if args.verbose and step % 50 == 0:
                pf = getattr(env, 'tracker', None) or getattr(env, 'path_follower', None)
                clearance = env._compute_clearance()
                print(f"  Step {step:4d}: "
                      f"reward={reward:+.2f}, "
                      f"heading_err={np.degrees(pf.heading_error):+5.1f}°, "
                      f"pitch_err={np.degrees(pf.pitch_error):+5.1f}°, "
                      f"clearance={clearance:.1f}m, "
                      f"action=[{action[0]:.2f}, {action[1]:+.2f}, {action[2]:+.2f}]")

            if args.render:
                env.render()

        # Episode 结束
        success = terminated  # terminated = success
        all_rewards.append(episode_reward)
        all_lengths.append(step)
        all_successes.append(success)

        # 获取终止信息
        status = "SUCCESS ✓" if success else "FAIL ✗"
        termination_info = env.get_termination_info() if hasattr(env, 'get_termination_info') else {}
        reason = termination_info.get('reason', 'unknown')
        details = termination_info.get('details', {})

        print(f"Episode {ep + 1:3d}: {status}, "
              f"reward={episode_reward:8.2f}, "
              f"steps={step:4d}, "
              f"reason={reason}")
        
        # 保存可视化结果
        if args.save_plots and output_path:
            episode_dir = output_path / f"episode_{ep + 1}"
            episode_dir.mkdir(exist_ok=True)
            
            # 绘制并保存结果图
            viz.plot_rollout_results(
                save_dir=str(episode_dir),
                show=args.show_plots,
                termination_reason=reason,
                termination_details=details,
                is_success=success,
            )
            print(f"  Plots saved to: {episode_dir}")

    env.close()

    # 汇总统计
    print("\n" + "=" * 60)
    print("Summary Statistics")
    print("=" * 60)
    print(f"Episodes:     {args.episodes}")
    print(f"Success Rate: {np.mean(all_successes) * 100:.1f}%")
    print(f"Mean Reward:  {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    print(f"Mean Length:  {np.mean(all_lengths):.1f} ± {np.std(all_lengths):.1f}")
    print("=" * 60)
    
    return {
        'success_rate': np.mean(all_successes),
        'mean_reward': np.mean(all_rewards),
        'std_reward': np.std(all_rewards),
        'mean_length': np.mean(all_lengths),
    }


def main():
    parser = argparse.ArgumentParser(description='Terrain Following PID Demo')
    parser.add_argument('--episodes', type=int, default=3, help='Number of episodes')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--render', action='store_true', help='Render environment')
    parser.add_argument('--verbose', action='store_true', help='Show step details')
    parser.add_argument('--clearance-control', action='store_true', 
                        help='Use direct clearance control instead of path pitch')
    parser.add_argument('--save-plots', action='store_true', 
                        help='Save visualization plots')
    parser.add_argument('--show-plots', action='store_true',
                        help='Display plots interactively')
    parser.add_argument('--output-dir', type=str, default='./classical_results/terrain_following',
                        help='Output directory for plots')

    args = parser.parse_args()
    run_demo(args)


if __name__ == '__main__':
    main()
