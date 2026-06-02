"""
PathFollowing 任务可视化 Demo

展示路径跟踪任务的 PyVista 3D 渲染效果。

Usage:
    python path_following_demo.py                                    # 使用默认配置
    python path_following_demo.py -c benchmarks/obstacle_avoidance   # 使用障碍 benchmark
    python path_following_demo.py -c safe_rl/constrained_navigation  # 使用 safe_rl preset
"""

import argparse
import numpy as np
from pathlib import Path

from gym_ocean.envs import PathFollowingEnv
from gym_ocean.config import Config


def print_config(config):
    """打印配置信息"""
    print("\n" + "-" * 60)
    print("环境配置")
    print("-" * 60)
    
    # 环境配置
    print(f"\n[env]")
    print(f"  terrain.preset: {config.env.terrain.preset}")
    print(f"  terrain.seafloor_z: {config.env.terrain.seafloor_z}")
    print(f"  ocean.preset: {config.env.ocean.preset}")
    
    # 任务配置
    if hasattr(config, 'task_config') and config.task_config:
        print(f"\n[task_config]")
        tc = config.task_config
        if hasattr(tc, 'path') and tc.path:
            p = tc.path
            print(f"  path.type: {getattr(p, 'type', 'N/A')}")
            print(f"  path.n_waypoints: {getattr(p, 'n_waypoints', 'N/A')}")
            print(f"  path.depth_range: {getattr(p, 'depth_range', 'N/A')}")
            print(f"  path.spread: {getattr(p, 'spread', 'N/A')}")
        if hasattr(tc, 'obstacles') and tc.obstacles:
            o = tc.obstacles
            print(f"  obstacles.preset: {getattr(o, 'preset', 'N/A')}")
            print(f"  obstacles.count: {getattr(o, 'count', 'N/A')}")
            print(f"  obstacles.moving: {getattr(o, 'moving', False)}")
    
    # 奖励配置
    if hasattr(config, 'rewards') and config.rewards:
        print(f"\n[rewards]: {config.rewards}")
    if hasattr(config, 'reward_weights') and config.reward_weights:
        print(f"[reward_weights]: {config.reward_weights}")
    
    print("-" * 60 + "\n")



def main():
    parser = argparse.ArgumentParser(description='PathFollowing 任务可视化 Demo')
    parser.add_argument('-c', '--config', type=str, default=None,
                        help='配置相对路径 (例如: benchmarks/obstacle_avoidance, safe_rl/constrained_navigation)')
    args = parser.parse_args()
    
    print("=" * 60)
    print("PathFollowing Task Visualization Demo")
    print("=" * 60)
    print()

    # 创建输出目录
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    # 加载配置
    if args.config:
        config_path = f"path_following/{args.config}"
        print(f"使用配置: {config_path}")
        config = Config.from_yaml(config_path)
    else:
        print("使用默认配置 (complex 地形)")
        config = Config.from_yaml('path_following/default')
        config.env.terrain.preset = 'complex'
        config.env.ocean.preset = 'moderate'
    
    # 打印配置
    print_config(config)

    # 创建环境
    print("Creating PathFollowing environment...")
    env = PathFollowingEnv(env_config=config, render_mode='pyvista')
    obs, info = env.reset(seed=42)

    task_info = info.get('task', {})
    print(f"Task: {env.task_name}")
    print(f"Path waypoints: {len(env.path.waypoints) if env.path else 0}")
    print(f"Obstacles: {len(env.obstacles)}")
    print(f"Terrain depth: [{env.terrain.terrain_data.min():.0f}, {env.terrain.terrain_data.max():.0f}]m")
    print(f"Vehicle position: {env.vehicle.position.round(1)}")
    print()

    # 渲染初始状态
    print("Rendering initial state...")
    env.render()

    # 截图
    screenshot_path = output_dir / "path_following.png"
    env.renderer.plotter.screenshot(str(screenshot_path))
    print(f"Screenshot saved: {screenshot_path}")

    # 运行几步展示轨迹
    print("\nRunning simulation for trajectory visualization...")
    for step in range(50):
        action = np.zeros(env.action_space.shape)
        obs, reward, terminated, truncated, step_info = env.step(action)
        if step % 10 == 0:
            env.render()
        if terminated or truncated:
            break

    # 保存最终状态
    final_path = output_dir / "path_following_final.png"
    env.renderer.plotter.screenshot(str(final_path))
    print(f"Final screenshot saved: {final_path}")

    # 打开交互式 3D 窗口
    print("\n>>> 打开交互式 3D 窗口，关闭后结束...")
    env.renderer.plotter.show()

    env.close()
    print("\n✓ PathFollowing demo completed!")


if __name__ == "__main__":
    main()
