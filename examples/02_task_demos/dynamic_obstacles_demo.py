"""
动态障碍物可视化 Demo

展示动态障碍物（不同运动模式）和岩石地形的 PyVista 3D 渲染效果。

Usage:
    python dynamic_obstacles_demo.py                              # 使用默认配置
    python dynamic_obstacles_demo.py -c benchmarks/performance    # 使用其他配置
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
    
    print(f"\n[env]")
    print(f"  terrain.preset: {config.env.terrain.preset}")
    print(f"  terrain.seafloor_z: {config.env.terrain.seafloor_z}")
    print(f"  ocean.preset: {config.env.ocean.preset}")
    
    if hasattr(config, 'task_config') and config.task_config:
        print(f"\n[task_config]")
        tc = config.task_config
        if hasattr(tc, 'path') and tc.path:
            p = tc.path
            print(f"  path.type: {getattr(p, 'type', 'N/A')}")
            print(f"  path.n_waypoints: {getattr(p, 'n_waypoints', 'N/A')}")
        if hasattr(tc, 'obstacles') and tc.obstacles:
            o = tc.obstacles
            print(f"  obstacles.preset: {getattr(o, 'preset', 'N/A')}")
            print(f"  obstacles.count: {getattr(o, 'count', 'N/A')}")
            print(f"  obstacles.moving: {getattr(o, 'moving', False)}")
            print(f"  obstacles.moving_ratio: {getattr(o, 'moving_ratio', 0)}")
    
    if hasattr(config, 'rewards') and config.rewards:
        print(f"\n[rewards]: {config.rewards}")
    
    print("-" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description='动态障碍物可视化 Demo')
    parser.add_argument('-c', '--config', type=str, default=None,
                        help='配置路径 (例如: benchmarks/performance)')
    args = parser.parse_args()
    
    print("=" * 60)
    print("Dynamic Obstacles Visualization Demo")
    print("=" * 60)
    print()

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    # 加载配置
    if args.config:
        config_path = f"path_following/{args.config}"
        print(f"使用配置: {config_path}")
        config = Config.from_yaml(config_path)
    else:
        print("使用默认配置 (dynamic_obstacles + complex 地形)")
        config = Config.from_yaml('path_following/benchmarks/dynamic_obstacles')
    
    # 确保使用复杂地形
    config.env.terrain.preset = 'complex'
    
    print_config(config)

    print("Creating environment with dynamic obstacles...")
    env = PathFollowingEnv(env_config=config, render_mode='pyvista')
    obs, info = env.reset(seed=46)

    # 统计障碍物类型
    pattern_counts = {}
    for obstacle in env.obstacles:
        pattern = getattr(obstacle, 'movement_pattern', None)
        name = pattern.value if pattern else 'static'
        pattern_counts[name] = pattern_counts.get(name, 0) + 1

    print(f"Task: {env.task_name}")
    print(f"Obstacles: {len(env.obstacles)}")
    for name, count in pattern_counts.items():
        print(f"  - {name}: {count}")
    print(f"Terrain depth: [{env.terrain.terrain_data.min():.0f}, {env.terrain.terrain_data.max():.0f}]m")
    print(f"Vehicle position: {env.vehicle.position.round(1)}")
    print()

    print("Rendering initial state...")
    env.render()
    
    screenshot_path = output_dir / "dynamic_obstacles.png"
    if env.renderer and hasattr(env.renderer, 'plotter') and env.renderer.plotter is not None:
        env.renderer.plotter.screenshot(str(screenshot_path))
        print(f"Screenshot saved: {screenshot_path}")
    
    print("\nRunning simulation...")
    for step in range(100):
        action = np.zeros(env.action_space.shape)
        obs, reward, terminated, truncated, step_info = env.step(action)
        
        if step % 20 == 0:
            env.render()
            if len(env.obstacles) > 0:
                print(f"  Step {step}: obstacle[0] at {env.obstacles[0].position[:2].round(1)}")
            else:
                print(f"  Step {step}: no obstacles")
        
        if terminated or truncated:
            break

    final_path = output_dir / "dynamic_obstacles_final.png"
    if env.renderer and hasattr(env.renderer, 'plotter') and env.renderer.plotter is not None:
        env.renderer.plotter.screenshot(str(final_path))
        print(f"Final screenshot saved: {final_path}")

        print("\n>>> 打开交互式 3D 窗口，关闭后结束...")
        env.renderer.plotter.show()

    env.close()
    print("\n✓ Dynamic obstacles demo completed!")


if __name__ == "__main__":
    main()
