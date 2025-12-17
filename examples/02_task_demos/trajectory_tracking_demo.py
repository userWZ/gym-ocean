"""
TrajectoryTracking 任务可视化 Demo

展示轨迹跟踪任务的 PyVista 3D 渲染效果。

Usage:
    python trajectory_tracking_demo.py                 # 使用默认配置
    python trajectory_tracking_demo.py -c default      # 使用 trajectory_tracking/default 配置
"""

import argparse
import numpy as np
from pathlib import Path

from gym_ocean.envs import TrajectoryTrackingEnv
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
        print(f"  trajectory_duration: {getattr(tc, 'trajectory_duration', 'N/A')}")
        if hasattr(tc, 'path') and tc.path:
            p = tc.path
            print(f"  path.type: {getattr(p, 'type', 'N/A')}")
            print(f"  path.n_waypoints: {getattr(p, 'n_waypoints', 'N/A')}")
    
    if hasattr(config, 'rewards') and config.rewards:
        print(f"\n[rewards]: {config.rewards}")
    
    print("-" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description='TrajectoryTracking 任务可视化 Demo')
    parser.add_argument('-c', '--config', type=str, default=None,
                        help='配置路径 (例如: default)')
    args = parser.parse_args()
    
    print("=" * 60)
    print("TrajectoryTracking Task Visualization Demo")
    print("=" * 60)
    print()

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    # 加载配置
    if args.config:
        config_path = f"trajectory_tracking/{args.config}"
        print(f"使用配置: {config_path}")
        config = Config.from_yaml(config_path)
    else:
        print("使用默认配置 (complex 地形)")
        config = Config.from_yaml('trajectory_tracking/default')
        config.env.terrain.preset = 'complex'
        config.env.ocean.preset = 'moderate'
    
    print_config(config)

    print("Creating TrajectoryTracking environment...")
    env = TrajectoryTrackingEnv(env_config=config, render_mode='pyvista')
    obs, info = env.reset(seed=42)

    task_info = info.get('task', {})
    print(f"Task: {env.task_name}")
    print(f"Trajectory duration: {task_info.get('trajectory_duration', 0):.1f}s")
    print(f"Terrain depth: [{env.terrain.terrain_data.min():.0f}, {env.terrain.terrain_data.max():.0f}]m")
    print(f"Vehicle position: {env.vehicle.position.round(1)}")
    print()

    print("Rendering initial state...")
    env.render()

    screenshot_path = output_dir / "trajectory_tracking.png"
    env.renderer.plotter.screenshot(str(screenshot_path))
    print(f"Screenshot saved: {screenshot_path}")

    print("\nRunning simulation...")
    for step in range(50):
        action = np.zeros(env.action_space.shape)
        obs, reward, terminated, truncated, step_info = env.step(action)
        if step % 10 == 0:
            env.render()
            task_info = step_info.get('task', {})
            print(f"  Step {step}: tracking_error={task_info.get('tracking_error', 0):.2f}m")
        if terminated or truncated:
            break

    final_path = output_dir / "trajectory_tracking_final.png"
    env.renderer.plotter.screenshot(str(final_path))
    print(f"Final screenshot saved: {final_path}")

    print("\n>>> 打开交互式 3D 窗口，关闭后结束...")
    env.renderer.plotter.show()

    env.close()
    print("\n✓ TrajectoryTracking demo completed!")


if __name__ == "__main__":
    main()
