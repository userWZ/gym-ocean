"""
DataCollection 任务可视化 Demo

展示数据采集任务的 PyVista 3D 渲染效果。

Usage:
    python data_collection_demo.py                 # 使用默认配置
    python data_collection_demo.py -c default      # 使用 data_collection/default 配置
"""

import argparse
import numpy as np
from pathlib import Path

from gym_ocean.envs import DataCollectionEnv
from gym_ocean.config import load_env_config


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
        if hasattr(tc, 'data_collection') and tc.data_collection:
            print(f"  data_collection.n_nodes: {tc.data_collection.get('n_nodes', 'N/A')}")
            print(f"  data_collection.collection_radius: {tc.data_collection.get('collection_radius', 'N/A')}")
    
    if hasattr(config, 'rewards') and config.rewards:
        print(f"\n[rewards]: {config.rewards}")
    
    print("-" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description='DataCollection 任务可视化 Demo')
    parser.add_argument('-c', '--config', type=str, default=None,
                        help='配置路径 (例如: default)')
    args = parser.parse_args()
    
    print("=" * 60)
    print("DataCollection Task Visualization Demo")
    print("=" * 60)
    print()

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    # 加载配置
    if args.config:
        config_path = f"data_collection/{args.config}"
        print(f"使用配置: {config_path}")
        config = load_env_config(config_path)
    else:
        print("使用默认配置 (complex 地形)")
        config = load_env_config('data_collection/default')
        config.env.terrain.preset = 'complex'
        config.env.ocean.preset = 'moderate'
    
    print_config(config)

    print("Creating DataCollection environment...")
    env = DataCollectionEnv(env_config=config, render_mode='pyvista')
    obs, info = env.reset(seed=42)

    task_info = info.get('task', {})
    print(f"Task: {env.task_name}")
    print(f"Sensor nodes: {task_info.get('total_nodes', 0)}")
    print(f"Target node: {task_info.get('target_node_idx')}")
    print(f"Terrain depth: [{env.terrain.terrain_data.min():.0f}, {env.terrain.terrain_data.max():.0f}]m")
    print(f"Vehicle position: {env.vehicle.position.round(1)}")
    print()

    print("Rendering initial state...")
    env.render()

    screenshot_path = output_dir / "data_collection.png"
    env.renderer.plotter.screenshot(str(screenshot_path))
    print(f"Screenshot saved: {screenshot_path}")

    print("\nRunning simulation...")
    for step in range(30):
        action = np.zeros(env.action_space.shape)
        obs, reward, terminated, truncated, step_info = env.step(action)
        if step % 10 == 0:
            env.render()
            task_info = step_info.get('task', {})
            print(f"  Step {step}: collected={task_info.get('collected_nodes', 0)}")
        if terminated or truncated:
            break

    final_path = output_dir / "data_collection_final.png"
    env.renderer.plotter.screenshot(str(final_path))
    print(f"Final screenshot saved: {final_path}")

    print("\n>>> 打开交互式 3D 窗口，关闭后结束...")
    env.renderer.plotter.show()

    env.close()
    print("\n✓ DataCollection demo completed!")


if __name__ == "__main__":
    main()
