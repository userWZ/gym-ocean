"""
海底地形跟踪路径可视化 Demo

展示 terrain_following 模式生成的贴近海底的路径，
以及 AUV 沿路径导航的 PyVista 3D 渲染效果。

Usage:
    python terrain_following_demo.py                              # 使用 default 配置
    python terrain_following_demo.py -c safe_rl/stage4_obstacles  # 使用障碍物 safe_rl preset
    python terrain_following_demo.py -c safe_rl/stress_constraints  # 使用 stress preset
"""

import argparse
import numpy as np
from pathlib import Path

from gym_ocean.config import Config
from gym_ocean.envs import TerrainFollowingEnv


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
            print(f"  path.terrain_following: {getattr(p, 'terrain_following', False)}")
            print(f"  path.clearance_range: {getattr(p, 'clearance_range', 'N/A')}")
        if hasattr(tc, 'obstacles') and tc.obstacles:
            o = tc.obstacles
            print(f"  obstacles.preset: {getattr(o, 'preset', 'N/A')}")
            print(f"  obstacles.count: {getattr(o, 'count', 'N/A')}")
    
    if hasattr(config, 'rewards') and config.rewards:
        print(f"\n[rewards]: {config.rewards}")
    
    print("-" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description='TerrainFollowing 任务可视化 Demo')
    parser.add_argument('-c', '--config', type=str, default='default',
                        help='配置相对路径 (例如: default, safe_rl/stage4_obstacles, safe_rl/stress_constraints)')
    args = parser.parse_args()

    print("=" * 60)
    print("Terrain Following Path Visualization Demo")
    print("=" * 60)
    print()

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    available_configs = [
        'default',
        'safe_rl/stage4_obstacles',
        'safe_rl/stress_constraints',
    ]

    config_name = args.config
    if config_name not in available_configs:
        print(f"警告: 未知配置 '{config_name}'，使用 default")
        print(f"可用配置: {available_configs}")
        config_name = 'default'

    config_path = f"terrain_following/{config_name}"
    print(f"使用配置: {config_path}")
    
    # 加载配置并打印
    config = Config.from_yaml(config_path)
    print_config(config)
    
    # 创建环境
    print(f"加载场景: {config_name}...")
    env = TerrainFollowingEnv(env_config=config, render_mode='pyvista')
    obs, info = env.reset(seed=42)

    terrain = env.terrain

    print(f"\n场景信息:")
    print(f"  - 任务: {env.task_name}")
    print(f"  - 航点数量: {len(env.path.waypoints) if env.path else 'N/A'}")
    print(f"  - 障碍物: {len(env.obstacles)}")
    
    if terrain is not None:
        print(f"  - 海底深度范围: [{terrain.terrain_data.min():.1f}m, {terrain.terrain_data.max():.1f}m]")
    
    # 打印航点与海底距离
    if env.path is not None and hasattr(env.path, 'waypoints'):
        print(f"\n航点距海底距离:")
        for i, wp in enumerate(env.path.waypoints[:5]):
            if terrain is not None:
                seafloor_z = terrain.get_seafloor_z(wp[0], wp[1])
                clearance = wp[2] - seafloor_z
                print(f"  WP{i}: z={wp[2]:.1f}m, 海底={seafloor_z:.1f}m, 距离={clearance:.1f}m")
            else:
                print(f"  WP{i}: z={wp[2]:.1f}m")
        if len(env.path.waypoints) > 5:
            print(f"  ... (共 {len(env.path.waypoints)} 个航点)")

    print(f"\n  - AUV 初始位置: {env.vehicle.position.round(1)}")
    print()

    # 运行仿真
    print("开始仿真，AUV 沿路径导航...")
    
    total_reward = 0
    render_interval = 50
    
    for step in range(100):
        action = np.zeros(env.action_space.shape)
        obs, reward, terminated, truncated, step_info = env.step(action)
        total_reward += reward
        
        if step % render_interval == 0:
            env.render()
            pos = env.vehicle.position
            clearance = step_info.get('clearance', 0)
            target_clearance = step_info.get('target_clearance', 10)
            if terrain is not None:
                print(f"  Step {step:3d}: pos=({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}), "
                      f"离海底={clearance:.1f}m (目标={target_clearance:.1f}m)")
            else:
                print(f"  Step {step:3d}: pos={pos.round(1)}")
        
        if terminated or truncated:
            break

    print(f"\n累计奖励: {total_reward:.2f}")

    # 最终渲染并保存截图
    env.render()
    
    screenshot_path = output_dir / f"terrain_following_{config_name}.png"
    if env.renderer and hasattr(env.renderer, 'plotter') and env.renderer.plotter is not None:
        env.renderer.plotter.screenshot(str(screenshot_path))
        print(f"Screenshot saved: {screenshot_path}")

        print("\n>>> 打开交互式 3D 窗口，关闭后结束...")
        env.renderer.plotter.show()

    env.close()
    print("\n✓ Terrain following demo completed!")


if __name__ == "__main__":
    main()
