"""
Matplotlib 初始状态可视化示例

展示如何使用 AUVVisualizer 绘制环境的初始状态，包括四个视图：
1. 3D 环境视图：地形、路径、障碍物、车辆
2. 俯视图 (XY)：海流场、路径投影
3. 侧视图 (XZ)：深度剖面
4. 信息面板：环境配置摘要

Usage:
    python matplotlib_initial_state_demo.py
    python matplotlib_initial_state_demo.py --task hover
    python matplotlib_initial_state_demo.py --task terrain_following --save
"""

import argparse
from pathlib import Path

import numpy as np


def demo_path_following():
    """路径跟踪任务初始状态可视化"""
    from gym_ocean.envs import PathFollowingEnv
    from gym_ocean.config import Config
    from gym_ocean.visualization import AUVVisualizer
    
    print("\n[1] PathFollowing 初始状态可视化")
    print("-" * 50)
    
    # 创建配置（复杂地形 + 中等海流）
    config = Config.from_yaml('path_following/default')
    config.env.terrain.preset = 'complex'
    if hasattr(config.env, 'current'):
        config.env.current.preset = 'moderate'
    
    # 创建环境
    env = PathFollowingEnv(env_config=config, render_mode=None)
    env.reset(seed=42)
    
    print(f"  任务: {env.task_name}")
    print(f"  路径航点: {len(env.path.waypoints)}")
    print(f"  障碍物数量: {len(env.obstacles)}")
    print(f"  地形深度: [{env.terrain.terrain_data.min():.0f}, {env.terrain.terrain_data.max():.0f}]m")
    
    # 使用 AUVVisualizer 绘制
    viz = AUVVisualizer()
    fig = viz.plot_initial_state(env, figsize=(16, 12))
    
    env.close()
    return fig, "path_following"


def demo_terrain_following():
    """地形跟踪任务初始状态可视化"""
    from gym_ocean.envs import TerrainFollowingEnv
    from gym_ocean.config import Config
    from gym_ocean.visualization import AUVVisualizer
    
    print("\n[2] TerrainFollowing 初始状态可视化")
    print("-" * 50)
    
    config = Config.from_yaml('terrain_following/default')
    
    env = TerrainFollowingEnv(env_config=config, render_mode=None)
    env.reset(seed=42)
    
    print(f"  任务: {env.task_name}")
    print(f"  路径航点: {len(env.path.waypoints) if env.path else 0}")
    print(f"  地形深度范围: [{env.terrain.terrain_data.min():.0f}, {env.terrain.terrain_data.max():.0f}]m")
    
    viz = AUVVisualizer()
    fig = viz.plot_initial_state(env, figsize=(16, 12))
    
    env.close()
    return fig, "terrain_following"


def demo_hover():
    """悬停任务初始状态可视化"""
    from gym_ocean.envs import HoverEnv
    from gym_ocean.config import Config
    from gym_ocean.visualization import AUVVisualizer
    
    print("\n[3] Hover 初始状态可视化")
    print("-" * 50)
    
    config = Config.from_yaml('hover/default')
    
    env = HoverEnv(env_config=config, render_mode=None)
    env.reset(seed=42)
    
    target = getattr(env, '_target_position', None)
    print(f"  任务: {env.task_name}")
    print(f"  目标位置: {target}")
    print(f"  车辆位置: {env.vehicle.position.round(1)}")
    
    viz = AUVVisualizer()
    fig = viz.plot_initial_state(env, figsize=(16, 12))
    
    env.close()
    return fig, "hover"


def demo_docking():
    """对接任务初始状态可视化"""
    from gym_ocean.envs import DockingEnv
    from gym_ocean.config import Config
    from gym_ocean.visualization import AUVVisualizer
    
    print("\n[4] Docking 初始状态可视化")
    print("-" * 50)
    
    config = Config.from_yaml('docking/default')
    
    env = DockingEnv(env_config=config, render_mode=None)
    env.reset(seed=42)
    
    print(f"  任务: {env.task_name}")
    print(f"  对接站位置: {getattr(env, '_dock_position', 'N/A')}")
    print(f"  车辆位置: {env.vehicle.position.round(1)}")
    
    viz = AUVVisualizer()
    fig = viz.plot_initial_state(env, figsize=(16, 12))
    
    env.close()
    return fig, "docking"


def main():
    import matplotlib.pyplot as plt
    
    parser = argparse.ArgumentParser(description='Matplotlib 初始状态可视化示例')
    parser.add_argument('--task', type=str, default='all',
                        choices=['all', 'path_following', 'terrain_following', 'hover', 'docking'],
                        help='要演示的任务类型')
    parser.add_argument('--save', action='store_true', help='保存图片到 output 目录')
    args = parser.parse_args()
    
    print("=" * 60)
    print("Matplotlib 初始状态可视化示例")
    print("=" * 60)
    
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    
    # 任务映射
    demos = {
        'path_following': demo_path_following,
        'terrain_following': demo_terrain_following,
        'hover': demo_hover,
        'docking': demo_docking,
    }
    
    figures = []
    
    if args.task == 'all':
        for name, demo_func in demos.items():
            try:
                fig, task_name = demo_func()
                figures.append((fig, task_name))
                if args.save:
                    save_path = output_dir / f"initial_state_{task_name}.png"
                    fig.savefig(save_path, dpi=150, bbox_inches='tight')
                    print(f"  保存到: {save_path}")
            except Exception as e:
                print(f"  ✗ {name} 失败: {e}")
    else:
        demo_func = demos.get(args.task)
        if demo_func:
            fig, task_name = demo_func()
            figures.append((fig, task_name))
            if args.save:
                save_path = output_dir / f"initial_state_{task_name}.png"
                fig.savefig(save_path, dpi=150, bbox_inches='tight')
                print(f"  保存到: {save_path}")
    
    print("\n" + "=" * 60)
    print(f"✓ 完成！生成了 {len(figures)} 个可视化图表")
    print("=" * 60)
    
    if not args.save:
        print("\n>>> 显示图表，关闭窗口后结束...")
        plt.show()


if __name__ == "__main__":
    main()
