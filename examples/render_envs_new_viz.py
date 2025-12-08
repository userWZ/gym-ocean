"""
使用新可视化系统渲染所有任务环境

使用 gym_ocean/visualization/ 下的新可视化组件：
- OceanRenderer: 海面波浪、地形、洋流
- TaskVisualizer: 任务专用可视化器
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
import traceback


def render_with_new_viz(env_class, task_name, world_config=None, n_steps=30):
    """使用新可视化系统渲染环境"""
    
    from gym_ocean.visualization import (
        get_task_visualizer,
        OceanRenderer,
        VehicleRenderer,
    )
    from gym_ocean.visualization.components.recorder import EpisodeRecorder
    
    print(f"\n{'='*60}")
    print(f"渲染: {task_name}")
    print('='*60)
    
    try:
        # 创建环境
        kwargs = {'render_mode': None}  # 不使用内置渲染
        if world_config:
            kwargs['world'] = world_config
            
        env = env_class(**kwargs)
        obs, info = env.reset(seed=42)
        
        # 获取任务名称
        task_type = getattr(env, 'task', 'path_following')
        if hasattr(env, '_task_name'):
            task_type = env._task_name
        elif 'DataCollection' in env_class.__name__:
            task_type = 'data_collection'
        elif 'Hover' in env_class.__name__:
            task_type = 'hover'
        elif 'Docking' in env_class.__name__:
            task_type = 'docking'
        elif 'TrajectoryTracking' in env_class.__name__:
            task_type = 'trajectory_tracking'
        elif 'AreaCoverage' in env_class.__name__:
            task_type = 'area_coverage'
        else:
            task_type = 'path_following'
        
        print(f"  任务类型: {task_type}")
        
        # 获取可视化器
        try:
            visualizer = get_task_visualizer(task_type)
        except Exception as e:
            print(f"  无法获取 {task_type} 可视化器: {e}")
            visualizer = get_task_visualizer('path_following')  # 回退
        
        # 创建 OceanRenderer
        ocean_renderer = OceanRenderer()
        
        # 收集轨迹数据
        positions = []
        attitudes = []
        
        vehicle = getattr(env, 'vehicle', None)
        if vehicle:
            positions.append(vehicle.position.copy())
            attitudes.append(vehicle.attitude.copy() if hasattr(vehicle, 'attitude') else np.zeros(3))
        
        # 执行仿真
        for step in range(n_steps):
            action = np.array([0.0, 0.0, 0.0])
            obs, reward, terminated, truncated, info = env.step(action)
            
            if vehicle:
                positions.append(vehicle.position.copy())
                attitudes.append(vehicle.attitude.copy() if hasattr(vehicle, 'attitude') else np.zeros(3))
            
            if terminated or truncated:
                print(f"  Episode 结束于 step {step}")
                break
        
        positions = np.array(positions)
        attitudes = np.array(attitudes)
        
        print(f"  轨迹长度: {len(positions)} 点")
        
        # 创建图像
        fig = plt.figure(figsize=(16, 10))
        
        # ======= 子图 1: 3D 场景 =======
        ax3d = fig.add_subplot(1, 2, 1, projection='3d')
        
        # 获取边界
        terrain = getattr(env, 'terrain', None)
        path = getattr(env, 'path', None)
        
        if terrain:
            x_bounds = (terrain.x_min, terrain.x_max)
            y_bounds = (terrain.y_min, terrain.y_max)
            z_bounds = (terrain.terrain_data.min(), 5)
        elif path and hasattr(path, 'waypoints'):
            wp = path.waypoints
            x_bounds = (wp[:, 0].min() - 20, wp[:, 0].max() + 20)
            y_bounds = (wp[:, 1].min() - 20, wp[:, 1].max() + 20)
            z_bounds = (-80, 5)
        else:
            x_bounds = (-50, 150)
            y_bounds = (-50, 100)
            z_bounds = (-80, 5)
        
        bounds = {'x': x_bounds, 'y': y_bounds, 'z': z_bounds}
        
        # 绘制海面波浪
        print("  绘制海面波浪...")
        try:
            ocean_renderer.draw_jonswap_wave_surface_3d(
                ax3d, bounds, t=n_steps * 0.1, resolution=1.5
            )
        except Exception as e:
            print(f"    波浪绘制失败: {e}")
        
        # 绘制地形
        if terrain:
            print(f"  绘制地形: [{terrain.terrain_data.min():.0f}, {terrain.terrain_data.max():.0f}]m")
            try:
                ocean_renderer.draw_terrain_3d(ax3d, terrain, bounds)
            except Exception as e:
                print(f"    地形绘制失败: {e}")
        
        # 绘制洋流
        current = getattr(env, 'current', None)
        if current:
            print("  绘制洋流场...")
            try:
                ocean_renderer.draw_current_field_3d(ax3d, current, bounds)
            except Exception as e:
                print(f"    洋流绘制失败: {e}")
        
        # 绘制障碍物
        obstacles = getattr(env, 'obstacles', [])
        if obstacles and len(obstacles) > 0:
            print(f"  绘制障碍物: {len(obstacles)} 个")
            try:
                for obs in obstacles:
                    pos = obs.position
                    r = obs.radius
                    # 绘制球体
                    u = np.linspace(0, 2 * np.pi, 15)
                    v = np.linspace(0, np.pi, 10)
                    x = pos[0] + r * np.outer(np.cos(u), np.sin(v))
                    y = pos[1] + r * np.outer(np.sin(u), np.sin(v))
                    z = -pos[2] + r * np.outer(np.ones_like(u), np.cos(v))
                    ax3d.plot_surface(x, y, z, color='purple', alpha=0.6)
            except Exception as e:
                print(f"    障碍物绘制失败: {e}")
        
        # 绘制路径
        if path and hasattr(path, 'waypoints'):
            wp = path.waypoints
            ax3d.plot(
                wp[:, 0], wp[:, 1], -wp[:, 2],
                'g--', linewidth=2, alpha=0.7, label='Reference Path'
            )
            ax3d.scatter(
                wp[:, 0], wp[:, 1], -wp[:, 2],
                c='green', s=50, marker='o', label='Waypoints'
            )
        
        # 绘制 AUV 轨迹
        if len(positions) > 1:
            ax3d.plot(
                positions[:, 0], positions[:, 1], -positions[:, 2],
                'b-', linewidth=2, label='AUV Trajectory'
            )
        
        # 绘制 AUV 当前位置
        if vehicle:
            pos = vehicle.position
            ax3d.scatter(
                pos[0], pos[1], -pos[2],
                c='red', s=150, marker='^', label='AUV', zorder=10
            )
        
        # 任务特定元素
        if task_type == 'data_collection' and hasattr(env, '_sensor_nodes'):
            print(f"  绘制传感器节点: {len(env._sensor_nodes)} 个")
            for i, node in enumerate(env._sensor_nodes):
                is_target = (i == getattr(env, '_target_node_idx', -1))
                color = 'red' if is_target else 'blue'
                marker = 'P' if is_target else 'o'
                ax3d.scatter(
                    node.position[0], node.position[1], -node.position[2],
                    c=color, s=100, marker=marker, alpha=0.8
                )
        
        if task_type == 'hover' and hasattr(env, 'target_position'):
            tp = env.target_position
            ax3d.scatter(
                tp[0], tp[1], -tp[2],
                c='gold', s=200, marker='*', label='Target'
            )
        
        if task_type == 'docking' and hasattr(env, '_docking_station'):
            ds = env._docking_station
            ax3d.scatter(
                ds.position[0], ds.position[1], -ds.position[2],
                c='purple', s=200, marker='s', label='Docking Station'
            )
        
        ax3d.set_xlabel('X (m)')
        ax3d.set_ylabel('Y (m)')
        ax3d.set_zlabel('Depth (m)')
        ax3d.set_title(f'{task_name}\n3D Scene with Terrain & Waves')
        ax3d.legend(loc='upper right', fontsize=8)
        ax3d.view_init(elev=25, azim=45)
        
        # ======= 子图 2: 俯视图 =======
        ax2d = fig.add_subplot(1, 2, 2)
        
        # 绘制地形等高线
        if terrain:
            X, Y, Z = terrain.get_terrain_grid()
            contour = ax2d.contourf(X, Y, Z, levels=20, cmap='terrain', alpha=0.6)
            ax2d.contour(X, Y, Z, levels=10, colors='black', linewidths=0.3, alpha=0.5)
            plt.colorbar(contour, ax=ax2d, label='Depth (m)', shrink=0.8)
        
        # 绘制障碍物
        for obs in obstacles:
            circle = plt.Circle(
                (obs.position[0], obs.position[1]),
                obs.radius, color='purple', alpha=0.5
            )
            ax2d.add_patch(circle)
        
        # 绘制路径
        if path and hasattr(path, 'waypoints'):
            wp = path.waypoints
            ax2d.plot(wp[:, 0], wp[:, 1], 'g--', linewidth=2, label='Path')
            ax2d.scatter(wp[:, 0], wp[:, 1], c='green', s=50)
        
        # 绘制轨迹
        if len(positions) > 1:
            ax2d.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2, label='Trajectory')
        
        # 绘制 AUV
        if vehicle:
            ax2d.scatter(vehicle.position[0], vehicle.position[1], c='red', s=150, marker='^', zorder=10)
        
        ax2d.set_xlabel('X (m)')
        ax2d.set_ylabel('Y (m)')
        ax2d.set_title('Top View (with terrain contours)')
        ax2d.set_aspect('equal')
        ax2d.legend(loc='upper right', fontsize=8)
        
        plt.tight_layout()
        
        # 保存
        output_dir = Path('demo_output/env_renders_new')
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = task_name.replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_')
        filepath = output_dir / f'{filename}.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ 已保存: {filepath}")
        
        env.close()
        return str(filepath)
        
    except Exception as e:
        print(f"  ✗ 错误: {e}")
        traceback.print_exc()
        return None


def main():
    """渲染所有环境"""
    
    from gym_ocean.envs import (
        PathFollowingEnv,
        HoverEnv,
        TrajectoryTrackingEnv,
        DockingEnv,
    )
    from gym_ocean.envs.data_collection import DataCollectionEnv
    from gym_ocean.envs.world import WorldConfig
    
    print("="*60)
    print("使用新可视化系统渲染 AUV 环境")
    print("="*60)
    
    # 全部使用最复杂配置
    environments = [
        (
            DataCollectionEnv,
            "DataCollection (full)",
            WorldConfig.create(
                ocean='rough',
                obstacles='dense',
                terrain='complex'
            )
        ),
        (
            PathFollowingEnv,
            "PathFollowing (full)",
            WorldConfig.create(
                path='random_3d',
                ocean='rough',
                obstacles='dense',
                terrain='complex'
            )
        ),
        (
            HoverEnv,
            "Hover (full)",
            WorldConfig.create(
                ocean='rough',
                obstacles='dense',
                terrain='complex'
            )
        ),
        (
            TrajectoryTrackingEnv,
            "TrajectoryTracking (full)",
            WorldConfig.create(
                path={'type': 'curved', 'n_waypoints': 10},
                ocean='rough',
                obstacles='dense',
                terrain='complex'
            )
        ),
        (
            DockingEnv,
            "Docking (full)",
            WorldConfig.create(
                ocean='moderate',
                obstacles='sparse',
                terrain='complex'
            )
        ),
    ]
    
    results = []
    for env_class, task_name, world_config in environments:
        filepath = render_with_new_viz(env_class, task_name, world_config, n_steps=50)
        results.append((task_name, filepath))
    
    # 总结
    print("\n" + "="*60)
    print("渲染总结")
    print("="*60)
    
    success = sum(1 for _, f in results if f is not None)
    print(f"\n成功渲染: {success}/{len(results)}")
    
    print("\n生成的文件:")
    for task_name, filepath in results:
        if filepath:
            print(f"  ✓ {filepath}")
        else:
            print(f"  ✗ {task_name} - 渲染失败")
    
    return results


if __name__ == '__main__':
    results = main()
    print("\n完成!")
