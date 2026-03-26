"""
3D 场景绘制模块。

从 matplotlib_renderer.py 拆分，提供 3D 场景基础元素的绘制函数：
- 海洋立方体、水面、地形、障碍物、海流场、坐标轴配置
"""

from typing import Dict, Optional, List

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from ..utils import OBSTACLE_PATTERN_COLORS


def draw_3d_scene_base(
    ax,
    bounds: Dict,
    terrain=None,
    obstacles=None,
    colors: Optional[Dict[str, str]] = None,
) -> None:
    """
    绘制 3D 场景基础元素（地形/海洋立方体、水面、障碍物）。

    由 plot_initial_state 和 plot_rollout_results 共享。
    """
    # 1. 地形或海洋立方体
    if terrain is not None:
        draw_terrain_3d(ax, terrain, bounds)
    else:
        draw_ocean_cube(ax, bounds)

    # 2. 水面
    draw_water_surface(ax, bounds)

    # 3. 障碍物
    if obstacles:
        obstacle_color = colors.get('obstacle', '#7c3aed') if colors else '#7c3aed'
        draw_obstacles_3d(ax, obstacles, obstacle_color)


def setup_3d_axes(ax, bounds: Dict, title: str = '3D View') -> None:
    """配置 3D 坐标轴。"""
    ax.set_xlabel('North [m]')
    ax.set_ylabel('East [m]')
    ax.set_zlabel('Depth [m]')
    ax.set_xlim(bounds['x'])
    ax.set_ylim(bounds['y'])
    ax.set_zlim(bounds['z'])
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title(title)


def draw_ocean_cube(ax, bounds: Dict) -> None:
    """绘制海洋体积立方体。"""
    x0, x1 = bounds['x']
    y0, y1 = bounds['y']
    z_floor = bounds['z'][0]

    x, y = np.linspace(x0, x1, 10), np.linspace(y0, y1, 10)
    X, Y = np.meshgrid(x, y)
    ax.plot_surface(X, Y, np.zeros_like(X), color='#60a5fa', alpha=0.5, linewidth=0)

    faces = [
        [(x0, y0, z_floor), (x1, y0, z_floor), (x1, y1, z_floor), (x0, y1, z_floor)],
        [(x0, y0, 0), (x1, y0, 0), (x1, y0, z_floor), (x0, y0, z_floor)],
        [(x0, y1, 0), (x1, y1, 0), (x1, y1, z_floor), (x0, y1, z_floor)],
        [(x0, y0, 0), (x0, y1, 0), (x0, y1, z_floor), (x0, y0, z_floor)],
        [(x1, y0, 0), (x1, y1, 0), (x1, y1, z_floor), (x1, y0, z_floor)],
    ]
    for face in faces:
        ax.add_collection3d(Poly3DCollection(
            [face], alpha=0.15,
            facecolor='#60a5fa', edgecolor='#3b82f6', linewidth=1
        ))


def draw_water_surface(ax, bounds: Dict) -> None:
    """绘制水面。"""
    x = np.linspace(bounds['x'][0], bounds['x'][1], 10)
    y = np.linspace(bounds['y'][0], bounds['y'][1], 10)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)
    ax.plot_surface(X, Y, Z, color='#60a5fa', alpha=0.3, linewidth=0, zorder=100)


def draw_obstacles_3d(
    ax,
    obstacles: List,
    default_color: str = '#7c3aed',
) -> None:
    """绘制障碍物（3D 球体）。"""
    for obs in obstacles:
        pattern = getattr(obs, 'movement_pattern', None)
        pattern_name = pattern.value if pattern else 'static'
        color = OBSTACLE_PATTERN_COLORS.get(pattern_name, default_color)

        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 15)
        x = obs.position[0] + obs.radius * np.outer(np.cos(u), np.sin(v))
        y = obs.position[1] + obs.radius * np.outer(np.sin(u), np.sin(v))
        z = obs.position[2] + obs.radius * np.outer(np.ones_like(u), np.cos(v))
        ax.plot_surface(x, y, z, color=color, alpha=0.6, linewidth=0, zorder=5)


def draw_terrain_3d(ax, terrain, bounds: Dict) -> None:
    """绘制 3D 地形表面。"""
    try:
        step = max(1, terrain.terrain_data.shape[0] // 50)
        x = np.linspace(terrain.x_min, terrain.x_max, terrain.terrain_data.shape[1])[::step]
        y = np.linspace(terrain.y_min, terrain.y_max, terrain.terrain_data.shape[0])[::step]
        Z = terrain.terrain_data[::step, ::step]
        X, Y = np.meshgrid(x, y)

        seafloor_cmap = LinearSegmentedColormap.from_list(
            'seafloor',
            ['#2F2F2F', '#4A3C31', '#6B5344', '#8B7355', '#A08060']
        )
        ax.plot_surface(
            X, Y, Z, cmap=seafloor_cmap, alpha=0.8,
            linewidth=0, antialiased=True, zorder=1
        )
    except Exception:
        pass


def draw_terrain_contours(ax, terrain, bounds: Dict) -> None:
    """绘制地形深度等高线（俯视图）。"""
    try:
        step = max(1, terrain.terrain_data.shape[0] // 50)
        x = np.linspace(terrain.x_min, terrain.x_max, terrain.terrain_data.shape[1])[::step]
        y = np.linspace(terrain.y_min, terrain.y_max, terrain.terrain_data.shape[0])[::step]
        Z = terrain.terrain_data[::step, ::step]
        X, Y = np.meshgrid(x, y)

        levels = np.linspace(Z.min(), Z.max(), 10)
        depth_cmap = LinearSegmentedColormap.from_list(
            'depth',
            ['#1a365d', '#2c5282', '#3182ce', '#63b3ed', '#90cdf4']
        )
        cf = ax.contourf(X, Y, Z, levels=levels, cmap=depth_cmap, alpha=0.4)
        ax.contour(X, Y, Z, levels=levels, colors='#2c5282', linewidths=0.25, alpha=0.6)
        plt.colorbar(cf, ax=ax, label='Depth [m]', shrink=0.6, pad=0.02)
    except Exception:
        pass


def draw_current_field(ax, current, bounds: Dict) -> None:
    """
    绘制海流场（俯视图流线图）。

    使用向量化操作预分配数组以提升性能。
    """
    try:
        x_min, x_max = bounds['x']
        y_min, y_max = bounds['y']

        n_points = 35
        x = np.linspace(x_min, x_max, n_points)
        y = np.linspace(y_min, y_max, n_points)
        X, Y = np.meshgrid(x, y)

        # 预分配数组
        U = np.zeros((n_points, n_points))
        V = np.zeros((n_points, n_points))

        z_level = -20

        # 批量构建位置数组
        positions = np.stack(
            [X.ravel(), Y.ravel(), np.full(X.size, z_level)], axis=1
        )

        has_get_velocity = hasattr(current, 'get_velocity')
        is_callable = callable(current)

        for idx in range(positions.shape[0]):
            pos = positions[idx]
            i, j = divmod(idx, n_points)
            try:
                if has_get_velocity:
                    vel = current.get_velocity(pos, 0)
                elif is_callable:
                    state = np.zeros(12)
                    state[:3] = pos
                    vel = current(state)[:3]
                else:
                    continue
                U[i, j] = vel[0]
                V[i, j] = vel[1]
            except Exception:
                pass

        speed = np.sqrt(U ** 2 + V ** 2)
        max_speed = speed.max()

        if max_speed > 0.01:
            try:
                strm = ax.streamplot(
                    x, y, U.T, V.T, color=speed.T, cmap='coolwarm',
                    density=2.0, linewidth=1.2, arrowsize=1.3
                )
                plt.colorbar(strm.lines, ax=ax, label='Speed [m/s]', shrink=0.5, pad=0.02)
            except Exception:
                skip = max(1, n_points // 10)
                ax.quiver(
                    X[::skip, ::skip], Y[::skip, ::skip],
                    U[::skip, ::skip], V[::skip, ::skip],
                    speed[::skip, ::skip], cmap='coolwarm',
                    alpha=0.8, scale=20, width=0.005
                )
    except Exception:
        pass


def draw_fls_beams_3d(
    ax,
    env,
    color: str = '#10b981',  # Emerald green for sonar returns
    pt_size: int = 15,
) -> None:
    """
    绘制前视声纳 (FLS) 探测点（Hit Points）。
    
    仅当环境拥有 fls 组件且可访问车辆姿态时才绘制。
    """
    if not hasattr(env, 'fls') or env.fls is None:
        return
    if not hasattr(env, 'vehicle') or env.vehicle is None:
        return
        
    try:
        # 获取 FLS 配置
        fls = env.fls
        cfg = fls.config
        
        # 强制利用环境数据再次扫描以获取命中点
        pos = env.vehicle.position
        att = getattr(env.vehicle, 'attitude', np.zeros(3))
        terrain = getattr(env, 'terrain', None)
        obstacles = getattr(env, 'obstacles', None)
        
        # 执行扫描得到 ranges
        ranges = fls.scan(pos, att, terrain, obstacles)
        
        # 将局部波束方向转为世界系
        from gym_ocean.envs.components.observation.forward_looking_sonar import _Rzyx
        R = _Rzyx(*att)
        beam_dirs_world = (R @ fls._beam_dirs_body.T).T
        
        # 计算交点世界坐标 (排除达到最大距离即没有命中的光束)
        hit_points = pos + ranges[:, None] * beam_dirs_world
        valid_hits = ranges < (cfg.max_range * 0.99)
        
        if np.any(valid_hits):
            valid_pts = hit_points[valid_hits]
            ax.scatter(
                valid_pts[:, 0], valid_pts[:, 1], valid_pts[:, 2],
                c=color, s=pt_size, marker='x', alpha=0.9, label='FLS Hits'
            )
            
            # 绘制探测视锥边界线 (可选项：连接 AUV 到命中点)
            for pt in valid_pts[::max(1, len(valid_pts)//10)]:
                ax.plot([pos[0], pt[0]], [pos[1], pt[1]], [pos[2], pt[2]], 
                        color=color, alpha=0.3, linewidth=0.8)
    except Exception:
        pass
