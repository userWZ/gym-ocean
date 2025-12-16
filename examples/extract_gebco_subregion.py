"""
从 GEBCO 数据中提取适合 AUV 仿真的小范围地形

支持的区域大小：
- 小型：200m x 200m（适合悬停任务）
- 中型：500m x 500m（适合路径跟踪）
- 大型：1000m x 1000m（适合复杂导航）
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def extract_auv_terrain():
    """提取适合 AUV 仿真的小范围地形"""
    
    from gym_ocean.environment.terrain.gebco_manager import GEBCOManager
    
    # GEBCO 数据文件
    data_dir = Path(__file__).parent.parent / 'gym_ocean' / 'visualization' / 'resources' / 'gebco'
    filepath = data_dir / 'gebco_2025_Taiwan_NE_Ocean.nc'
    
    if not filepath.exists():
        print(f"Error: File not found: {filepath}")
        return
    
    print("Loading GEBCO data...")
    gebco = GEBCOManager(
        filepath=str(filepath),
        lon_bounds=(121.5, 123.0),
        lat_bounds=(24.5, 26.0),
        resolution=200
    )
    
    # 1. 自动找到深海区域中心
    print("\nFinding deep ocean center...")
    center = gebco.find_deep_ocean_center(min_depth=200.0, margin=2000.0)
    
    if center is None:
        print("No suitable deep ocean area found, using manual center")
        center = (gebco.x_coords.mean(), gebco.y_coords.mean())
    
    center_x, center_y = center
    print(f"Selected center: ({center_x/1000:.1f} km, {center_y/1000:.1f} km)")
    
    # 2. 提取不同大小的子区域
    sizes = [
        (200, "Small (200m) - Hover Task"),
        (500, "Medium (500m) - Path Following"),
        (1000, "Large (1km) - Navigation"),
    ]
    
    fig = plt.figure(figsize=(14, 12))
    
    # 第一行：全局视图
    ax_overview = fig.add_subplot(3, 3, 2)  # 居中
    
    # 绘制全局俯视图
    X_full = gebco.x_mesh / 1000
    Y_full = gebco.y_mesh / 1000
    Z_full = gebco.terrain_data.T
    
    contour = ax_overview.contourf(X_full, Y_full, Z_full, levels=30, cmap='terrain')
    ax_overview.set_xlabel('X (km)')
    ax_overview.set_ylabel('Y (km)')
    ax_overview.set_title('Full GEBCO Region\n(boxes show extracted areas)')
    
    # 标记选区位置
    colors = ['red', 'orange', 'yellow']
    for (size, label), color in zip(sizes, colors):
        half = size / 2000  # km
        rect = plt.Rectangle(
            (center_x/1000 - half, center_y/1000 - half),
            size/1000, size/1000,
            fill=False, edgecolor=color, linewidth=2,
            label=f'{size}m'
        )
        ax_overview.add_patch(rect)
    
    ax_overview.legend(loc='upper right')
    ax_overview.set_aspect('equal')
    
    # 提取并可视化各个子区域
    terrains = []
    for idx, (size, label) in enumerate(sizes):
        print(f"\nExtracting {size}m x {size}m region...")
        
        terrain = gebco.extract_subregion(
            center_x=center_x,
            center_y=center_y,
            size_x=size,
            size_y=size,
            resolution=100
        )
        terrains.append((terrain, size, label))
        
        # 获取网格
        X, Y, Z = terrain.get_terrain_grid()
        
        # 3D 视图 (第二行)
        ax3d = fig.add_subplot(3, 3, idx + 4, projection='3d')
        surf = ax3d.plot_surface(X, Y, Z, cmap='terrain', alpha=0.9)
        ax3d.set_xlabel('X (m)')
        ax3d.set_ylabel('Y (m)')
        ax3d.set_zlabel('Z (m)')
        ax3d.set_title(f'{label}\nDepth: [{Z.min():.0f}, {Z.max():.0f}]m')
        ax3d.view_init(elev=35, azim=45)
        
        # 俯视图 (第三行)
        ax2d = fig.add_subplot(3, 3, idx + 7)
        contour = ax2d.contourf(X, Y, Z, levels=20, cmap='terrain')
        ax2d.contour(X, Y, Z, levels=10, colors='black', linewidths=0.3, alpha=0.5)
        ax2d.set_xlabel('X (m)')
        ax2d.set_ylabel('Y (m)')
        ax2d.set_title(f'Contour View ({size}m)')
        ax2d.set_aspect('equal')
        fig.colorbar(contour, ax=ax2d, label='Depth (m)', shrink=0.8)
        
        print(f"  - Bounds: X=[{terrain.x_min:.0f}, {terrain.x_max:.0f}], "
              f"Y=[{terrain.y_min:.0f}, {terrain.y_max:.0f}]")
        print(f"  - Depth range: [{Z.min():.1f}, {Z.max():.1f}] m")
    
    plt.tight_layout()
    plt.savefig('demo_output/gebco_subregions.png', dpi=150, bbox_inches='tight')
    print("\nSaved: demo_output/gebco_subregions.png")
    plt.show()
    
    return terrains


def demo_terrain_in_env():
    """演示如何在环境中使用提取的地形"""
    
    from gym_ocean.environment.terrain.gebco_manager import GEBCOManager
    from gym_ocean.config import EnvironsConfig, TerrainConfig
    
    print("\n" + "="*60)
    print("Demo: Using extracted GEBCO terrain in environment")
    print("="*60)
    
    # 加载 GEBCO 并提取子区域
    data_dir = Path(__file__).parent.parent / 'gym_ocean' / 'visualization' / 'resources' / 'gebco'
    filepath = data_dir / 'gebco_2025_Taiwan_NE_Ocean.nc'
    
    gebco = GEBCOManager(
        filepath=str(filepath),
        lon_bounds=(121.5, 123.0),
        lat_bounds=(24.5, 26.0)
    )
    
    # 找到适合的深海区域
    center = gebco.find_deep_ocean_center(min_depth=100.0)
    if center:
        terrain = gebco.extract_subregion(
            center_x=center[0],
            center_y=center[1],
            size_x=500,
            size_y=500,
            resolution=100
        )
        
        print(f"\nExtracted terrain:")
        print(f"  - X bounds: [{terrain.x_min:.0f}, {terrain.x_max:.0f}] m")
        print(f"  - Y bounds: [{terrain.y_min:.0f}, {terrain.y_max:.0f}] m")
        print(f"  - Depth range: [{terrain.terrain_data.min():.1f}, {terrain.terrain_data.max():.1f}] m")
        
        # 示例：如何在自定义环境中使用
        print("\n--- Usage Example ---")
        print("""
# 方式 1：直接在环境中使用 terrain 对象
from gym_ocean.envs import PathFollowingEnv

env = PathFollowingEnv(
    render_mode='human',
    config={'terrain': terrain}  # 直接传入 Terrain 对象
)

# 方式 2：通过 EnvironsConfig 配置
# （需要保存地形到文件后使用 data_source）
terrain.to_npy('my_terrain.npy')

world = EnvironsConfig.create(
    path='random_3d',
    ocean='calm',
    terrain=TerrainConfig(
        preset='flat',  # 会被 data_source 覆盖
        data_source='my_terrain.npy'
    )
)
""")
        
        # 可视化提取的地形与示例路径
        visualize_terrain_with_sample_path(terrain)


def visualize_terrain_with_sample_path(terrain):
    """可视化地形与示例 AUV 路径"""
    
    from gym_ocean.utils.QPMI import QPMI
    
    X, Y, Z = terrain.get_terrain_grid()
    
    # 在地形范围内生成安全路径
    x_range = terrain.x_max - terrain.x_min
    y_range = terrain.y_max - terrain.y_min
    
    # 创建 S 形路径
    n_waypoints = 6
    t = np.linspace(0, 1, n_waypoints)
    waypoints = np.column_stack([
        terrain.x_min + 0.1 * x_range + 0.8 * x_range * t,
        terrain.y_min + 0.3 * y_range + 0.4 * y_range * np.sin(2 * np.pi * t),
        np.zeros(n_waypoints)  # 深度稍后计算
    ])
    
    # 确保路径在海底上方安全距离
    for i in range(n_waypoints):
        seafloor_z = terrain.get_seafloor_z(waypoints[i, 0], waypoints[i, 1])
        # 在海底上方 20-40m
        safe_z = seafloor_z + 30 + 10 * np.sin(np.pi * t[i])
        waypoints[i, 2] = min(safe_z, -10)  # 确保在水面下
    
    path = QPMI(waypoints)
    
    # 可视化
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制地形
    surf = ax.plot_surface(X, Y, Z, cmap='terrain', alpha=0.7)
    
    # 绘制路径
    path_points = np.array([path(s) for s in np.linspace(0, path.length, 100)])
    ax.plot(
        path_points[:, 0],
        path_points[:, 1],
        path_points[:, 2],
        'r-', linewidth=3, label='AUV Path'
    )
    
    # 绘制航点
    ax.scatter(
        waypoints[:, 0],
        waypoints[:, 1],
        waypoints[:, 2],
        c='yellow', s=100, edgecolors='red', linewidths=2,
        label='Waypoints', zorder=5
    )
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f'GEBCO Subregion ({int(x_range)}m x {int(y_range)}m) with AUV Path')
    ax.legend()
    ax.view_init(elev=30, azim=45)
    
    plt.tight_layout()
    plt.savefig('demo_output/gebco_subregion_with_path.png', dpi=150, bbox_inches='tight')
    print("\nSaved: demo_output/gebco_subregion_with_path.png")
    plt.show()


if __name__ == '__main__':
    import os
    os.makedirs('demo_output', exist_ok=True)
    
    print("="*60)
    print("GEBCO Subregion Extraction for AUV Simulation")
    print("="*60)
    
    # 1. 提取不同大小的子区域
    terrains = extract_auv_terrain()
    
    # 2. 演示在环境中使用
    demo_terrain_in_env()
    
    print("\nDone!")
