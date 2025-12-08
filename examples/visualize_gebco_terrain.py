"""
GEBCO 真实地形数据可视化

使用台湾东北海域的真实水深数据进行可视化。
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 设置中文字体（如果可用）
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def visualize_gebco_terrain():
    """可视化 GEBCO 真实地形数据"""
    
    from gym_ocean.environment.terrain.gebco_manager import GEBCOManager
    
    # GEBCO 数据文件路径
    data_dir = Path(__file__).parent.parent / 'gym_ocean' / 'visualization' / 'resources' / 'gebco'
    
    # 可用的数据文件
    files = {
        'Taiwan_NE_Mixed': data_dir / 'gebco_2025_Taiwan_NE_Mixed.nc',
        'Taiwan_NE_Ocean': data_dir / 'gebco_2025_Taiwan_NE_Ocean.nc',
    }
    
    # 检查哪个文件存在
    available_files = {k: v for k, v in files.items() if v.exists()}
    
    if not available_files:
        print("Error: No GEBCO data files found!")
        print(f"Expected location: {data_dir}")
        return
    
    print(f"Found {len(available_files)} GEBCO data file(s)")
    
    for name, filepath in available_files.items():
        print(f"\n{'='*60}")
        print(f"Loading: {name}")
        print(f"File: {filepath}")
        print('='*60)
        
        try:
            # 根据文件名推断经纬度范围（台湾东北海域）
            # 这里使用一个通用的范围，实际可能需要根据文件调整
            lon_bounds = (121.5, 123.0)
            lat_bounds = (24.5, 26.0)
            
            # 加载 GEBCO 数据
            gebco = GEBCOManager(
                filepath=str(filepath),
                lon_bounds=lon_bounds,
                lat_bounds=lat_bounds,
                resolution=200
            )
            
            # 获取统计信息
            stats = gebco.get_statistics()
            print(f"\nTerrain Statistics:")
            print(f"  - Area: {stats['area_km2']:.1f} km²")
            print(f"  - Ocean ratio: {stats['ocean_ratio']*100:.1f}%")
            print(f"  - Land ratio: {stats['land_ratio']*100:.1f}%")
            if 'depth_stats' in stats:
                ds = stats['depth_stats']
                print(f"  - Depth range: {ds['min_m']:.1f}m ~ {ds['max_m']:.1f}m")
                print(f"  - Mean depth: {ds['mean_m']:.1f}m")
            
            # 创建可视化
            visualize_single_gebco(gebco, name)
            
        except Exception as e:
            print(f"Error loading {name}: {e}")
            import traceback
            traceback.print_exc()


def visualize_single_gebco(gebco, name: str):
    """可视化单个 GEBCO 数据集"""
    
    fig = plt.figure(figsize=(16, 6))
    
    # 1. 3D 地形视图
    ax1 = fig.add_subplot(131, projection='3d')
    
    # 使用 meshgrid 数据
    X = gebco.x_mesh / 1000  # 转换为 km
    Y = gebco.y_mesh / 1000
    Z = gebco.terrain_data.T  # 转置回 (lat, lon) 顺序用于绘图
    
    # 创建颜色映射：陆地用绿色系，海洋用蓝色系
    from matplotlib.colors import LinearSegmentedColormap
    
    # 绘制表面
    surf = ax1.plot_surface(
        X, Y, Z,
        cmap='terrain',
        alpha=0.9,
        linewidth=0,
        antialiased=True
    )
    
    ax1.set_xlabel('X (km)')
    ax1.set_ylabel('Y (km)')
    ax1.set_zlabel('Elevation (m)')
    ax1.set_title(f'{name}\n3D Terrain View')
    ax1.view_init(elev=35, azim=45)
    
    # 2. 俯视等深线图
    ax2 = fig.add_subplot(132)
    
    # 创建等深线
    levels = np.linspace(Z.min(), min(Z.max(), 100), 30)
    contour = ax2.contourf(X, Y, Z, levels=levels, cmap='terrain')
    ax2.contour(X, Y, Z, levels=15, colors='black', linewidths=0.3, alpha=0.5)
    
    # 标记海岸线 (z=0)
    ax2.contour(X, Y, Z, levels=[0], colors='red', linewidths=1.5)
    
    ax2.set_xlabel('X (km)')
    ax2.set_ylabel('Y (km)')
    ax2.set_title('Bathymetric Contour Map\n(Red line = coastline)')
    ax2.set_aspect('equal')
    fig.colorbar(contour, ax=ax2, label='Elevation (m)')
    
    # 3. 海洋/陆地掩膜
    ax3 = fig.add_subplot(133)
    
    # 创建 RGB 图像
    mask_img = np.zeros((*gebco.ocean_mask.T.shape, 3))
    mask_img[gebco.ocean_mask.T] = [0.2, 0.4, 0.8]  # 蓝色 = 海洋
    mask_img[gebco.land_mask.T] = [0.4, 0.7, 0.3]   # 绿色 = 陆地
    
    ax3.imshow(
        mask_img, 
        origin='lower',
        extent=[X.min(), X.max(), Y.min(), Y.max()]
    )
    ax3.set_xlabel('X (km)')
    ax3.set_ylabel('Y (km)')
    ax3.set_title(f'Ocean/Land Mask\nOcean: {gebco.ocean_ratio*100:.1f}%')
    ax3.set_aspect('equal')
    
    plt.tight_layout()
    
    # 保存图片
    output_path = f'demo_output/gebco_{name}.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {output_path}")
    
    plt.show()


def visualize_gebco_with_path():
    """展示 GEBCO 地形与 AUV 路径的结合"""
    
    from gym_ocean.environment.terrain.gebco_manager import GEBCOManager
    from gym_ocean.utils.QPMI import QPMI
    
    data_dir = Path(__file__).parent.parent / 'gym_ocean' / 'visualization' / 'resources' / 'gebco'
    filepath = data_dir / 'gebco_2025_Taiwan_NE_Ocean.nc'
    
    if not filepath.exists():
        print(f"File not found: {filepath}")
        return
    
    # 加载数据
    gebco = GEBCOManager(
        filepath=str(filepath),
        lon_bounds=(121.5, 123.0),
        lat_bounds=(24.5, 26.0),
        resolution=200
    )
    
    # 在海域中生成一条示例路径
    x_range = gebco.x_coords.max() - gebco.x_coords.min()
    y_range = gebco.y_coords.max() - gebco.y_coords.min()
    
    # 创建 S 形路径
    t = np.linspace(0, 1, 8)
    waypoints = np.column_stack([
        gebco.x_coords.min() + 0.2 * x_range + 0.6 * x_range * t,
        gebco.y_coords.min() + 0.3 * y_range + 0.4 * y_range * np.sin(2 * np.pi * t),
        -50 + 20 * np.sin(np.pi * t)  # 深度变化
    ])
    
    # 检查路径点是否在海洋中，调整深度
    for i in range(len(waypoints)):
        x, y, z = waypoints[i]
        terrain_z = gebco.get_terrain_z_at_position(x, y)
        # 确保在海底上方 10m
        if z < terrain_z + 10:
            waypoints[i, 2] = terrain_z + 10
    
    path = QPMI(waypoints)
    
    # 可视化
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制地形
    X = gebco.x_mesh / 1000
    Y = gebco.y_mesh / 1000
    Z = gebco.terrain_data.T
    
    surf = ax.plot_surface(
        X, Y, Z,
        cmap='terrain',
        alpha=0.7,
        linewidth=0
    )
    
    # 绘制路径
    path_points = np.array([path(s) for s in np.linspace(0, path.length, 100)])
    ax.plot(
        path_points[:, 0] / 1000,
        path_points[:, 1] / 1000,
        path_points[:, 2],
        'r-', linewidth=3, label='AUV Path'
    )
    
    # 绘制航点
    ax.scatter(
        waypoints[:, 0] / 1000,
        waypoints[:, 1] / 1000,
        waypoints[:, 2],
        c='yellow', s=100, edgecolors='red', linewidths=2,
        label='Waypoints', zorder=5
    )
    
    ax.set_xlabel('X (km)')
    ax.set_ylabel('Y (km)')
    ax.set_zlabel('Elevation (m)')
    ax.set_title('GEBCO Real Terrain with AUV Path')
    ax.legend()
    ax.view_init(elev=30, azim=45)
    
    plt.tight_layout()
    plt.savefig('demo_output/gebco_with_path.png', dpi=150, bbox_inches='tight')
    print("Saved: demo_output/gebco_with_path.png")
    plt.show()


if __name__ == '__main__':
    import os
    os.makedirs('demo_output', exist_ok=True)
    
    print("=" * 60)
    print("GEBCO Real Terrain Visualization")
    print("=" * 60)
    
    # 1. 可视化 GEBCO 地形
    visualize_gebco_terrain()
    
    # 2. 展示地形与路径结合
    print("\n" + "=" * 60)
    print("Visualizing terrain with AUV path...")
    print("=" * 60)
    visualize_gebco_with_path()
    
    print("\nDone!")
