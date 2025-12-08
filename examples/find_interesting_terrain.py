"""
分析 GEBCO 数据，找到地形变化丰富的区域用于 AUV 仿真

对于 AUV 仿真的考虑：
- AUV 典型速度: 1-2 m/s
- 典型 episode: 200-500 步 × 0.1s = 20-50 秒
- 路径长度: 30-100m
- 需要地形变化来测试深度控制能力
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def analyze_terrain_variation():
    """分析 GEBCO 数据中地形变化最丰富的区域"""
    
    from gym_ocean.environment.terrain.gebco_manager import GEBCOManager
    from scipy.ndimage import uniform_filter
    
    data_dir = Path(__file__).parent.parent / 'gym_ocean' / 'visualization' / 'resources' / 'gebco'
    filepath = data_dir / 'gebco_2025_Taiwan_NE_Mixed.nc'  # 用 Mixed 版本，包含陆地和海洋过渡区
    
    print("Loading GEBCO data...")
    gebco = GEBCOManager(
        filepath=str(filepath),
        lon_bounds=(121.5, 123.0),
        lat_bounds=(24.5, 26.0),
        resolution=200
    )
    
    terrain = gebco.terrain_data
    
    # 计算地形变化指标（梯度大小）
    print("\nAnalyzing terrain variation...")
    
    # 计算 x 和 y 方向的梯度
    dx = gebco.x_coords[1] - gebco.x_coords[0]
    dy = gebco.y_coords[1] - gebco.y_coords[0]
    
    grad_x = np.gradient(terrain, dx, axis=0)
    grad_y = np.gradient(terrain, dy, axis=1)
    
    # 梯度幅度（地形陡峭程度）
    gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
    
    # 只考虑海洋区域 (z < 0)
    ocean_mask = terrain < 0
    
    # 排除太浅的区域（< 30m 深）和太深的区域（> 500m）
    depth_mask = (terrain < -30) & (terrain > -500)
    valid_mask = ocean_mask & depth_mask
    
    print(f"\nTerrain statistics:")
    print(f"  - Total area: {terrain.size} grid points")
    print(f"  - Ocean area (z<0): {ocean_mask.sum()} points ({100*ocean_mask.sum()/terrain.size:.1f}%)")
    print(f"  - Valid depth (30-500m): {valid_mask.sum()} points ({100*valid_mask.sum()/terrain.size:.1f}%)")
    
    if valid_mask.sum() == 0:
        print("No valid areas found in 30-500m depth range!")
        print("Trying deeper range (100-1000m)...")
        depth_mask = (terrain < -100) & (terrain > -1000)
        valid_mask = ocean_mask & depth_mask
    
    # 找到地形变化最大的区域
    # 使用滑动窗口计算局部变化
    window_sizes = [10, 20, 50]  # 对应约 200m, 400m, 1000m 的窗口
    
    fig = plt.figure(figsize=(16, 12))
    
    # 1. 原始地形
    ax1 = fig.add_subplot(2, 3, 1)
    X = gebco.x_mesh / 1000
    Y = gebco.y_mesh / 1000
    Z = terrain.T
    
    contour = ax1.contourf(X, Y, Z, levels=30, cmap='terrain')
    ax1.contour(X, Y, Z, levels=[0], colors='red', linewidths=1.5)  # 海岸线
    ax1.set_xlabel('X (km)')
    ax1.set_ylabel('Y (km)')
    ax1.set_title('Full Terrain\n(Red = coastline)')
    fig.colorbar(contour, ax=ax1, label='Elevation (m)')
    
    # 2. 梯度幅度（地形陡峭程度）
    ax2 = fig.add_subplot(2, 3, 2)
    grad_masked = np.where(valid_mask, gradient_magnitude, np.nan)
    im = ax2.contourf(X, Y, grad_masked.T, levels=20, cmap='hot')
    ax2.set_xlabel('X (km)')
    ax2.set_ylabel('Y (km)')
    ax2.set_title('Terrain Steepness\n(Higher = more variation)')
    fig.colorbar(im, ax=ax2, label='Gradient (m/m)')
    
    # 3. 找到最佳区域
    best_regions = []
    
    for window_size in window_sizes:
        # 计算局部标准差（地形变化）
        local_std = uniform_filter(terrain**2, size=window_size) - uniform_filter(terrain, size=window_size)**2
        local_std = np.sqrt(np.maximum(local_std, 0))
        
        # 只在有效区域内搜索
        local_std_masked = np.where(valid_mask, local_std, 0)
        
        # 边界裁剪
        margin = window_size
        local_std_masked[:margin, :] = 0
        local_std_masked[-margin:, :] = 0
        local_std_masked[:, :margin] = 0
        local_std_masked[:, -margin:] = 0
        
        # 找到最大变化位置
        max_idx = np.unravel_index(np.argmax(local_std_masked), local_std_masked.shape)
        max_x = gebco.x_coords[max_idx[0]]
        max_y = gebco.y_coords[max_idx[1]]
        max_std = local_std_masked[max_idx]
        
        size_m = window_size * dx
        best_regions.append({
            'window_size': window_size,
            'size_m': size_m,
            'center_x': max_x,
            'center_y': max_y,
            'variation': max_std,
            'depth': terrain[max_idx]
        })
        
        print(f"\n  Window {size_m:.0f}m: best at ({max_x/1000:.1f}km, {max_y/1000:.1f}km)")
        print(f"    - Depth variation: ±{max_std:.1f}m")
        print(f"    - Mean depth: {terrain[max_idx]:.0f}m")
    
    # 4-6. 可视化最佳区域
    for idx, region in enumerate(best_regions):
        ax = fig.add_subplot(2, 3, idx + 4, projection='3d')
        
        # 提取子区域
        sub_terrain = gebco.extract_subregion(
            center_x=region['center_x'],
            center_y=region['center_y'],
            size_x=region['size_m'],
            size_y=region['size_m'],
            resolution=50
        )
        
        Xs, Ys, Zs = sub_terrain.get_terrain_grid()
        
        surf = ax.plot_surface(Xs, Ys, Zs, cmap='terrain', alpha=0.9)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        
        depth_range = Zs.max() - Zs.min()
        ax.set_title(f'{region["size_m"]:.0f}m region\n'
                    f'Depth: [{Zs.min():.0f}, {Zs.max():.0f}]m\n'
                    f'Variation: {depth_range:.1f}m')
        ax.view_init(elev=35, azim=45)
    
    plt.tight_layout()
    plt.savefig('demo_output/terrain_analysis.png', dpi=150, bbox_inches='tight')
    print("\nSaved: demo_output/terrain_analysis.png")
    plt.show()
    
    return best_regions, gebco


def recommend_region_size():
    """根据 AUV 任务推荐合适的区域大小"""
    
    print("\n" + "="*60)
    print("AUV 仿真区域大小建议")
    print("="*60)
    
    recommendations = """
    ┌─────────────────┬──────────────┬─────────────────────────────────┐
    │ 任务类型        │ 建议区域大小  │ 说明                            │
    ├─────────────────┼──────────────┼─────────────────────────────────┤
    │ 悬停 (Hover)    │ 100-200m     │ 小范围，但需要足够深度变化       │
    │ 路径跟踪        │ 200-500m     │ 适合 50-150m 路径长度            │
    │ 轨迹跟踪        │ 300-600m     │ 需要更大空间做曲线运动           │
    │ 避障导航        │ 500-1000m    │ 需要多样化地形特征               │
    └─────────────────┴──────────────┴─────────────────────────────────┘
    
    关键要求：
    1. 地形变化：建议深度变化 > 20m，能测试深度控制
    2. 深度范围：50-200m 最适合（不太深也不太浅）
    3. 避开陆地：至少距海岸线 500m
    
    推荐选择：大陆坡区域（Shelf-slope transition）
    - 这里地形变化丰富
    - 深度适中（50-300m）
    - 有明显的坡度可以测试 3D 路径跟踪
    """
    print(recommendations)


def extract_recommended_terrain():
    """提取推荐的 AUV 仿真地形"""
    
    from gym_ocean.environment.terrain.gebco_manager import GEBCOManager
    
    data_dir = Path(__file__).parent.parent / 'gym_ocean' / 'visualization' / 'resources' / 'gebco'
    filepath = data_dir / 'gebco_2025_Taiwan_NE_Mixed.nc'
    
    print("\n" + "="*60)
    print("Extracting recommended terrain for AUV simulation")
    print("="*60)
    
    gebco = GEBCOManager(
        filepath=str(filepath),
        lon_bounds=(121.5, 123.0),
        lat_bounds=(24.5, 26.0),
        resolution=200
    )
    
    # 找到大陆坡区域（深度 50-200m，梯度较大）
    terrain = gebco.terrain_data
    
    # 计算梯度
    dx = gebco.x_coords[1] - gebco.x_coords[0]
    dy = gebco.y_coords[1] - gebco.y_coords[0]
    grad_x = np.gradient(terrain, dx, axis=0)
    grad_y = np.gradient(terrain, dy, axis=1)
    gradient = np.sqrt(grad_x**2 + grad_y**2)
    
    # 在合适深度范围内找梯度最大的点
    depth_mask = (terrain < -50) & (terrain > -300)
    gradient_masked = np.where(depth_mask, gradient, 0)
    
    # 边界裁剪
    margin = 20
    gradient_masked[:margin, :] = 0
    gradient_masked[-margin:, :] = 0
    gradient_masked[:, :margin] = 0
    gradient_masked[:, -margin:] = 0
    
    # 找到最佳位置
    max_idx = np.unravel_index(np.argmax(gradient_masked), gradient_masked.shape)
    best_x = gebco.x_coords[max_idx[0]]
    best_y = gebco.y_coords[max_idx[1]]
    
    print(f"\nBest continental slope location found:")
    print(f"  - Position: ({best_x/1000:.2f} km, {best_y/1000:.2f} km)")
    print(f"  - Depth at center: {terrain[max_idx]:.0f}m")
    print(f"  - Gradient: {gradient[max_idx]:.3f} (m/m)")
    
    # 提取不同大小的区域进行比较
    sizes = [200, 300, 500]
    
    fig = plt.figure(figsize=(15, 12))
    
    # 全局视图
    ax_overview = fig.add_subplot(3, 3, 2)  # 居中
    X = gebco.x_mesh / 1000
    Y = gebco.y_mesh / 1000
    Z = terrain.T
    
    contour = ax_overview.contourf(X, Y, Z, levels=30, cmap='terrain')
    ax_overview.contour(X, Y, Z, levels=[0], colors='red', linewidths=1.5)
    ax_overview.plot(best_x/1000, best_y/1000, 'yo', markersize=15, markeredgecolor='black')
    ax_overview.set_xlabel('X (km)')
    ax_overview.set_ylabel('Y (km)')
    ax_overview.set_title('Selected Location (yellow dot)\non Continental Slope')
    
    for idx, size in enumerate(sizes):
        terrain_sub = gebco.extract_subregion(
            center_x=best_x,
            center_y=best_y,
            size_x=size,
            size_y=size,
            resolution=80
        )
        
        Xs, Ys, Zs = terrain_sub.get_terrain_grid()
        depth_range = Zs.max() - Zs.min()
        
        # 3D 视图 (第二行)
        ax3d = fig.add_subplot(3, 3, idx + 4, projection='3d')
        surf = ax3d.plot_surface(Xs, Ys, Zs, cmap='terrain', alpha=0.9)
        ax3d.set_xlabel('X (m)')
        ax3d.set_ylabel('Y (m)')
        ax3d.set_zlabel('Z (m)')
        ax3d.set_title(f'{size}m × {size}m\n'
                      f'Depth: [{Zs.min():.0f}, {Zs.max():.0f}]m\n'
                      f'Range: {depth_range:.0f}m')
        ax3d.view_init(elev=35, azim=45)
        
        # 等深线 (第三行)
        ax2d = fig.add_subplot(3, 3, idx + 7)
        contour = ax2d.contourf(Xs, Ys, Zs, levels=20, cmap='terrain')
        ax2d.contour(Xs, Ys, Zs, levels=10, colors='black', linewidths=0.3)
        ax2d.set_xlabel('X (m)')
        ax2d.set_ylabel('Y (m)')
        ax2d.set_title(f'Contour ({size}m)')
        ax2d.set_aspect('equal')
        fig.colorbar(contour, ax=ax2d, label='Depth (m)', shrink=0.8)
        
        print(f"\n  {size}m region:")
        print(f"    - Depth range: [{Zs.min():.0f}, {Zs.max():.0f}]m")
        print(f"    - Variation: {depth_range:.0f}m")
        print(f"    - Suitable for: ", end="")
        if size <= 200:
            print("Hover task")
        elif size <= 400:
            print("Path following")
        else:
            print("Complex navigation")
    
    plt.tight_layout()
    plt.savefig('demo_output/recommended_terrain.png', dpi=150, bbox_inches='tight')
    print("\nSaved: demo_output/recommended_terrain.png")
    plt.show()


if __name__ == '__main__':
    import os
    os.makedirs('demo_output', exist_ok=True)
    
    # 1. 打印建议
    recommend_region_size()
    
    # 2. 分析地形变化
    print("\n" + "="*60)
    print("Analyzing terrain variation...")
    print("="*60)
    best_regions, gebco = analyze_terrain_variation()
    
    # 3. 提取推荐地形
    extract_recommended_terrain()
    
    print("\nDone!")
