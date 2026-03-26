"""
地形可视化演示脚本

展示所有可用的地形预设效果。
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from mpl_toolkits.mplot3d import Axes3D

from gym_ocean.environment.terrain import Terrain, TerrainPreset, TerrainGenerator


def visualize_all_presets():
    """可视化所有地形预设"""
    
    presets = {
        'flat': TerrainPreset.flat,
        'abyssal_plain': TerrainPreset.abyssal_plain,
        'continental_slope': TerrainPreset.continental_slope,
        'seamount_chain': TerrainPreset.seamount_chain,
        'submarine_canyon': TerrainPreset.submarine_canyon,
        'mid_ocean_ridge': TerrainPreset.mid_ocean_ridge,
        'coastal_waters': TerrainPreset.coastal_waters,
        'complex': TerrainPreset.complex,
    }
    
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('see floor visualization', fontsize=16, fontweight='bold')
    
    for idx, (name, preset_func) in enumerate(presets.items(), 1):
        terrain = preset_func()
        X, Y, Z = terrain.get_terrain_grid()
        
        ax = fig.add_subplot(2, 4, idx, projection='3d')
        
        # 绘制地形表面
        surf = ax.plot_surface(
            X, Y, Z, 
            cmap='terrain', 
            alpha=0.9,
            linewidth=0,
            antialiased=True
        )
        
        ax.set_xlabel('X (m)', fontsize=8)
        ax.set_ylabel('Y (m)', fontsize=8)
        ax.set_zlabel('Z (m)', fontsize=8)
        ax.set_title(f'{name}\nz: [{Z.min():.0f}, {Z.max():.0f}]m', fontsize=10)
        
        # 调整视角
        ax.view_init(elev=30, azim=45)
        ax.tick_params(labelsize=6)
    
    plt.tight_layout()
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / 'see_floor_presets.png'
    plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
    print(f"已保存: {output_path}")
    # plt.show()


def visualize_single_terrain(terrain: Terrain, title: str = "terrain"):
    """可视化单个地形"""
    X, Y, Z = terrain.get_terrain_grid()
    
    fig = plt.figure(figsize=(14, 5))
    
    # 3D 视图
    ax1 = fig.add_subplot(121, projection='3d')
    surf = ax1.plot_surface(X, Y, Z, cmap='terrain', alpha=0.9)
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title(f'{title} - 3D view')
    ax1.view_init(elev=30, azim=45)
    fig.colorbar(surf, ax=ax1, shrink=0.5, label='depth (m)')
    
    # 俯视图（等高线）
    ax2 = fig.add_subplot(122)
    contour = ax2.contourf(X, Y, Z, levels=20, cmap='terrain')
    ax2.contour(X, Y, Z, levels=10, colors='black', linewidths=0.3, alpha=0.5)
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title(f'{title} - contour')
    ax2.set_aspect('equal')
    fig.colorbar(contour, ax=ax2, label='depth (m)')
    
    plt.tight_layout()
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / 'terrain_single.png'
    plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
    print(f"已保存: {output_path}")
    # plt.show()


def visualize_custom_terrain():
    """展示自定义地形创建"""
    
    # 使用 TerrainGenerator 创建复杂地形
    base = Terrain.generate_flat(
        x_bounds=(-100, 100),
        y_bounds=(-100, 100),
        seafloor_z=-60.0,
        resolution=150
    )
    
    custom_terrain = (
        TerrainGenerator(base.terrain_data, x_bounds=(-100, 100), y_bounds=(-100, 100))
        # 添加一个大型海山
        .add_seamount(center=(30, 30), height=35, radius=45, shape='plateau')
        # 添加一个锥形海山
        .add_seamount(center=(-40, -20), height=25, radius=35, shape='cone')
        # 添加一条海底峡谷
        .add_canyon(start=(-80, -80), end=(80, 60), depth=25, width=30)
        # 添加一条海脊
        .add_ridge(start=(-60, 50), end=(60, -50), height=18, width=25)
        # 添加自然噪声
        .add_fractal(scale=8, octaves=4)
        .add_noise(amplitude=2.5)
        .build()
    )
    
    visualize_single_terrain(custom_terrain, "custom complex terrain")


if __name__ == '__main__':
    print("=" * 50)
    print("地形可视化演示")
    print("=" * 50)
    
    # 1. 展示所有预设
    print("\n[1/2] 可视化所有预设地形...")
    visualize_all_presets()
    
    # 2. 展示自定义地形
    print("\n[2/2] 可视化自定义地形...")
    visualize_custom_terrain()
    
    print("\n完成！")
