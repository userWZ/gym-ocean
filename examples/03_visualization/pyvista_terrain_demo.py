"""
PyVista 3D 地形预设可视化演示

展示所有可用的地形预设在 PyVista 3D 中的渲染效果。
"""

import numpy as np
import pyvista as pv
from pathlib import Path

from gym_ocean.environment.terrain import Terrain, TerrainPreset, TerrainGenerator


def create_terrain_mesh(terrain, subsample=1):
    """从 Terrain 对象创建 PyVista 网格"""
    X, Y, Z = terrain.get_terrain_grid()
    
    # 降采样以提高性能
    if subsample > 1:
        X = X[::subsample, ::subsample]
        Y = Y[::subsample, ::subsample]
        Z = Z[::subsample, ::subsample]
    
    # 创建结构化网格
    grid = pv.StructuredGrid(X, Y, Z)
    return grid


def visualize_terrain_preset(terrain, name, plotter_position=None):
    """可视化单个地形预设"""
    plotter = pv.Plotter(window_size=(1200, 800), off_screen=True)
    plotter.set_background('#87CEEB', top='#E0F4FF')
    
    # 创建地形网格
    mesh = create_terrain_mesh(terrain, subsample=1)
    
    # 添加地形
    plotter.add_mesh(
        mesh,
        scalars=mesh.points[:, 2],
        cmap='gist_earth',
        show_scalar_bar=True,
        scalar_bar_args={'title': 'Depth (m)', 'color': 'black'}
    )
    
    # 添加半透明海面
    bounds = {
        'x': (terrain.x_min, terrain.x_max),
        'y': (terrain.y_min, terrain.y_max),
    }
    
    x = np.linspace(bounds['x'][0], bounds['x'][1], 50)
    y = np.linspace(bounds['y'][0], bounds['y'][1], 50)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)  # 海面在 z=0
    
    sea_surface = pv.StructuredGrid(X, Y, Z)
    plotter.add_mesh(sea_surface, color='#1E90FF', opacity=0.3)
    
    # 设置相机
    center = np.array([
        (bounds['x'][0] + bounds['x'][1]) / 2,
        (bounds['y'][0] + bounds['y'][1]) / 2,
        terrain.terrain_data.mean()
    ])
    
    plotter.camera_position = [
        (center[0] - 150, center[1] - 150, 50),
        center,
        (0, 0, 1)
    ]
    
    plotter.add_axes()
    plotter.add_title(f"Terrain: {name}\nDepth: [{terrain.terrain_data.min():.0f}, {terrain.terrain_data.max():.0f}]m", font_size=14)
    
    return plotter


def main():
    """展示所有地形预设"""
    
    print("=" * 60)
    print("PyVista 3D 地形预设可视化")
    print("=" * 60)
    
    # 创建输出目录
    output_dir = Path(__file__).parent / "output" / "terrains"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 获取所有地形预设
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
    
    print(f"\n可用地形预设: {len(presets)} 个")
    print("-" * 60)
    
    screenshots = []
    
    for name, preset_func in presets.items():
        print(f"\n[{name}] 创建地形...")
        terrain = preset_func()
        
        z_min = terrain.terrain_data.min()
        z_max = terrain.terrain_data.max()
        print(f"  深度范围: [{z_min:.0f}, {z_max:.0f}]m")
        print(f"  尺寸: {terrain.terrain_data.shape}")
        
        # 创建 3D 可视化
        plotter = visualize_terrain_preset(terrain, name)
        
        # 保存截图
        screenshot_path = output_dir / f"terrain_{name}.png"
        plotter.screenshot(str(screenshot_path))
        plotter.close()
        
        print(f"  ✓ 截图: {screenshot_path}")
        screenshots.append((name, screenshot_path))
    
    # 创建组合视图
    print("\n" + "-" * 60)
    print("创建组合视图...")
    
    plotter = pv.Plotter(shape=(2, 4), window_size=(1920, 1080), off_screen=True)
    plotter.set_background('#87CEEB', top='#E0F4FF')
    
    for idx, (name, preset_func) in enumerate(presets.items()):
        row = idx // 4
        col = idx % 4
        plotter.subplot(row, col)
        
        terrain = preset_func()
        mesh = create_terrain_mesh(terrain)
        
        plotter.add_mesh(
            mesh,
            scalars=mesh.points[:, 2],
            cmap='gist_earth',
            show_scalar_bar=False
        )
        
        plotter.add_title(f"{name}\n[{terrain.terrain_data.min():.0f}, {terrain.terrain_data.max():.0f}]m", font_size=10)
        
        # 设置相机
        center = np.array([
            (terrain.x_min + terrain.x_max) / 2,
            (terrain.y_min + terrain.y_max) / 2,
            terrain.terrain_data.mean()
        ])
        plotter.camera_position = [
            (center[0] - 150, center[1] - 150, 50),
            center,
            (0, 0, 1)
        ]
    
    combined_path = output_dir / "all_terrains_combined.png"
    plotter.screenshot(str(combined_path))
    plotter.close()
    print(f"✓ 组合视图: {combined_path}")
    
    # 创建自定义复杂地形
    print("\n" + "-" * 60)
    print("创建自定义复杂地形...")
    
    base = Terrain.generate_flat(
        x_bounds=(-150, 150),
        y_bounds=(-150, 150),
        seafloor_z=-80.0,
        resolution=200
    )
    
    custom_terrain = (
        TerrainGenerator(base.terrain_data, x_bounds=(-150, 150), y_bounds=(-150, 150))
        .add_seamount(center=(50, 50), height=45, radius=60, shape='plateau')
        .add_seamount(center=(-60, -30), height=35, radius=45, shape='cone')
        .add_canyon(start=(-100, -100), end=(100, 80), depth=30, width=40)
        .add_ridge(start=(-80, 60), end=(80, -60), height=25, width=35)
        .add_fractal(scale=10, octaves=4)
        .add_noise(amplitude=3.0)
        .build()
    )
    
    print(f"  深度范围: [{custom_terrain.terrain_data.min():.0f}, {custom_terrain.terrain_data.max():.0f}]m")
    
    plotter = visualize_terrain_preset(custom_terrain, "Custom Complex")
    custom_path = output_dir / "terrain_custom_complex.png"
    plotter.screenshot(str(custom_path))
    plotter.close()
    print(f"  ✓ 截图: {custom_path}")
    
    # 交互式查看器
    print("\n" + "=" * 60)
    print("打开交互式查看器...")
    print("(关闭窗口后结束)")
    print("=" * 60)
    
    # 使用最复杂的地形打开交互式窗口
    terrain = TerrainPreset.complex()
    plotter = pv.Plotter(window_size=(1400, 900))
    plotter.set_background('#87CEEB', top='#E0F4FF')
    
    mesh = create_terrain_mesh(terrain)
    plotter.add_mesh(
        mesh,
        scalars=mesh.points[:, 2],
        cmap='gist_earth',
        show_scalar_bar=True,
        scalar_bar_args={'title': 'Depth (m)', 'color': 'black'}
    )
    
    # 添加海面
    x = np.linspace(terrain.x_min, terrain.x_max, 80)
    y = np.linspace(terrain.y_min, terrain.y_max, 80)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)
    sea_surface = pv.StructuredGrid(X, Y, Z)
    plotter.add_mesh(sea_surface, color='#1E90FF', opacity=0.25)
    
    center = np.array([
        (terrain.x_min + terrain.x_max) / 2,
        (terrain.y_min + terrain.y_max) / 2,
        terrain.terrain_data.mean()
    ])
    plotter.camera_position = [
        (center[0] - 200, center[1] - 200, 80),
        center,
        (0, 0, 1)
    ]
    
    plotter.add_axes()
    screenshot_path2 = output_dir / "terrain_interactive.png"
    plotter.show(screenshot=str(screenshot_path2), auto_close=True)
    
    print("\n" + "=" * 60)
    print(f"✓ 完成！所有截图已保存到 {output_dir}/")
    print("=" * 60)


if __name__ == '__main__':
    main()
