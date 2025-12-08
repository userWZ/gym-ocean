"""
演示：为不同 AUV 任务采样地形

每个任务都有预定义的地形区间，初始化时从区间内随机采样一块地形。
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def demo_terrain_sampling():
    """演示为不同任务采样地形"""
    
    from gym_ocean.environment.terrain import (
        GEBCOTerrainSampler,
        TASK_TERRAIN_CONFIGS,
    )
    
    # GEBCO 文件路径
    gebco_path = (
        Path(__file__).parent.parent / 
        'gym_ocean' / 'visualization' / 'resources' / 'gebco' / 
        'gebco_2025_Taiwan_NE_Mixed.nc'
    )
    
    print("="*70)
    print("AUV 任务地形采样演示")
    print("="*70)
    
    # 创建采样器
    sampler = GEBCOTerrainSampler(str(gebco_path))
    
    # 列出所有可用任务
    print("\n可用任务:")
    for task in sampler.list_tasks():
        info = sampler.get_region_info(task)
        print(f"  - {task}: {info['size_m']}m region, depth {info['depth_range_m']}m")
    
    # 为每个任务采样地形
    tasks = ['hover', 'path_following', 'trajectory_tracking', 'docking', 'data_collection']
    
    fig = plt.figure(figsize=(16, 12))
    
    # 全局视图显示采样区域
    ax_overview = fig.add_subplot(2, 3, 1)
    
    # 绘制 GEBCO 全图
    X = sampler.gebco.x_mesh / 1000
    Y = sampler.gebco.y_mesh / 1000
    Z = sampler.gebco.terrain_data.T
    
    ax_overview.contourf(X, Y, Z, levels=30, cmap='terrain', alpha=0.8)
    ax_overview.contour(X, Y, Z, levels=[0], colors='red', linewidths=1)
    ax_overview.set_xlabel('X (km)')
    ax_overview.set_ylabel('Y (km)')
    ax_overview.set_title('GEBCO Region with Task Sampling Areas')
    
    # 绘制各任务的采样区间
    colors = plt.cm.Set1(np.linspace(0, 1, len(tasks)))
    
    for task, color in zip(tasks, colors):
        config = TASK_TERRAIN_CONFIGS[task]
        x_min, x_max = config.x_range[0]/1000, config.x_range[1]/1000
        y_min, y_max = config.y_range[0]/1000, config.y_range[1]/1000
        
        rect = plt.Rectangle(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            fill=False, edgecolor=color, linewidth=2,
            linestyle='--', label=task
        )
        ax_overview.add_patch(rect)
    
    ax_overview.legend(loc='upper right', fontsize=8)
    ax_overview.set_aspect('equal')
    
    # 为每个任务采样并可视化
    print("\n采样结果:")
    
    for idx, task in enumerate(tasks):
        print(f"\n【{task}】")
        
        # 采样地形（使用不同的随机种子）
        terrain = sampler.sample_for_task(task, seed=42 + idx)
        
        X_t, Y_t, Z_t = terrain.get_terrain_grid()
        variation = Z_t.max() - Z_t.min()
        
        print(f"  - 中心: ({(terrain.x_min + terrain.x_max)/2/1000:.2f} km, "
              f"{(terrain.y_min + terrain.y_max)/2/1000:.2f} km)")
        print(f"  - 大小: {terrain.x_max - terrain.x_min:.0f}m × {terrain.y_max - terrain.y_min:.0f}m")
        print(f"  - 深度: [{Z_t.min():.0f}, {Z_t.max():.0f}]m")
        print(f"  - 变化: {variation:.0f}m")
        
        # 3D 可视化
        ax = fig.add_subplot(2, 3, idx + 2, projection='3d')
        surf = ax.plot_surface(X_t, Y_t, Z_t, cmap='terrain', alpha=0.9)
        ax.set_xlabel('X (m)', fontsize=8)
        ax.set_ylabel('Y (m)', fontsize=8)
        ax.set_zlabel('Z (m)', fontsize=8)
        ax.set_title(f'{task}\n{Z_t.max()-Z_t.min():.0f}m variation', fontsize=10)
        ax.view_init(elev=35, azim=45)
        ax.tick_params(labelsize=6)
    
    plt.tight_layout()
    plt.savefig('demo_output/task_terrain_sampling.png', dpi=150, bbox_inches='tight')
    print("\nSaved: demo_output/task_terrain_sampling.png")
    plt.show()


def demo_multiple_samples():
    """演示同一任务的多次随机采样"""
    
    from gym_ocean.environment.terrain import GEBCOTerrainSampler
    
    gebco_path = (
        Path(__file__).parent.parent / 
        'gym_ocean' / 'visualization' / 'resources' / 'gebco' / 
        'gebco_2025_Taiwan_NE_Mixed.nc'
    )
    
    sampler = GEBCOTerrainSampler(str(gebco_path))
    
    print("\n" + "="*70)
    print("同一任务的多次随机采样（path_following）")
    print("="*70)
    
    fig = plt.figure(figsize=(15, 8))
    
    # 采样 6 次
    for i in range(6):
        terrain = sampler.sample_for_task('path_following', seed=i * 100)
        
        X, Y, Z = terrain.get_terrain_grid()
        variation = Z.max() - Z.min()
        
        ax = fig.add_subplot(2, 3, i + 1, projection='3d')
        ax.plot_surface(X, Y, Z, cmap='terrain', alpha=0.9)
        ax.set_xlabel('X (m)', fontsize=8)
        ax.set_ylabel('Y (m)', fontsize=8)
        ax.set_zlabel('Z (m)', fontsize=8)
        ax.set_title(f'Sample {i+1} (seed={i*100})\n'
                    f'Depth: [{Z.min():.0f}, {Z.max():.0f}]m\n'
                    f'Variation: {variation:.0f}m', fontsize=9)
        ax.view_init(elev=35, azim=45)
        ax.tick_params(labelsize=6)
        
        print(f"  Sample {i+1}: depth=[{Z.min():.0f}, {Z.max():.0f}]m, variation={variation:.0f}m")
    
    plt.tight_layout()
    plt.savefig('demo_output/multiple_terrain_samples.png', dpi=150, bbox_inches='tight')
    print("\nSaved: demo_output/multiple_terrain_samples.png")
    plt.show()


def demo_usage_in_env():
    """展示如何在环境中使用"""
    
    print("\n" + "="*70)
    print("在环境中使用地形采样")
    print("="*70)
    
    usage_code = '''
# 方式 1：使用便捷函数
from gym_ocean.environment.terrain import get_terrain_for_task

terrain = get_terrain_for_task('path_following', seed=42)

# 方式 2：使用采样器（更多控制）
from gym_ocean.environment.terrain import GEBCOTerrainSampler

sampler = GEBCOTerrainSampler('path/to/gebco.nc')
terrain = sampler.sample_for_task('hover', seed=123)

# 方式 3：自定义区域
from gym_ocean.environment.terrain import TerrainRegion

my_region = TerrainRegion(
    name='custom',
    x_range=(35000, 45000),
    y_range=(30000, 40000),
    size=350,
    depth_range=(60, 180),
    min_variation=40
)
terrain = sampler.sample_from_region(my_region)

# 在环境配置中使用
# （需要修改环境初始化代码以支持传入 terrain 对象）
'''
    print(usage_code)


if __name__ == '__main__':
    import os
    os.makedirs('demo_output', exist_ok=True)
    
    # 1. 为不同任务采样地形
    demo_terrain_sampling()
    
    # 2. 同一任务多次采样
    demo_multiple_samples()
    
    # 3. 展示使用方法
    demo_usage_in_env()
    
    print("\nDone!")
