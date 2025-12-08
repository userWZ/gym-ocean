"""
混合地形演示：真实 GEBCO 坡度 + 程序生成的细节特征

解决 GEBCO 分辨率不足的问题：
- GEBCO 提供大尺度的真实坡度（大陆坡）
- 程序生成提供小尺度的地形细节（礁石、沙丘、小山等）
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def compare_terrain_types():
    """对比不同类型的地形"""
    
    from gym_ocean.environment.terrain import (
        Terrain, TerrainGenerator, TerrainPresets
    )
    
    print("="*60)
    print("对比：真实地形 vs 程序生成地形")
    print("="*60)
    
    fig = plt.figure(figsize=(16, 10))
    
    # 1. 纯程序生成 - 有丰富细节
    print("\n1. 程序生成地形（有丰富细节）")
    terrain_procedural = TerrainPresets.complex(
        x_bounds=(0, 300),
        y_bounds=(0, 300),
        base_z=-80.0,
        resolution=100
    )
    
    X1, Y1, Z1 = terrain_procedural.get_terrain_grid()
    print(f"   深度范围: [{Z1.min():.0f}, {Z1.max():.0f}]m, 变化: {Z1.max()-Z1.min():.0f}m")
    
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.plot_surface(X1, Y1, Z1, cmap='terrain', alpha=0.9)
    ax1.set_title(f'Procedural (complex)\nVariation: {Z1.max()-Z1.min():.0f}m')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.view_init(elev=35, azim=45)
    
    # 2. 程序生成 - 海山
    print("\n2. 程序生成海山")
    terrain_seamount = TerrainPresets.seamount_chain(
        x_bounds=(0, 300),
        y_bounds=(0, 300),
        base_z=-80.0,
        resolution=100
    )
    
    X2, Y2, Z2 = terrain_seamount.get_terrain_grid()
    print(f"   深度范围: [{Z2.min():.0f}, {Z2.max():.0f}]m, 变化: {Z2.max()-Z2.min():.0f}m")
    
    ax2 = fig.add_subplot(2, 3, 2, projection='3d')
    ax2.plot_surface(X2, Y2, Z2, cmap='terrain', alpha=0.9)
    ax2.set_title(f'Procedural (seamount)\nVariation: {Z2.max()-Z2.min():.0f}m')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_zlabel('Z (m)')
    ax2.view_init(elev=35, azim=45)
    
    # 3. 程序生成 - 峡谷
    print("\n3. 程序生成峡谷")
    terrain_canyon = TerrainPresets.submarine_canyon(
        x_bounds=(0, 300),
        y_bounds=(0, 300),
        base_z=-80.0,
        resolution=100
    )
    
    X3, Y3, Z3 = terrain_canyon.get_terrain_grid()
    print(f"   深度范围: [{Z3.min():.0f}, {Z3.max():.0f}]m, 变化: {Z3.max()-Z3.min():.0f}m")
    
    ax3 = fig.add_subplot(2, 3, 3, projection='3d')
    ax3.plot_surface(X3, Y3, Z3, cmap='terrain', alpha=0.9)
    ax3.set_title(f'Procedural (canyon)\nVariation: {Z3.max()-Z3.min():.0f}m')
    ax3.set_xlabel('X (m)')
    ax3.set_ylabel('Y (m)')
    ax3.set_zlabel('Z (m)')
    ax3.view_init(elev=35, azim=45)
    
    # 4-6. 真实 GEBCO 地形（只有坡度）
    try:
        from gym_ocean.environment.terrain import GEBCOTerrainSampler
        
        gebco_path = (
            Path(__file__).parent.parent / 
            'gym_ocean' / 'visualization' / 'resources' / 'gebco' / 
            'gebco_2025_Taiwan_NE_Mixed.nc'
        )
        
        if gebco_path.exists():
            sampler = GEBCOTerrainSampler(str(gebco_path))
            
            for idx, size in enumerate([200, 300, 500]):
                terrain_real = sampler.gebco.extract_subregion(
                    center_x=39920, center_y=33760,
                    size_x=size, size_y=size,
                    resolution=100
                )
                
                # 调整坐标到 (0, size) 范围
                Xr, Yr, Zr = terrain_real.get_terrain_grid()
                Xr = Xr - Xr.min()
                Yr = Yr - Yr.min()
                
                print(f"\n{4+idx}. GEBCO {size}m: 深度[{Zr.min():.0f}, {Zr.max():.0f}]m, 变化: {Zr.max()-Zr.min():.0f}m")
                
                ax = fig.add_subplot(2, 3, 4 + idx, projection='3d')
                ax.plot_surface(Xr, Yr, Zr, cmap='terrain', alpha=0.9)
                ax.set_title(f'GEBCO Real ({size}m)\nVariation: {Zr.max()-Zr.min():.0f}m\n(Only slope, no detail)')
                ax.set_xlabel('X (m)')
                ax.set_ylabel('Y (m)')
                ax.set_zlabel('Z (m)')
                ax.view_init(elev=35, azim=45)
    except Exception as e:
        print(f"GEBCO loading failed: {e}")
    
    plt.tight_layout()
    plt.savefig('demo_output/terrain_comparison.png', dpi=150, bbox_inches='tight')
    print("\nSaved: demo_output/terrain_comparison.png")
    plt.show()


def create_hybrid_terrain():
    """创建混合地形：GEBCO 坡度 + 程序生成细节"""
    
    from gym_ocean.environment.terrain import (
        Terrain, TerrainGenerator, GEBCOTerrainSampler
    )
    
    print("\n" + "="*60)
    print("混合地形：GEBCO 坡度 + 程序生成细节")
    print("="*60)
    
    gebco_path = (
        Path(__file__).parent.parent / 
        'gym_ocean' / 'visualization' / 'resources' / 'gebco' / 
        'gebco_2025_Taiwan_NE_Mixed.nc'
    )
    
    if not gebco_path.exists():
        print("GEBCO file not found")
        return
    
    sampler = GEBCOTerrainSampler(str(gebco_path))
    
    # 提取 GEBCO 地形（作为基础坡度）
    size = 300
    gebco_terrain = sampler.gebco.extract_subregion(
        center_x=39920, center_y=33760,
        size_x=size, size_y=size,
        resolution=100
    )
    
    # 获取 GEBCO 的平均深度和坡度
    X, Y, Z_gebco = gebco_terrain.get_terrain_grid()
    mean_depth = Z_gebco.mean()
    
    print(f"\nGEBCO 基础:")
    print(f"  - 平均深度: {mean_depth:.0f}m")
    print(f"  - 深度变化: {Z_gebco.max() - Z_gebco.min():.0f}m (仅坡度)")
    
    # 创建程序生成的细节地形
    detail_terrain = (
        TerrainGenerator(Terrain.generate_flat(
            x_bounds=(gebco_terrain.x_min, gebco_terrain.x_max),
            y_bounds=(gebco_terrain.y_min, gebco_terrain.y_max),
            seafloor_z=0,  # 细节从 0 开始，后面叠加
            resolution=100
        ))
        # 添加小型礁石/岩石
        .add_seamount(center=(X.mean()-30, Y.mean()+20), height=8, radius=15, shape='cone')
        .add_seamount(center=(X.mean()+40, Y.mean()-30), height=6, radius=12, shape='gaussian')
        .add_seamount(center=(X.mean()+20, Y.mean()+40), height=5, radius=10, shape='plateau')
        # 添加小峡谷/沟壑
        .add_canyon(
            start=(X.min()+20, Y.min()+50),
            end=(X.max()-50, Y.max()-20),
            depth=5, width=15
        )
        # 添加自然噪声（沙丘、碎石）
        .add_fractal(scale=3, octaves=4, persistence=0.5)
        .add_noise(amplitude=1.5, smoothness=1.5)
        .build()
    )
    
    _, _, Z_detail = detail_terrain.get_terrain_grid()
    
    print(f"\n程序生成细节:")
    print(f"  - 特征高度: {Z_detail.max() - Z_detail.min():.1f}m")
    
    # 混合：GEBCO 坡度 + 程序细节
    Z_hybrid = Z_gebco + Z_detail
    
    print(f"\n混合地形:")
    print(f"  - 深度范围: [{Z_hybrid.min():.0f}, {Z_hybrid.max():.0f}]m")
    print(f"  - 总变化: {Z_hybrid.max() - Z_hybrid.min():.0f}m")
    
    # 可视化对比
    fig = plt.figure(figsize=(16, 5))
    
    # 调整坐标到 (0, size)
    X_plot = X - X.min()
    Y_plot = Y - Y.min()
    
    # 1. GEBCO 原始
    ax1 = fig.add_subplot(1, 3, 1, projection='3d')
    ax1.plot_surface(X_plot, Y_plot, Z_gebco, cmap='terrain', alpha=0.9)
    ax1.set_title(f'GEBCO Only\n(Slope only, {Z_gebco.max()-Z_gebco.min():.0f}m variation)')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.view_init(elev=35, azim=45)
    
    # 2. 程序细节
    ax2 = fig.add_subplot(1, 3, 2, projection='3d')
    ax2.plot_surface(X_plot, Y_plot, Z_detail + mean_depth, cmap='terrain', alpha=0.9)
    ax2.set_title(f'Procedural Detail Only\n(Rocks, ridges, noise)')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_zlabel('Z (m)')
    ax2.view_init(elev=35, azim=45)
    
    # 3. 混合
    ax3 = fig.add_subplot(1, 3, 3, projection='3d')
    ax3.plot_surface(X_plot, Y_plot, Z_hybrid, cmap='terrain', alpha=0.9)
    ax3.set_title(f'Hybrid (GEBCO + Detail)\n({Z_hybrid.max()-Z_hybrid.min():.0f}m variation)')
    ax3.set_xlabel('X (m)')
    ax3.set_ylabel('Y (m)')
    ax3.set_zlabel('Z (m)')
    ax3.view_init(elev=35, azim=45)
    
    plt.tight_layout()
    plt.savefig('demo_output/hybrid_terrain.png', dpi=150, bbox_inches='tight')
    print("\nSaved: demo_output/hybrid_terrain.png")
    plt.show()
    
    # 创建混合 Terrain 对象
    hybrid_terrain = Terrain(
        terrain_data=Z_hybrid,
        x_bounds=(gebco_terrain.x_min, gebco_terrain.x_max),
        y_bounds=(gebco_terrain.y_min, gebco_terrain.y_max),
        use_ned=True
    )
    
    return hybrid_terrain


def recommend_approach():
    """推荐方案"""
    
    print("\n" + "="*60)
    print("推荐方案")
    print("="*60)
    
    print("""
┌─────────────────────────────────────────────────────────────┐
│                    地形选择建议                              │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  方案 A：纯程序生成（推荐用于训练）                          │
│  ────────────────────────────────────────                   │
│  - 使用 TerrainPresets.complex() 等                         │
│  - 优点：地形细节丰富，可控性强                              │
│  - 适用：RL 训练，需要多样化地形                             │
│                                                             │
│  方案 B：混合地形（推荐用于仿真验证）                        │
│  ────────────────────────────────────────                   │
│  - GEBCO 坡度 + 程序生成细节                                │
│  - 优点：有真实坡度，也有局部特征                            │
│  - 适用：希望接近真实环境的测试                              │
│                                                             │
│  方案 C：纯 GEBCO（推荐用于大范围导航）                      │
│  ────────────────────────────────────────                   │
│  - 使用更大区域 (1-5 km)                                    │
│  - 优点：真实的大尺度地形                                    │
│  - 适用：长距离导航测试                                      │
│                                                             │
└─────────────────────────────────────────────────────────────┘
""")


if __name__ == '__main__':
    import os
    os.makedirs('demo_output', exist_ok=True)
    
    # 1. 对比不同类型地形
    compare_terrain_types()
    
    # 2. 创建混合地形
    create_hybrid_terrain()
    
    # 3. 推荐方案
    recommend_approach()
    
    print("\nDone!")
