"""
PyVista 3D 环境可视化演示

使用 PyVista 构建包含以下元素的完整海洋环境：
- 海面波浪 (JONSWAP 波谱)
- 海底地形 (复杂地形)
- 洋流场 (箭头可视化)
- AUV 模型
"""

import numpy as np
from pathlib import Path

# 检查 PyVista
try:
    import pyvista as pv
    from pyvista import themes
    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False
    print("PyVista 未安装，请运行: pip install pyvista")
    exit(1)


class JONSWAPWaveGenerator:
    """JONSWAP 波谱生成器 - 真实海浪高度（0.5-2m）"""
    
    def __init__(self, alpha=0.0001, gamma=3.3, f_p=0.1, n_freq=8, n_dir=8, wave_height=1.0):
        """
        Args:
            alpha: Phillips 常数（降低以减小波高）
            gamma: 峰值增强因子
            f_p: 峰值频率
            wave_height: 目标有效波高 (m)，典型值 0.5-3m
        """
        self.alpha = alpha
        self.gamma = gamma
        self.f_p = f_p
        self.g = 9.81
        self.wave_height = wave_height
        
        # 频率和方向
        self.f = np.linspace(0.05, 3 * f_p, n_freq)
        self.theta = np.linspace(-np.pi/2, np.pi/2, n_dir)
        
        # 计算波谱
        self.amplitudes = self._compute_amplitudes()
        self.phases = np.random.rand(n_freq, n_dir) * 2 * np.pi
        self.omega = 2 * np.pi * self.f
        self.k = self.omega**2 / self.g
        
    def _compute_amplitudes(self):
        """计算波幅 - 归一化到目标波高"""
        amplitudes = np.zeros((len(self.f), len(self.theta)))
        for i, f in enumerate(self.f):
            sigma = 0.07 if f <= self.f_p else 0.09
            S = (self.alpha * self.g**2 / (f**5)) * np.exp(-1.25 * (self.f_p/f)**4)
            S *= self.gamma ** np.exp(-((f - self.f_p)**2) / (2 * sigma**2 * self.f_p**2))
            amplitudes[i, :] = np.sqrt(2 * S * (self.f[1] - self.f[0]) / len(self.theta))
        
        # 归一化：使有效波高约等于目标值
        # Hs ≈ 4 * std(elevation) ≈ 4 * sqrt(sum(a^2)/2)
        current_hs = 4 * np.sqrt(np.sum(amplitudes**2) / 2)
        if current_hs > 0:
            scale = self.wave_height / current_hs
            amplitudes *= scale
        
        return amplitudes
    
    def generate_surface(self, x, y, t=0):
        """生成波浪表面"""
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)
        
        for i, (f, omega, k) in enumerate(zip(self.f, self.omega, self.k)):
            for j, theta in enumerate(self.theta):
                kx = k * np.cos(theta)
                ky = k * np.sin(theta)
                Z += self.amplitudes[i, j] * np.cos(
                    kx * X + ky * Y - omega * t + self.phases[i, j]
                )
        return X, Y, Z


def create_terrain_mesh(terrain, subsample=2):
    """从 Terrain 对象创建 PyVista 网格"""
    X, Y, Z = terrain.get_terrain_grid()
    
    # 降采样以提高性能
    X = X[::subsample, ::subsample]
    Y = Y[::subsample, ::subsample]
    Z = Z[::subsample, ::subsample]
    
    # 创建结构化网格
    grid = pv.StructuredGrid(X, Y, Z)
    return grid


def create_wave_mesh(bounds, t=0, resolution=50):
    """创建波浪表面网格"""
    wave_gen = JONSWAPWaveGenerator()
    
    x = np.linspace(bounds['x'][0], bounds['x'][1], resolution)
    y = np.linspace(bounds['y'][0], bounds['y'][1], resolution)
    
    X, Y, Z = wave_gen.generate_surface(x, y, t)
    
    # 创建结构化网格
    grid = pv.StructuredGrid(X, Y, Z)
    return grid


def create_auv_mesh(position, attitude, length=2.0):
    """创建简化的 AUV 模型"""
    # 创建圆柱体作为主体
    body = pv.Cylinder(
        center=(0, 0, 0),
        direction=(1, 0, 0),
        radius=length * 0.15,
        height=length * 0.8
    )
    
    # 创建锥体作为头部
    nose = pv.Cone(
        center=(length * 0.5, 0, 0),
        direction=(1, 0, 0),
        height=length * 0.3,
        radius=length * 0.15
    )
    
    # 创建尾部
    tail = pv.Cone(
        center=(-length * 0.5, 0, 0),
        direction=(-1, 0, 0),
        height=length * 0.2,
        radius=length * 0.15
    )
    
    # 合并
    auv = body + nose + tail
    
    # 旋转（根据姿态）
    auv.rotate_z(np.degrees(attitude[2]), inplace=True)  # yaw
    auv.rotate_y(np.degrees(attitude[1]), inplace=True)  # pitch
    auv.rotate_x(np.degrees(attitude[0]), inplace=True)  # roll
    
    # 平移到位置
    auv.translate(position, inplace=True)
    
    return auv


def create_current_field_advanced(ocean_env, bounds, z_level=-20, resolution=15):
    """
    高级洋流场可视化 - 展示完整的多尺度结构
    
    支持 OceanEnvironment 的三个尺度：
    - 大尺度：背景流 + 潮汐
    - 中尺度：涡旋场 (Eddy Field)
    - 小尺度：湍流扰动
    
    使用流线而非箭头，更好地展示涡旋结构
    """
    x = np.linspace(bounds['x'][0], bounds['x'][1], resolution)
    y = np.linspace(bounds['y'][0], bounds['y'][1], resolution)
    X, Y = np.meshgrid(x, y)
    
    # 采样速度场
    U = np.zeros_like(X)
    V = np.zeros_like(Y)
    W = np.zeros_like(X)
    
    for i in range(resolution):
        for j in range(resolution):
            pos = np.array([X[i, j], Y[i, j], z_level])
            try:
                if hasattr(ocean_env, 'get_velocity'):
                    vel = ocean_env.get_velocity(pos, 0)
                else:
                    state = np.zeros(12)
                    state[0:3] = pos
                    vel = ocean_env(state)
                    vel = np.array(vel[:3]) if len(vel) > 3 else np.array(vel)
                U[i, j] = vel[0]
                V[i, j] = vel[1]
                W[i, j] = vel[2] if len(vel) > 2 else 0
            except:
                pass
    
    return X, Y, U, V, W, z_level


def create_streamlines_mesh(X, Y, U, V, z_level, n_seeds=50):
    """从速度场创建流线"""
    # 创建结构化网格
    grid = pv.RectilinearGrid(X[0, :], Y[:, 0], [z_level])
    
    # 添加速度向量
    vectors = np.zeros((grid.n_points, 3))
    for i, (xi, yi) in enumerate(zip(grid.points[:, 0], grid.points[:, 1])):
        # 找到最近的网格点
        ix = np.argmin(np.abs(X[0, :] - xi))
        iy = np.argmin(np.abs(Y[:, 0] - yi))
        if ix < U.shape[1] and iy < U.shape[0]:
            vectors[i] = [U[iy, ix], V[iy, ix], 0]
    
    grid['velocity'] = vectors
    grid.set_active_vectors('velocity')
    
    # 生成种子点
    x_seeds = np.linspace(X.min(), X.max(), int(np.sqrt(n_seeds)))
    y_seeds = np.linspace(Y.min(), Y.max(), int(np.sqrt(n_seeds)))
    seed_points = []
    for xs in x_seeds:
        for ys in y_seeds:
            seed_points.append([xs, ys, z_level])
    seeds = pv.PolyData(np.array(seed_points))
    
    # 生成流线
    try:
        streamlines = grid.streamlines_from_source(
            seeds,
            vectors='velocity',
            integration_direction='both',
            max_time=200,
            initial_step_length=2.0,
        )
        return streamlines
    except:
        return None


def create_eddy_visualization(ocean_env, z_level=-20):
    """可视化涡旋中心和旋转方向"""
    meshes = []
    
    if not hasattr(ocean_env, 'eddy_field'):
        return None
    
    eddy_field = ocean_env.eddy_field
    if not hasattr(eddy_field, '_eddies') or not eddy_field._eddies:
        return None
    
    for eddy in eddy_field._eddies:
        center = eddy.center
        radius = eddy.radius
        rotation = eddy.rotation  # 1 = 逆时针, -1 = 顺时针
        
        # 涡旋中心标记
        center_3d = np.array([center[0], center[1], z_level])
        
        # 创建圆环表示涡旋范围
        ring = pv.Disc(
            center=center_3d,
            inner=radius * 0.8,
            outer=radius,
            normal=(0, 0, 1),
            r_res=1,
            c_res=36
        )
        meshes.append(('ring', ring, rotation))
        
        # 涡旋中心点
        center_point = pv.Sphere(radius=3, center=center_3d)
        meshes.append(('center', center_point, rotation))
    
    return meshes


def create_current_arrows_2d(current_func, bounds, z_level=-20, n_points=10, line_length=4.0):
    """2D 平面风格的洋流箭头 - 使用线段和小三角"""
    x = np.linspace(bounds['x'][0] + 15, bounds['x'][1] - 15, n_points)
    y = np.linspace(bounds['y'][0] + 15, bounds['y'][1] - 15, n_points)
    
    lines = []
    tips = []
    
    for xi in x:
        for yi in y:
            pos = np.array([xi, yi, z_level])
            try:
                if hasattr(current_func, 'get_velocity'):
                    vel = current_func.get_velocity(pos, 0)
                else:
                    state = np.zeros(12)
                    state[0:3] = pos
                    vel = current_func(state)
                    vel = np.array(vel[:3]) if len(vel) > 3 else np.array(vel)
                
                mag = np.linalg.norm(vel[:2])
                if mag > 0.02:
                    # 归一化方向
                    direction = vel / np.linalg.norm(vel)
                    
                    # 计算线段端点
                    length = min(mag * line_length + 1.5, 6.0)
                    end_pos = pos + direction * length
                    
                    # 创建线段
                    line = pv.Line(pos, end_pos)
                    lines.append(line)
                    
                    # 创建小箭头尖端
                    tip = pv.Cone(
                        center=end_pos + direction * 0.3,
                        direction=direction,
                        height=0.8,
                        radius=0.3,
                        resolution=8
                    )
                    tips.append(tip)
            except:
                pass
    
    if not lines:
        return None, None
    
    # 合并线段和箭头
    merged_lines = lines[0].merge(lines[1:]) if len(lines) > 1 else lines[0]
    merged_tips = tips[0].merge(tips[1:]) if len(tips) > 1 else tips[0]
    
    return merged_lines, merged_tips


def create_vortex_spiral(center, radius, rotation, z_top=0, z_bottom=-60, n_turns=3, n_points_per_turn=30, phase=0.0):
    """
    创建漩涡螺旋效果
    
    Args:
        center: 涡旋中心 [x, y]
        radius: 涡旋半径
        rotation: 旋转方向 (1=逆时针, -1=顺时针)
        z_top: 顶部深度（海面）
        z_bottom: 底部深度
        n_turns: 螺旋圈数
        n_points_per_turn: 每圈点数
        phase: 旋转相位（用于动画）
    """
    n_points = n_turns * n_points_per_turn
    
    # 参数化螺旋 - 添加相位偏移实现旋转动画
    t = np.linspace(0, n_turns * 2 * np.pi, n_points) + phase
    z = np.linspace(z_top, z_bottom, n_points)
    
    # 半径从外向内收缩
    r = radius * (1 - 0.7 * np.linspace(0, 1, n_points))
    
    # 螺旋坐标
    x = center[0] + r * np.cos(rotation * t)
    y = center[1] + r * np.sin(rotation * t)
    
    # 创建点
    points = np.column_stack([x, y, z])
    
    # 创建样条曲线
    spline = pv.Spline(points, n_points * 2)
    
    # 创建管道效果 - 更细的管道
    tube = spline.tube(radius=0.3, n_sides=8)
    
    return tube, spline


def create_vortex_funnel(center, radius, rotation, z_top=0, z_bottom=-50):
    """
    创建漏斗状漩涡效果
    """
    n_rings = 15
    meshes = []
    
    for i in range(n_rings):
        # 深度
        z = z_top - (z_top - z_bottom) * (i / n_rings)
        # 半径逐渐收缩
        r = radius * (1 - 0.6 * (i / n_rings))
        
        # 创建圆环
        ring = pv.Disc(
            center=[center[0], center[1], z],
            inner=r * 0.9,
            outer=r,
            normal=(0, 0, 1),
            r_res=1,
            c_res=36
        )
        meshes.append(ring)
    
    # 合并所有圆环
    if meshes:
        return meshes[0].merge(meshes[1:])
    return None


def create_obstacles_mesh(obstacles):
    """创建障碍物网格"""
    if not obstacles:
        return None
    
    meshes = []
    for obs in obstacles:
        sphere = pv.Sphere(radius=obs.radius, center=obs.position)
        meshes.append(sphere)
    
    if meshes:
        return meshes[0].merge(meshes[1:]) if len(meshes) > 1 else meshes[0]
    return None


def visualize_environment():
    """主可视化函数"""
    
    print("="*60)
    print("PyVista 3D 海洋环境可视化")
    print("="*60)
    
    # 创建环境
    from gym_ocean.envs import PathFollowingEnv
    from gym_ocean.config import EnvironsConfig
    
    print("\n创建环境...")
    
    # 自定义洋流配置，使涡旋在可视范围内
    from gym_ocean.environment.ocean.configs import (
        OceanConfig, EddyFieldConfig, EddyConfig, 
        MeanCurrentConfig, TurbulenceConfig
    )
    
    # 创建涡旋配置 - 在地形范围内
    eddy_configs = [
        EddyConfig(
            center=np.array([30.0, 20.0]),
            strength=0.5,
            radius=25.0,
            rotation=1,  # 逆时针
            depth_range=(-100.0, 0.0)
        ),
        EddyConfig(
            center=np.array([90.0, -20.0]),
            strength=0.4,
            radius=20.0,
            rotation=-1,  # 顺时针
            depth_range=(-100.0, 0.0)
        ),
        EddyConfig(
            center=np.array([60.0, 30.0]),
            strength=0.6,
            radius=30.0,
            rotation=1,  # 逆时针
            depth_range=(-100.0, 0.0)
        ),
    ]
    
    ocean_config = OceanConfig(
        mean_current=MeanCurrentConfig(
            enabled=True,
            strength=0.4,
            ou_enabled=True,
            ou_intensity=0.1,
        ),
        eddy_field=EddyFieldConfig(
            enabled=True,
            eddies=eddy_configs,
            model='gaussian',
        ),
        turbulence=TurbulenceConfig(
            enabled=True,
            intensity=0.08,
            time_scale=2.0,
        ),
        bounds=((-50, 150), (-80, 80)),
    )
    
    from gym_ocean.config import Config
    
    # 使用 expert 配置，获得复杂地形和障碍物
    config = Config.from_yaml('path_following/curriculum/expert')
    env = PathFollowingEnv(env_config=config, render_mode=None)
    
    obs, info = env.reset(seed=42)
    
    # 手动设置涡旋到 OceanEnvironment
    if hasattr(env, 'current') and hasattr(env.current, 'eddy_field'):
        print("  手动添加涡旋...")
        env.current.eddy_field._eddies = eddy_configs
        env.current.eddy_field.config.enabled = True
    
    # 获取组件
    terrain = env.terrain
    current = env.current
    obstacles = env.obstacles
    vehicle = env.vehicle
    path = env.path
    
    print(f"  地形: [{terrain.terrain_data.min():.0f}, {terrain.terrain_data.max():.0f}]m")
    print(f"  障碍物: {len(obstacles)} 个")
    print(f"  AUV 位置: {vehicle.position}")
    
    # 计算边界
    bounds = {
        'x': (terrain.x_min, terrain.x_max),
        'y': (terrain.y_min, terrain.y_max),
        'z': (terrain.terrain_data.min(), 10)
    }
    
    print("\n创建 3D 网格...")
    
    # 创建 PyVista 场景 - 更真实的配色
    plotter = pv.Plotter(window_size=(1600, 1000), off_screen=False)
    # 海洋天空渐变背景
    plotter.set_background('#87CEEB', top='#E0F4FF')  # 天蓝到浅蓝
    
    # 1. 添加地形 - 使用海洋地形配色
    print("  添加地形...")
    terrain_mesh = create_terrain_mesh(terrain, subsample=2)
    plotter.add_mesh(
        terrain_mesh,
        scalars=terrain_mesh.points[:, 2],
        cmap='gist_earth',  # 更自然的地形色
        show_scalar_bar=True,
        scalar_bar_args={'title': 'Depth (m)', 'color': 'black'}
    )
    
    # 2. 添加波浪表面 - 半透明海水
    print("  添加波浪表面...")
    wave_mesh = create_wave_mesh(bounds, t=0, resolution=80)
    plotter.add_mesh(
        wave_mesh,
        color='#1E90FF',  # 道奇蓝
        opacity=0.35,     # 更透明
        smooth_shading=True,
        specular=0.5,     # 添加光泽
        specular_power=15
    )
    
    # 3. 添加障碍物 - 深色岩石
    if obstacles:
        print(f"  添加障碍物 ({len(obstacles)} 个)...")
        obs_mesh = create_obstacles_mesh(obstacles)
        if obs_mesh:
            plotter.add_mesh(
                obs_mesh, 
                color='#4A4A4A',  # 深灰色（岩石）
                opacity=0.85,
                smooth_shading=True
            )
    
    # 4. 添加洋流场 - 多层可视化
    print("  添加洋流场...")
    print(f"    洋流类型: {type(current).__name__}")
    
    # 获取真正的 OceanEnvironment 对象
    ocean_env = current
    
    # 检查是否有 eddy_field
    if hasattr(ocean_env, 'eddy_field'):
        eddies = getattr(ocean_env.eddy_field, '_eddies', [])
        print(f"    涡旋数量: {len(eddies)}")
        for i, e in enumerate(eddies):
            print(f"      涡旋 {i}: center={e.center}, r={e.radius:.1f}, rotation={e.rotation}")
    
    # 4a. 绘制洋流箭头 - 2D 线段风格，更简洁
    arrow_count = 0
    for z_lvl, color, opacity in [(-18, '#5B9BD5', 0.6), (-38, '#2E75B6', 0.5)]:
        lines, tips = create_current_arrows_2d(ocean_env, bounds, z_level=z_lvl, n_points=9, line_length=5.0)
        if lines:
            plotter.add_mesh(lines, color=color, opacity=opacity, line_width=2)
            plotter.add_mesh(tips, color=color, opacity=opacity, smooth_shading=True)
            arrow_count += 1
    print(f"    洋流箭头层数: {arrow_count}")
    
    # 4b. 绘制漩涡效果 - 从海面开始向下延伸
    if hasattr(ocean_env, 'eddy_field') and hasattr(ocean_env.eddy_field, '_eddies'):
        eddies = ocean_env.eddy_field._eddies
        if eddies:
            print(f"    绘制 {len(eddies)} 个漩涡...")
            for eddy in eddies:
                center = eddy.center
                radius = eddy.radius
                rotation = eddy.rotation
                
                # 创建螺旋漩涡效果 - 从海面(z=0)延伸到海底
                tube, spline = create_vortex_spiral(
                    center=center,
                    radius=radius,
                    rotation=rotation,
                    z_top=2,      # 略高于海面
                    z_bottom=-55,  # 延伸到深处
                    n_turns=4,
                    n_points_per_turn=40
                )
                
                # 螺旋管道 - 顺时针红色，逆时针蓝色
                spiral_color = '#FF6B6B' if rotation < 0 else '#4ECDC4'
                plotter.add_mesh(tube, color=spiral_color, opacity=0.6, smooth_shading=True)
                
                # 创建漏斗效果（多层圆环）
                funnel = create_vortex_funnel(
                    center=center,
                    radius=radius,
                    rotation=rotation,
                    z_top=0,
                    z_bottom=-45
                )
                if funnel:
                    funnel_color = '#FF4444' if rotation < 0 else '#44AAFF'
                    plotter.add_mesh(funnel, color=funnel_color, opacity=0.25)
    
    # 5. 添加路径 - 亮绿色
    if path and hasattr(path, 'waypoints'):
        print("  添加路径...")
        wp = path.waypoints
        path_line = pv.Spline(wp, n_points=100)
        plotter.add_mesh(path_line, color='#32CD32', line_width=4)  # 酸橙绿
        
        # 航点
        waypoints_mesh = pv.PolyData(wp)
        plotter.add_mesh(
            waypoints_mesh, 
            color='#228B22',  # 森林绿
            point_size=12, 
            render_points_as_spheres=True
        )
    
    # 6. 添加 AUV - 亮黄色（易于识别）
    print("  添加 AUV...")
    auv_mesh = create_auv_mesh(
        vehicle.position,
        vehicle.attitude if hasattr(vehicle, 'attitude') else np.zeros(3),
        length=4.0  # 稍大一点
    )
    plotter.add_mesh(auv_mesh, color='#FFD700', smooth_shading=True)  # 金色
    
    # 设置相机
    center = np.array([
        (bounds['x'][0] + bounds['x'][1]) / 2,
        (bounds['y'][0] + bounds['y'][1]) / 2,
        bounds['z'][0] / 2
    ])
    plotter.camera_position = [
        (center[0] - 150, center[1] - 150, 50),  # 相机位置
        center,  # 焦点
        (0, 0, 1)  # 上方向
    ]
    
    # 添加坐标轴
    plotter.add_axes()
    plotter.add_title("Ocean Environment: Terrain + Waves + Current + AUV", font_size=14)
    
    # 保存截图
    output_path = Path(__file__).parent / "output" / "pyvista_env_demo.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 显示场景并保存截图（关闭窗口后保存）
    print("\n显示 3D 场景 (关闭窗口后自动保存截图)...")
    plotter.show(screenshot=str(output_path))
    print(f"截图已保存: {output_path}")
    
    env.close()
    
    return str(output_path)


def record_auv_motion(n_steps=200, fps=20):
    """
    录制 AUV 运动过程的视频
    
    Args:
        n_steps: 仿真步数
        fps: 视频帧率
    """
    print("="*60)
    print("录制 AUV 运动视频")
    print("="*60)
    
    from gym_ocean.envs import PathFollowingEnv
    from gym_ocean.config import EnvironsConfig
    from gym_ocean.environment.ocean.configs import (
        OceanConfig, EddyFieldConfig, EddyConfig, 
        MeanCurrentConfig, TurbulenceConfig
    )
    
    # 创建涡旋
    eddy_configs = [
        EddyConfig(center=np.array([40.0, 10.0]), strength=0.4, radius=20.0, rotation=1, depth_range=(-100.0, 0.0)),
        EddyConfig(center=np.array([80.0, -15.0]), strength=0.3, radius=18.0, rotation=-1, depth_range=(-100.0, 0.0)),
    ]
    
    print("\n创建环境...")
    env = PathFollowingEnv(render_mode=None)
    
    obs, info = env.reset(seed=42)
    
    # 注入涡旋
    if hasattr(env, 'current') and hasattr(env.current, 'eddy_field'):
        env.current.eddy_field._eddies = eddy_configs
        env.current.eddy_field.config.enabled = True
    
    terrain = env.terrain
    current = env.current
    obstacles = env.obstacles
    vehicle = env.vehicle
    path = env.path
    
    bounds = {
        'x': (terrain.x_min, terrain.x_max),
        'y': (terrain.y_min, terrain.y_max),
        'z': (terrain.terrain_data.min(), 10)
    }
    
    print(f"  路径航点: {len(path.waypoints)}")
    print(f"  障碍物: {len(obstacles)} 个")
    
    # 收集轨迹
    print(f"\n运行仿真 {n_steps} 步...")
    positions = [vehicle.position.copy()]
    attitudes = [vehicle.attitude.copy() if hasattr(vehicle, 'attitude') else np.zeros(3)]
    
    for step in range(n_steps):
        # 简单的跟踪控制
        action = np.array([0.3, 0.0, 0.0])  # 前进
        obs, reward, terminated, truncated, info = env.step(action)
        
        positions.append(vehicle.position.copy())
        attitudes.append(vehicle.attitude.copy() if hasattr(vehicle, 'attitude') else np.zeros(3))
        
        if terminated or truncated:
            print(f"  Episode 结束于 step {step}")
            break
    
    positions = np.array(positions)
    attitudes = np.array(attitudes)
    print(f"  轨迹长度: {len(positions)} 点")
    
    # 创建静态场景元素
    print("\n创建 3D 场景...")
    
    plotter = pv.Plotter(window_size=(1280, 720), off_screen=True)
    plotter.set_background('#87CEEB', top='#E0F4FF')
    
    # 地形
    terrain_mesh = create_terrain_mesh(terrain, subsample=2)
    plotter.add_mesh(terrain_mesh, scalars=terrain_mesh.points[:, 2], cmap='gist_earth', show_scalar_bar=False)
    
    # 波浪
    wave_mesh = create_wave_mesh(bounds, t=0, resolution=60)
    plotter.add_mesh(wave_mesh, color='#1E90FF', opacity=0.3, smooth_shading=True)
    
    # 障碍物
    if obstacles:
        obs_mesh = create_obstacles_mesh(obstacles)
        if obs_mesh:
            plotter.add_mesh(obs_mesh, color='#4A4A4A', opacity=0.8, smooth_shading=True)
    
    # 路径
    if path and hasattr(path, 'waypoints'):
        wp = path.waypoints
        path_line = pv.Spline(wp, n_points=100)
        plotter.add_mesh(path_line, color='#32CD32', line_width=3)
    
    # 漩涡 - 动态螺旋线
    vortex_actors = []  # 存储涡旋 actors 用于动态更新
    eddy_list = []
    if hasattr(current, 'eddy_field') and hasattr(current.eddy_field, '_eddies'):
        eddy_list = current.eddy_field._eddies
        # 初始涡旋（将在动画中更新）
        for eddy in eddy_list:
            tube, _ = create_vortex_spiral(eddy.center, eddy.radius, eddy.rotation, z_top=2, z_bottom=-50, n_turns=3, phase=0)
            color = '#FF6B6B' if eddy.rotation < 0 else '#4ECDC4'
            actor = plotter.add_mesh(tube, color=color, opacity=0.5)
            vortex_actors.append((actor, eddy, color))
    
    # 动态元素的 actors
    trajectory_actor = None
    auv_actor = None
    current_lines_actor = None
    current_tips_actor = None
    
    # 设置相机
    center = np.array([
        (bounds['x'][0] + bounds['x'][1]) / 2,
        (bounds['y'][0] + bounds['y'][1]) / 2,
        -30
    ])
    
    # 录制视频
    output_path = Path(__file__).parent / "output" / "auv_motion.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n录制视频: {output_path}")
    print(f"  帧数: {len(positions)}, FPS: {fps}")
    print("  洋流实时更新: 已启用")
    
    plotter.open_movie(str(output_path), framerate=fps, quality=8)
    
    # 模拟时间步长
    dt = 0.1
    
    for frame_idx in range(len(positions)):
        # 更新洋流状态（湍流 + OU 过程）
        if hasattr(current, 'simulate_step'):
            current.simulate_step(dt)
        
        # 更新洋流箭头（每 5 帧更新一次以提高性能）
        if frame_idx % 5 == 0:
            # 移除旧洋流
            if current_lines_actor is not None:
                plotter.remove_actor(current_lines_actor)
            if current_tips_actor is not None:
                plotter.remove_actor(current_tips_actor)
            
            # 创建新洋流箭头
            lines, tips = create_current_arrows_2d(current, bounds, z_level=-20, n_points=8, line_length=4.0)
            if lines:
                current_lines_actor = plotter.add_mesh(lines, color='#5B9BD5', opacity=0.5, line_width=2)
                current_tips_actor = plotter.add_mesh(tips, color='#5B9BD5', opacity=0.5)
        
        # 更新涡旋螺旋线（每 3 帧更新，让它旋转起来）
        if frame_idx % 3 == 0 and vortex_actors:
            # 计算旋转相位 - 随时间增加
            phase = frame_idx * 0.15  # 旋转速度
            
            # 更新每个涡旋
            new_vortex_actors = []
            for old_actor, eddy, color in vortex_actors:
                plotter.remove_actor(old_actor)
                tube, _ = create_vortex_spiral(
                    eddy.center, eddy.radius, eddy.rotation,
                    z_top=2, z_bottom=-50, n_turns=3,
                    phase=phase * eddy.rotation  # 根据旋转方向调整相位
                )
                new_actor = plotter.add_mesh(tube, color=color, opacity=0.5)
                new_vortex_actors.append((new_actor, eddy, color))
            vortex_actors = new_vortex_actors
        
        # 更新轨迹
        if frame_idx > 1:
            traj_points = positions[:frame_idx+1]
            traj_line = pv.Spline(traj_points, n_points=min(frame_idx * 2, 500))
            
            if trajectory_actor is not None:
                plotter.remove_actor(trajectory_actor)
            trajectory_actor = plotter.add_mesh(traj_line, color='#FF4500', line_width=3)
        
        # 更新 AUV
        if auv_actor is not None:
            plotter.remove_actor(auv_actor)
        
        auv_mesh = create_auv_mesh(positions[frame_idx], attitudes[frame_idx], length=4.0)
        auv_actor = plotter.add_mesh(auv_mesh, color='#FFD700', smooth_shading=True)
        
        # 相机跟随
        cam_pos = positions[frame_idx] + np.array([-60, -60, 40])
        plotter.camera_position = [
            cam_pos,
            positions[frame_idx],
            (0, 0, 1)
        ]
        
        # 写入帧
        plotter.write_frame()
        
        if frame_idx % 50 == 0:
            print(f"  帧 {frame_idx}/{len(positions)}, 洋流时间: {current.current_time:.1f}s" if hasattr(current, 'current_time') else f"  帧 {frame_idx}/{len(positions)}")
    
    plotter.close()
    env.close()
    
    print(f"\n✓ 视频已保存: {output_path}")
    return str(output_path)


def render_final_result(seed=42, max_steps=500):
    """
    运行完整仿真并渲染最终结果
    
    Args:
        seed: 随机种子
        max_steps: 最大步数
    """
    print("="*60)
    print("渲染跟踪完成后的最终场景")
    print("="*60)
    
    from gym_ocean.envs import PathFollowingEnv
    from gym_ocean.config import EnvironsConfig
    from gym_ocean.environment.ocean.configs import EddyConfig
    
    # 创建涡旋
    eddy_configs = [
        EddyConfig(center=np.array([50.0, 15.0]), strength=0.35, radius=22.0, rotation=1, depth_range=(-100.0, 0.0)),
        EddyConfig(center=np.array([85.0, -10.0]), strength=0.3, radius=18.0, rotation=-1, depth_range=(-100.0, 0.0)),
    ]
    
    print("\n创建环境...")
    env = PathFollowingEnv(render_mode=None)
    
    obs, info = env.reset(seed=seed)
    
    # 注入涡旋
    if hasattr(env, 'current') and hasattr(env.current, 'eddy_field'):
        env.current.eddy_field._eddies = eddy_configs
        env.current.eddy_field.config.enabled = True
    
    terrain = env.terrain
    current = env.current
    obstacles = env.obstacles
    vehicle = env.vehicle
    path = env.path
    waypoints = path.waypoints
    
    print(f"  路径航点: {len(waypoints)}")
    print(f"  起点: {waypoints[0].round(1)}")
    print(f"  终点: {waypoints[-1].round(1)}")
    
    # 简单控制器
    def compute_action(pos, att, target):
        diff = target - pos
        desired_yaw = np.arctan2(diff[1], diff[0])
        yaw = att[2] if len(att) > 2 else 0
        yaw_err = desired_yaw - yaw
        while yaw_err > np.pi: yaw_err -= 2*np.pi
        while yaw_err < -np.pi: yaw_err += 2*np.pi
        depth_err = target[2] - pos[2]
        return np.array([0.5, np.clip(2.5*yaw_err, -1, 1), np.clip(2*depth_err, -0.5, 0.5)])
    
    # 运行仿真
    print(f"\n运行仿真 (最多 {max_steps} 步)...")
    positions = [vehicle.position.copy()]
    current_wp_idx = 0
    
    for step in range(max_steps):
        target = waypoints[min(current_wp_idx, len(waypoints)-1)]
        
        # 检查航点
        if np.linalg.norm(vehicle.position - target) < 5.0 and current_wp_idx < len(waypoints)-1:
            current_wp_idx += 1
            print(f"  ✓ 到达航点 {current_wp_idx}/{len(waypoints)}")
        
        att = vehicle.attitude if hasattr(vehicle, 'attitude') else np.zeros(3)
        action = compute_action(vehicle.position, att, target)
        obs, reward, terminated, truncated, info = env.step(action)
        positions.append(vehicle.position.copy())
        
        if terminated:
            print(f"  ✓ 任务完成! step={step}")
            break
        if truncated:
            print(f"  任务结束 step={step}")
            break
    
    positions = np.array(positions)
    final_pos = vehicle.position.copy()
    final_att = vehicle.attitude.copy() if hasattr(vehicle, 'attitude') else np.zeros(3)
    
    print(f"\n最终统计:")
    print(f"  总步数: {len(positions)}")
    print(f"  到达航点: {current_wp_idx}/{len(waypoints)}")
    print(f"  最终位置: {final_pos.round(1)}")
    print(f"  洋流时间: {current.current_time:.1f}s")
    
    bounds = {
        'x': (terrain.x_min, terrain.x_max),
        'y': (terrain.y_min, terrain.y_max),
        'z': (terrain.terrain_data.min(), 10)
    }
    
    # 渲染最终场景
    print("\n渲染最终场景...")
    plotter = pv.Plotter(window_size=(1600, 1000), off_screen=False)
    plotter.set_background('#87CEEB', top='#E0F4FF')
    
    # 地形
    terrain_mesh = create_terrain_mesh(terrain, subsample=2)
    plotter.add_mesh(terrain_mesh, scalars=terrain_mesh.points[:, 2], cmap='gist_earth', show_scalar_bar=True,
                     scalar_bar_args={'title': 'Depth (m)'})
    
    # 波浪
    wave_mesh = create_wave_mesh(bounds, t=current.current_time, resolution=60)
    plotter.add_mesh(wave_mesh, color='#1E90FF', opacity=0.3, smooth_shading=True)
    
    # 障碍物
    if obstacles:
        obs_mesh = create_obstacles_mesh(obstacles)
        if obs_mesh:
            plotter.add_mesh(obs_mesh, color='#4A4A4A', opacity=0.8, smooth_shading=True)
    
    # 目标路径 (绿色)
    path_line = pv.Spline(waypoints, n_points=100)
    plotter.add_mesh(path_line, color='#32CD32', line_width=4, label='Target Path')
    waypoints_mesh = pv.PolyData(waypoints)
    plotter.add_mesh(waypoints_mesh, color='#228B22', point_size=12, render_points_as_spheres=True)
    
    # 实际轨迹 (橙色)
    if len(positions) > 2:
        traj_line = pv.Spline(positions, n_points=min(len(positions)*2, 1000))
        plotter.add_mesh(traj_line, color='#FF4500', line_width=3, label='Actual Trajectory')
    
    # 洋流箭头
    lines, tips = create_current_arrows_2d(current, bounds, z_level=-20, n_points=10, line_length=5.0)
    if lines:
        plotter.add_mesh(lines, color='#5B9BD5', opacity=0.5, line_width=2)
        plotter.add_mesh(tips, color='#5B9BD5', opacity=0.5)
    
    # 涡旋
    phase = len(positions) * 0.15
    if hasattr(current, 'eddy_field') and hasattr(current.eddy_field, '_eddies'):
        for eddy in current.eddy_field._eddies:
            tube, _ = create_vortex_spiral(
                eddy.center, eddy.radius, eddy.rotation,
                z_top=2, z_bottom=-50, n_turns=3,
                phase=phase * eddy.rotation
            )
            color = '#FF6B6B' if eddy.rotation < 0 else '#4ECDC4'
            plotter.add_mesh(tube, color=color, opacity=0.5)
    
    # AUV
    auv_mesh = create_auv_mesh(final_pos, final_att, length=4.0)
    plotter.add_mesh(auv_mesh, color='#FFD700', smooth_shading=True)
    
    # 起点和终点标记
    start_sphere = pv.Sphere(radius=2, center=positions[0])
    end_sphere = pv.Sphere(radius=2, center=final_pos)
    plotter.add_mesh(start_sphere, color='#00FF00', opacity=0.8)  # 起点绿色
    plotter.add_mesh(end_sphere, color='#FF0000', opacity=0.8)    # 终点红色
    
    # 相机 - 俯瞰全局
    center = np.array([
        (bounds['x'][0] + bounds['x'][1]) / 2,
        (bounds['y'][0] + bounds['y'][1]) / 2,
        -30
    ])
    plotter.camera_position = [
        center + np.array([-100, -100, 80]),
        center,
        (0, 0, 1)
    ]
    
    plotter.add_axes()
    plotter.add_title(f"Path Tracking Result | Steps: {len(positions)} | Waypoints: {current_wp_idx}/{len(waypoints)}", font_size=12)
    
    # 保存截图
    output_path = Path(__file__).parent / "output" / "tracking_final_result.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n显示最终场景 (关闭窗口后保存截图)...")
    plotter.show(screenshot=str(output_path))
    print(f"✓ 截图已保存: {output_path}")
    
    env.close()
    return str(output_path)


def render_single_step(target_step=100, seed=42):
    """
    渲染特定步骤的场景截图
    
    Args:
        target_step: 目标步数
        seed: 随机种子
    """
    print("="*60)
    print(f"渲染第 {target_step} 步场景")
    print("="*60)
    
    from gym_ocean.envs import PathFollowingEnv
    from gym_ocean.config import EnvironsConfig
    from gym_ocean.environment.ocean.configs import EddyConfig
    
    # 创建涡旋
    eddy_configs = [
        EddyConfig(center=np.array([40.0, 10.0]), strength=0.4, radius=20.0, rotation=1, depth_range=(-100.0, 0.0)),
        EddyConfig(center=np.array([80.0, -15.0]), strength=0.3, radius=18.0, rotation=-1, depth_range=(-100.0, 0.0)),
    ]
    
    print("\n创建环境...")
    env = PathFollowingEnv(render_mode=None)
    
    obs, info = env.reset(seed=seed)
    
    # 注入涡旋
    if hasattr(env, 'current') and hasattr(env.current, 'eddy_field'):
        env.current.eddy_field._eddies = eddy_configs
        env.current.eddy_field.config.enabled = True
    
    terrain = env.terrain
    current = env.current
    obstacles = env.obstacles
    vehicle = env.vehicle
    path = env.path
    
    # 运行到目标步骤
    print(f"运行仿真到第 {target_step} 步...")
    positions = [vehicle.position.copy()]
    
    for step in range(target_step):
        action = np.array([0.3, 0.0, 0.0])
        obs, reward, terminated, truncated, info = env.step(action)
        positions.append(vehicle.position.copy())
        
        if terminated or truncated:
            print(f"  Episode 结束于 step {step}")
            break
    
    positions = np.array(positions)
    current_pos = vehicle.position.copy()
    current_att = vehicle.attitude.copy() if hasattr(vehicle, 'attitude') else np.zeros(3)
    
    print(f"  当前位置: {current_pos}")
    print(f"  轨迹长度: {len(positions)} 点")
    print(f"  洋流时间: {current.current_time:.1f}s")
    
    bounds = {
        'x': (terrain.x_min, terrain.x_max),
        'y': (terrain.y_min, terrain.y_max),
        'z': (terrain.terrain_data.min(), 10)
    }
    
    # 创建场景
    print("\n创建 3D 场景...")
    plotter = pv.Plotter(window_size=(1600, 1000), off_screen=False)
    plotter.set_background('#87CEEB', top='#E0F4FF')
    
    # 地形
    terrain_mesh = create_terrain_mesh(terrain, subsample=2)
    plotter.add_mesh(terrain_mesh, scalars=terrain_mesh.points[:, 2], cmap='gist_earth', show_scalar_bar=True,
                     scalar_bar_args={'title': 'Depth (m)'})
    
    # 波浪
    wave_mesh = create_wave_mesh(bounds, t=current.current_time, resolution=60)
    plotter.add_mesh(wave_mesh, color='#1E90FF', opacity=0.3, smooth_shading=True)
    
    # 障碍物
    if obstacles:
        obs_mesh = create_obstacles_mesh(obstacles)
        if obs_mesh:
            plotter.add_mesh(obs_mesh, color='#4A4A4A', opacity=0.8, smooth_shading=True)
    
    # 路径
    if path and hasattr(path, 'waypoints'):
        wp = path.waypoints
        path_line = pv.Spline(wp, n_points=100)
        plotter.add_mesh(path_line, color='#32CD32', line_width=3)
        waypoints_mesh = pv.PolyData(wp)
        plotter.add_mesh(waypoints_mesh, color='#228B22', point_size=10, render_points_as_spheres=True)
    
    # 洋流箭头
    lines, tips = create_current_arrows_2d(current, bounds, z_level=-20, n_points=10, line_length=5.0)
    if lines:
        plotter.add_mesh(lines, color='#5B9BD5', opacity=0.6, line_width=2)
        plotter.add_mesh(tips, color='#5B9BD5', opacity=0.6)
    
    # 涡旋
    phase = target_step * 0.15
    if hasattr(current, 'eddy_field') and hasattr(current.eddy_field, '_eddies'):
        for eddy in current.eddy_field._eddies:
            tube, _ = create_vortex_spiral(
                eddy.center, eddy.radius, eddy.rotation,
                z_top=2, z_bottom=-50, n_turns=3,
                phase=phase * eddy.rotation
            )
            color = '#FF6B6B' if eddy.rotation < 0 else '#4ECDC4'
            plotter.add_mesh(tube, color=color, opacity=0.5)
    
    # 轨迹
    if len(positions) > 2:
        traj_line = pv.Spline(positions, n_points=min(len(positions) * 2, 500))
        plotter.add_mesh(traj_line, color='#FF4500', line_width=3)
    
    # AUV
    auv_mesh = create_auv_mesh(current_pos, current_att, length=4.0)
    plotter.add_mesh(auv_mesh, color='#FFD700', smooth_shading=True)
    
    # 相机
    cam_pos = current_pos + np.array([-80, -80, 50])
    plotter.camera_position = [cam_pos, current_pos, (0, 0, 1)]
    
    plotter.add_axes()
    plotter.add_title(f"Step {target_step} | Time: {current.current_time:.1f}s", font_size=12)
    
    # 保存截图
    output_path = Path(__file__).parent / "output" / f"step_{target_step}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n显示场景 (关闭窗口后保存截图)...")
    plotter.show(screenshot=str(output_path))
    print(f"✓ 截图已保存: {output_path}")
    
    env.close()
    return str(output_path)


def render_multiscale_ocean_demo(save_path=None):
    """
    多尺度海洋扰动仿真平台展示图
    
    专为基金申请配图设计，展示：
    - AUV 水下航行器
    - 大尺度：背景海流（箭头场）
    - 中尺度：涡旋场（螺旋可视化）
    - 小尺度：湍流扰动（粒子效果）
    - 参数信息面板
    """
    print("="*60)
    print("多尺度海洋扰动仿真平台 Demo")
    print("="*60)
    
    from gym_ocean.environment.ocean import OceanEnvironment
    from gym_ocean.environment.ocean.configs import (
        OceanConfig, EddyFieldConfig, EddyConfig, 
        MeanCurrentConfig, TurbulenceConfig
    )
    from gym_ocean.environment.terrain import Terrain
    
    # ==================== 配置参数 ====================
    # 大尺度：背景流配置
    mean_current_config = MeanCurrentConfig(
        enabled=True,
        strength=0.5,           # 背景流速 0.5 m/s
        direction=np.pi/6,      # 流向 30°
        tidal_enabled=True,
        tidal_period=44712.0,   # M2潮周期 ~12.42h
        tidal_amplitude=0.2,    # 潮汐振幅 0.2 m/s
        depth_decay_rate=0.02,  # 深度衰减率
        ou_enabled=True,
        ou_time_scale=300.0,    # OU相关时间 300s
        ou_intensity=0.1,       # OU扰动强度 0.1 m/s
    )
    
    # 中尺度：涡旋场配置
    eddy_configs = [
        EddyConfig(
            center=np.array([60.0, 30.0]),
            strength=0.45,      # 最大切向速度 0.45 m/s
            radius=35.0,        # 核心半径 35m
            rotation=1,         # 逆时针
            depth_range=(-80.0, 0.0)
        ),
        EddyConfig(
            center=np.array([120.0, -20.0]),
            strength=0.35,
            radius=28.0,
            rotation=-1,        # 顺时针
            depth_range=(-80.0, 0.0)
        ),
        EddyConfig(
            center=np.array([30.0, -40.0]),
            strength=0.4,
            radius=30.0,
            rotation=1,
            depth_range=(-80.0, 0.0)
        ),
    ]
    
    eddy_field_config = EddyFieldConfig(
        enabled=True,
        eddies=eddy_configs,
        model='lamb_oseen',     # Lamb-Oseen涡旋模型
    )
    
    # 小尺度：湍流配置
    turbulence_config = TurbulenceConfig(
        enabled=True,
        intensity=0.08,         # 湍流强度 0.08 m/s
        time_scale=2.0,         # 相关时间 2s
    )
    
    # 组合配置
    ocean_config = OceanConfig(
        mean_current=mean_current_config,
        eddy_field=eddy_field_config,
        turbulence=turbulence_config,
        bounds=((-20, 180), (-80, 80)),
    )
    
    print("\n创建海洋环境...")
    ocean = OceanEnvironment(config=ocean_config)
    ocean.reset(seed=42)
    
    # 模拟一段时间让湍流发展
    for _ in range(50):
        ocean.simulate_step(0.1)
    
    # 创建复杂地形
    print("创建海底地形...")
    terrain = Terrain.generate_with_features(
        x_bounds=(-20, 180),
        y_bounds=(-80, 80),
        base_z=-60.0,
        features=[
            {'type': 'seamount', 'center': (50, 20), 'height': 25, 'radius': 35, 'shape': 'gaussian'},
            {'type': 'seamount', 'center': (130, -30), 'height': 18, 'radius': 25, 'shape': 'cone'},
            {'type': 'canyon', 'start': (0, -50), 'end': (100, -60), 'depth': 20, 'width': 25},
            {'type': 'ridge', 'start': (80, 50), 'end': (160, 30), 'height': 12, 'width': 20},
        ],
        resolution=100,
        noise_amplitude=3.0,
    )
    
    bounds = {
        'x': (-20, 180),
        'y': (-80, 80),
        'z': (-75, 5)
    }
    
    # ==================== 创建场景 ====================
    print("\n创建 PyVista 场景...")
    plotter = pv.Plotter(window_size=(1920, 1080), off_screen=True)
    plotter.set_background('#1a3a5c', top='#4a7c9b')  # 深海蓝渐变
    
    # 1. 海底地形
    print("  添加海底地形...")
    terrain_mesh = create_terrain_mesh(terrain, subsample=1)
    plotter.add_mesh(
        terrain_mesh,
        scalars=terrain_mesh.points[:, 2],
        cmap='ocean',
        show_scalar_bar=False,
        opacity=0.9,
    )
    
    # 2. 海面（半透明）
    print("  添加海面...")
    wave_mesh = create_wave_mesh(bounds, t=5.0, resolution=100)
    plotter.add_mesh(
        wave_mesh,
        color='#3498db',
        opacity=0.25,
        smooth_shading=True,
        specular=0.8,
        specular_power=20
    )
    
    # 3. 大尺度背景流（箭头场）- 多层
    print("  添加大尺度背景流...")
    for z_lvl, alpha in [(-15, 0.7), (-35, 0.5), (-55, 0.4)]:
        lines, tips = create_current_arrows_2d(
            ocean, bounds, z_level=z_lvl, n_points=12, line_length=6.0
        )
        if lines:
            plotter.add_mesh(lines, color='#f39c12', opacity=alpha, line_width=2.5)
            plotter.add_mesh(tips, color='#f39c12', opacity=alpha, smooth_shading=True)
    
    # 4. 中尺度涡旋（螺旋效果）
    print("  添加中尺度涡旋...")
    for i, eddy in enumerate(eddy_configs):
        # 螺旋管道
        tube, _ = create_vortex_spiral(
            center=eddy.center,
            radius=eddy.radius,
            rotation=eddy.rotation,
            z_top=0,
            z_bottom=-60,
            n_turns=4,
            n_points_per_turn=50,
            phase=i * np.pi / 3
        )
        color = '#e74c3c' if eddy.rotation < 0 else '#2ecc71'  # 红=顺时针, 绿=逆时针
        plotter.add_mesh(tube, color=color, opacity=0.7, smooth_shading=True)
        
        # 涡旋漏斗效果
        funnel = create_vortex_funnel(
            center=eddy.center,
            radius=eddy.radius,
            rotation=eddy.rotation,
            z_top=0,
            z_bottom=-50
        )
        if funnel:
            plotter.add_mesh(funnel, color=color, opacity=0.2)
        
        # 涡旋中心标记
        center_sphere = pv.Sphere(radius=2, center=[eddy.center[0], eddy.center[1], -30])
        plotter.add_mesh(center_sphere, color=color, opacity=0.9)
    
    # 5. 小尺度湍流（粒子云效果）
    print("  添加小尺度湍流粒子...")
    n_particles = 300
    particle_positions = []
    particle_velocities = []
    
    for _ in range(n_particles):
        x = np.random.uniform(bounds['x'][0]+10, bounds['x'][1]-10)
        y = np.random.uniform(bounds['y'][0]+10, bounds['y'][1]-10)
        z = np.random.uniform(-55, -10)
        pos = np.array([x, y, z])
        particle_positions.append(pos)
        
        # 获取该点的洋流速度
        vel = ocean.get_velocity(pos, ocean.current_time)
        particle_velocities.append(vel)
    
    particle_positions = np.array(particle_positions)
    particle_velocities = np.array(particle_velocities)
    
    # 粒子点云
    particles = pv.PolyData(particle_positions)
    vel_mag = np.linalg.norm(particle_velocities, axis=1)
    particles['velocity_magnitude'] = vel_mag
    
    plotter.add_mesh(
        particles,
        scalars='velocity_magnitude',
        cmap='coolwarm',
        point_size=4,
        render_points_as_spheres=True,
        opacity=0.6,
        show_scalar_bar=False,
    )
    
    # 6. AUV 模型
    print("  添加 AUV...")
    auv_position = np.array([80.0, 0.0, -25.0])
    auv_attitude = np.array([0.0, 0.05, np.pi/8])  # 略有俯仰和偏航
    auv_mesh = create_auv_mesh(auv_position, auv_attitude, length=6.0)
    plotter.add_mesh(auv_mesh, color='#f1c40f', smooth_shading=True)
    
    # AUV 运动方向指示
    direction = np.array([np.cos(auv_attitude[2]), np.sin(auv_attitude[2]), 0])
    arrow_start = auv_position + direction * 4
    arrow_end = auv_position + direction * 12
    auv_arrow = pv.Arrow(start=arrow_start, direction=direction, scale=8)
    plotter.add_mesh(auv_arrow, color='#f1c40f', opacity=0.8)
    
    # ==================== 参数信息面板 ====================
    print("  添加参数信息...")
    
    # 参数文本内容
    info_text = (
        "Multi-scale Ocean Current Model\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "\n"
        "【Large-scale: Mean Current】\n"
        f"  • Strength: {mean_current_config.strength:.1f} m/s\n"
        f"  • Direction: {np.degrees(mean_current_config.direction):.0f}°\n"
        f"  • Tidal period: {mean_current_config.tidal_period/3600:.1f} h\n"
        f"  • Tidal amplitude: {mean_current_config.tidal_amplitude:.2f} m/s\n"
        f"  • Depth decay: {mean_current_config.depth_decay_rate:.3f} /m\n"
        "\n"
        "【Mesoscale: Eddy Field】\n"
        f"  • Model: {eddy_field_config.model.replace('_', '-').title()}\n"
        f"  • Eddy count: {len(eddy_configs)}\n"
        f"  • Strength: {min(e.strength for e in eddy_configs):.2f}-{max(e.strength for e in eddy_configs):.2f} m/s\n"
        f"  • Radius: {min(e.radius for e in eddy_configs):.0f}-{max(e.radius for e in eddy_configs):.0f} m\n"
        "\n"
        "【Small-scale: Turbulence (O-U)】\n"
        f"  • Intensity (σ): {turbulence_config.intensity:.3f} m/s\n"
        f"  • Time scale (τ): {turbulence_config.time_scale:.1f} s\n"
        "\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "Gym-Ocean Simulation Platform"
    )
    
    # 添加文本标注（左上角）
    plotter.add_text(
        info_text,
        position='upper_left',
        font_size=10,
        color='white',
        font='courier',
        shadow=True,
    )
    
    # 图例
    legend_entries = [
        ['Mean Current (arrows)', '#f39c12'],
        ['Eddy CCW (spiral)', '#2ecc71'],
        ['Eddy CW (spiral)', '#e74c3c'],
        ['Turbulence (particles)', '#3498db'],
        ['AUV', '#f1c40f'],
    ]
    plotter.add_legend(
        legend_entries,
        bcolor=(0.1, 0.2, 0.3, 0.7),
        face='circle',
        size=(0.15, 0.18),
        loc='lower right',
    )
    
    # 标题
    plotter.add_title(
        "Multi-scale Controllable Ocean Disturbance Simulation Platform",
        font_size=16,
        color='white',
        shadow=True,
    )
    
    # 坐标轴
    plotter.add_axes(
        xlabel='X (North) [m]',
        ylabel='Y (East) [m]',
        zlabel='Z (Depth) [m]',
        color='white',
        line_width=2,
    )
    
    # ==================== 相机设置 ====================
    center = np.array([80, 0, -30])
    plotter.camera_position = [
        (center[0] - 120, center[1] - 150, 80),  # 相机位置
        center,                                   # 焦点
        (0, 0, 1)                                 # 上方向
    ]
    
    # ==================== 保存截图 ====================
    if save_path is None:
        output_path = Path(__file__).parent / "output" / "multiscale_ocean_demo.png"
    else:
        output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n保存截图...")
    plotter.screenshot(str(output_path))
    plotter.close()
    
    print(f"\n✓ 截图已保存: {output_path}")
    print(f"  分辨率: 1920x1080")
    print(f"  包含: AUV + 3种尺度洋流 + 参数信息面板")
    
    return str(output_path)


if __name__ == '__main__':
    if HAS_PYVISTA:
        import sys
        if len(sys.argv) > 1 and sys.argv[1] == 'record':
            # 录制视频模式
            result = record_auv_motion(n_steps=1000, fps=15)
        elif len(sys.argv) > 1 and sys.argv[1] == 'step':
            # 渲染特定步骤
            step = int(sys.argv[2]) if len(sys.argv) > 2 else 100
            result = render_single_step(target_step=step)
        elif len(sys.argv) > 1 and sys.argv[1] == 'final':
            # 渲染跟踪最终结果
            max_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 500
            result = render_final_result(seed=42, max_steps=max_steps)
        elif len(sys.argv) > 1 and sys.argv[1] == 'multiscale':
            # 多尺度海洋demo（基金配图）
            result = render_multiscale_ocean_demo()
        else:
            # 静态截图模式
            result = visualize_environment()
            print(f"\n完成！截图已保存: {result}")
    else:
        print("请先安装 PyVista: pip install pyvista")
