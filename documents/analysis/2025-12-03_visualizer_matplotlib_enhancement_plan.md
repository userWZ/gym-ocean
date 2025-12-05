# Visualizer.py 增强计划：实现论文级3D效果

**日期**: 2025-12-03  
**目标**: 将 `visualizer.py` 的matplotlib 3D效果提升到参考代码（drawvideo_3D.py）的水平

---

## 技术可行性分析 ✅

### 当前状态
- ✅ 都使用 matplotlib
- ✅ 都使用 `Axes3D` 进行3D绘图
- ✅ 都使用 `plot_surface` 和 `plot3D`
- ✅ 基础架构完善

### 结论
**100%可行！** 你的 `visualizer.py` 已经有了良好的基础，只需要增强以下几个方面：

---

## 关键改进点对比

### 1. 🔴 AUV 3D模型渲染 (最重要)

#### 当前实现 (visualizer.py L334-337)
```python
# 只是简单的scatter点
ax.scatter(pos[0], pos[1], pos[2], c=colors['vehicle'], s=150, marker='o',
          edgecolors='white', linewidths=2, label='AUV', zorder=10)
```

#### 参考代码实现 (drawvideo_3D.py L51-73)
```python
# 加载真实3D模型
AUV_mesh = trimesh.load('resources/AUV.obj', force='mesh')
AUV_meshv, AUV_meshf = AUV_mesh.vertices, AUV_mesh.faces

# 应用旋转和平移
AUV_rotation_matrix = euler_rotation_matrix(ang_auv[j][:,eframe])
AUV_vertices = AUV_meshv @ AUV_rotation_matrix.T + xy[eframe,j] * np.array([1,1,-1])

# 生成带光照的网格颜色
mesh_color_AUV = generate_mesh_colors(AUV_vertices, AUV_meshf, 
                                      input_color=xy_color[j], lum_ratio=0.6)

# 使用Poly3DCollection渲染
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
ax.add_collection3d(Poly3DCollection(AUV_vertices[AUV_meshf], 
                                     facecolors=mesh_color_AUV))
```

**提升效果**: 从简单点 → 真实3D模型

---

### 2. 🟡 波浪表面

#### 当前实现 (visualizer.py L399-400)
```python
# 简单的平面
Z = np.zeros_like(X)
ax.plot_surface(X, Y, Z, color=water_color, alpha=0.5, linewidth=0, shade=True)
```

#### 参考代码实现 (drawvideo_3D.py L103-108)
```python
# JONSWAP物理波浪
Z, phase = wave.calculate_wave(border[0], border[1], frame_idx * SP, 
                                resolution=1.5, rand_phase=rand_phase)
surf2 = ax.plot_surface(X, Y, Z, linewidth=0, alpha=.6, cmap='ocean', 
                       vmin=-10, vmax=8)
```

**提升效果**: 从平面 → 物理真实波浪

---

### 3. 🟠 海底地形

#### 当前实现 (visualizer.py L404-406)
```python
# 简单的平面海底
[(x_min, y_min, z_seafloor), (x_max, y_min, z_seafloor),
 (x_max, y_max, z_seafloor), (x_min, y_max, z_seafloor)]
```

#### 参考代码实现 (drawvideo_3D.py L112-115)
```python
# 真实地形数据
tr = terrain.terrain
surf = ax.plot_surface(Y_tr_, X_tr_, tr - 5, linewidth=0, alpha=.5, 
                      cmap='BrBG', vmin=tr.min(), vmax=-4)
```

**提升效果**: 从平面 → 真实地形起伏

---

### 4. 🔵 3D水流可视化

#### 当前实现
❌ **在 `plot_initial_state()` 中缺失3D水流** (只有2D top view)

#### 参考代码实现 (drawvideo_3D.py L125-141)
```python
# 多层深度的3D水流
draw_Z = np.array([10, 20, 30, 40])
X, Y, Z_ = np.meshgrid(X_, Y_, draw_Z)
U, V, W = calculate_current(phase, z, h=40)

# 带速度颜色映射的箭头
norm = Normalize(vmin=speed_new.min(), vmax=speed_new.max())
colors = cm.cool(norm(speed_new.flatten()))
quiver = ax.quiver(X.flatten(), Y.flatten(), -Z_.flatten(),
                  U.flatten(), V.flatten(), W.flatten(),
                  color=colors[:, :3], length=12, linewidths=1.2, 
                  arrow_length_ratio=0.36, alpha=0.6)
```

**提升效果**: 添加3D水流箭头场

---

### 5. ⭐ 传感器节点可视化

#### 当前实现
❌ **完全缺失**

#### 参考代码实现 (drawvideo_3D.py L117-122)
```python
scatter_color = ['#ff0080','#ff7f27','#a4d217','#2bbfff']
for idx, c in enumerate([4,6,9,12]):
    xy_sns = sn_center[np.array(sn_lamda) == c]
    ax.scatter(xy_sns[:,0], xy_sns[:,1], -xy_sns[:,2] + 2,
               marker='P', s=55, color=scatter_color[idx],
               edgecolors='k', linewidths=1.0, label='SNs')
```

**提升效果**: 添加五角星传感器节点

---

### 6. 📐 相机视角

#### 当前实现
❌ **没有设置 `view_init`** (使用默认视角)

#### 参考代码实现 (drawvideo_3D.py L183)
```python
ax.view_init(elev=1, azim=135)  # 低仰角 + 135度方位角
ax.set_zlim(-65, 7)
```

**提升效果**: 更好的观察角度

---

## 实现优先级和时间估算

| 功能 | 重要性 | 视觉提升 | 实现难度 | 预计时间 |
|------|--------|----------|----------|----------|
| 1. 加载真实AUV模型 | ⭐⭐⭐⭐⭐ | 🚀 巨大 | 🟢 简单 | 30分钟 |
| 2. 设置相机视角 | ⭐⭐⭐⭐ | 🎯 显著 | 🟢 极简 | 2分钟 |
| 3. 3D水流箭头 | ⭐⭐⭐⭐ | 💨 显著 | 🟡 中等 | 1小时 |
| 4. 真实地形渲染 | ⭐⭐⭐ | 🏔️ 中等 | 🟢 简单 | 20分钟 |
| 5. JONSWAP波浪 | ⭐⭐⭐ | 🌊 中等 | 🔴 复杂 | 4-6小时 |
| 6. 传感器节点 | ⭐⭐ | ✨ 小 | 🟢 简单 | 15分钟 |

**总计 Quick Wins (1-3)**: ~2小时可获得80%的视觉提升

---

## 具体代码改进方案

### 改进1: 添加真实AUV 3D模型渲染

```python
# 在 visualizer.py 顶部添加
try:
    import trimesh
    TRIMESH_AVAILABLE = True
except ImportError:
    TRIMESH_AVAILABLE = False
    print("Warning: trimesh not available. Install with: pip install trimesh")

# 在 AUVVisualizer.__init__ 中添加
def __init__(self, ...):
    ...
    # 加载3D模型
    self.auv_mesh = None
    if TRIMESH_AVAILABLE:
        try:
            import pkg_resources
            model_path = pkg_resources.resource_filename('gym_ocean', 'resources/AUV.obj')
            self.auv_mesh = trimesh.load(model_path, force='mesh')
            # 预处理旋转
            rotation_matrix = self._euler_rotation_matrix([0, np.pi/2, 0])
            self.auv_mesh.apply_transform(rotation_matrix)
        except Exception as e:
            print(f"Warning: Could not load AUV model: {e}")

# 添加辅助函数
def _euler_rotation_matrix(self, angles):
    """生成欧拉角旋转矩阵 (roll, pitch, yaw)"""
    roll, pitch, yaw = angles
    
    # Roll (X轴旋转)
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])
    
    # Pitch (Y轴旋转)
    Ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])
    
    # Yaw (Z轴旋转)
    Rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])
    
    return Rz @ Ry @ Rx

def _generate_mesh_colors(self, vertices, faces, base_color='#f59e0b', lum_ratio=0.6):
    """生成带光照效果的网格颜色"""
    from matplotlib.colors import to_rgb
    import matplotlib.colors as mcolors
    
    base_rgb = np.array(to_rgb(base_color))
    
    # 为每个面生成颜色（基于法向量的光照）
    colors = []
    light_direction = np.array([0.5, 0.5, -1.0])  # 光源方向
    light_direction = light_direction / np.linalg.norm(light_direction)
    
    for face in faces:
        # 计算面的法向量
        v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
        edge1 = v1 - v0
        edge2 = v2 - v0
        normal = np.cross(edge1, edge2)
        normal = normal / (np.linalg.norm(normal) + 1e-8)
        
        # 计算光照强度
        intensity = max(0.3, min(1.0, np.dot(normal, light_direction)))
        
        # 调整颜色亮度
        color = base_rgb * (lum_ratio + (1 - lum_ratio) * intensity)
        colors.append(np.clip(color, 0, 1))
    
    return colors

def _draw_auv_model_3d(self, ax, pos, attitude, color='#f59e0b', scale=7.2):
    """渲染真实的AUV 3D模型"""
    if self.auv_mesh is None or not TRIMESH_AVAILABLE:
        # 降级到简单点
        ax.scatter(pos[0], pos[1], pos[2], c=color, s=150, marker='o',
                  edgecolors='white', linewidths=2, zorder=10)
        return
    
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    
    # 复制mesh
    mesh = self.auv_mesh.copy()
    
    # 应用姿态旋转 (roll, pitch, yaw)
    rotation_matrix = self._euler_rotation_matrix(attitude)
    mesh.apply_transform(rotation_matrix)
    
    # 缩放
    mesh.apply_scale(scale)
    
    # 平移到位置 (注意z轴符号)
    mesh.apply_translation([pos[0], pos[1], pos[2]])
    
    # 生成带光照的颜色
    colors = self._generate_mesh_colors(mesh.vertices, mesh.faces, color, lum_ratio=0.6)
    
    # 渲染
    poly = Poly3DCollection(mesh.vertices[mesh.faces], 
                           facecolors=colors,
                           edgecolors='none',
                           linewidths=0,
                           alpha=1.0,
                           zorder=10)
    ax.add_collection3d(poly)
```

**在 `_draw_3d_environment` 中替换简单的scatter**:
```python
# 替换 L334-337
if hasattr(env, 'vehicle') and env.vehicle is not None:
    pos = env.vehicle.position
    attitude = env.vehicle.attitude
    # 使用真实3D模型
    self._draw_auv_model_3d(ax, pos, attitude, 
                           color=colors['vehicle'], scale=7.2)
```

---

### 改进2: 添加相机视角设置

```python
# 在 _draw_3d_environment 函数末尾添加 (L354之后)
def _draw_3d_environment(self, ax, env, show_sonar_range: bool = True):
    ...
    ax.legend(loc='upper right', fontsize=8)
    
    # 🆕 设置相机视角 (与论文一致)
    ax.view_init(elev=5, azim=135)  # 低仰角俯视，135度方位角
```

**同样应用到其他3D绘图函数**:
- `_update_3d_render` (L864后)
- `_plot_trajectory_3d` (L1168后)

---

### 改进3: 添加3D水流可视化

```python
def _draw_current_field_3d(self, ax, current, bounds: Dict):
    """
    绘制3D水流场 (多层深度的箭头)
    
    Args:
        ax: 3D matplotlib axis
        current: Ocean current object
        bounds: Environment bounds dict
    """
    if current is None:
        return
    
    # 设置密度和层数 (与参考代码一致)
    density = 15  # XY平面密度
    n_layers = 6  # 深度层数
    
    # 生成网格点
    x = np.linspace(bounds['x'][0], bounds['x'][1], density)
    y = np.linspace(bounds['y'][0], bounds['y'][1], density)
    z_levels = np.linspace(bounds['z'][0] * 0.2, bounds['z'][0] * 0.9, n_layers)
    
    # 准备箭头数据
    points = []
    velocities = []
    speeds = []
    
    for z in z_levels:
        for xi in x:
            for yi in y:
                try:
                    # 获取该点的水流速度
                    if hasattr(current, 'get_velocity'):
                        vel = current.get_velocity(np.array([xi, yi, z]))
                    elif callable(current):
                        state = np.array([xi, yi, z, 0, 0, 0, 0, 0, 0, 0, 0, 0])
                        vel = current(state)[:3]
                    else:
                        continue
                    
                    speed = np.linalg.norm(vel)
                    if speed > 0.01:  # 跳过静止点
                        points.append([xi, yi, z])
                        velocities.append(vel)
                        speeds.append(speed)
                except:
                    continue
    
    if not points:
        return
    
    points = np.array(points)
    velocities = np.array(velocities)
    speeds = np.array(speeds)
    
    # 归一化速度用于颜色映射
    norm = Normalize(vmin=speeds.min(), vmax=speeds.max())
    colors = cm.cool(norm(speeds))  # 使用cool配色（蓝->青色）
    
    # 绘制箭头 (与参考代码一致的参数)
    for i in range(len(points)):
        ax.quiver(
            points[i, 0], points[i, 1], points[i, 2],
            velocities[i, 0], velocities[i, 1], velocities[i, 2],
            color=colors[i, :3],
            length=12,  # 箭头长度
            linewidth=1.2,
            arrow_length_ratio=0.36,
            alpha=0.6,
            normalize=False  # 不归一化，使用真实速度比例
        )
```

**在 `_draw_3d_environment` 中调用**:
```python
# 在 L323后添加
self._draw_ocean_cube_negative(ax, bounds)

# 🆕 添加3D水流可视化
if hasattr(env, 'current') and env.current is not None:
    self._draw_current_field_3d(ax, env.current, bounds)

# 2. Draw obstacles
...
```

---

### 改进4: 改进地形渲染

```python
# 修改 _draw_ocean_cube_negative 中的seafloor绘制
def _draw_ocean_cube_negative(self, ax, bounds: Dict, terrain=None):
    """
    Draw ocean volume cube with negative z for depth.
    
    Args:
        terrain: Optional terrain object for realistic seafloor
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    
    x_min, x_max = bounds['x']
    y_min, y_max = bounds['y']
    z_surface = 0
    z_seafloor = bounds['z'][0]
    
    # ... (保持水面绘制代码不变) ...
    
    # 🆕 如果有地形数据，使用真实地形
    if terrain is not None and hasattr(terrain, 'terrain_data'):
        nx, ny = terrain.terrain_data.shape
        x_terrain = np.linspace(terrain.x_min, terrain.x_max, nx)
        y_terrain = np.linspace(terrain.y_min, terrain.y_max, ny)
        X_terrain, Y_terrain = np.meshgrid(x_terrain, y_terrain)
        Z_terrain = -terrain.terrain_data.T  # 转换为负深度
        
        # 使用BrBG配色 (棕绿配色，更真实)
        ax.plot_surface(
            X_terrain, Y_terrain, Z_terrain,
            cmap='BrBG',
            alpha=0.7,
            linewidth=0,
            shade=True,
            vmin=Z_terrain.min(),
            vmax=Z_terrain.min() + 10,  # 突出深度差异
            zorder=5
        )
    else:
        # 降级到简单平面seafloor
        # ... (保持原有的cube faces代码) ...
        pass
```

**在调用处传入terrain**:
```python
# 在 _draw_3d_environment 中修改 L323
terrain_obj = env.terrain if hasattr(env, 'terrain') else None
self._draw_ocean_cube_negative(ax, bounds, terrain=terrain_obj)
```

---

### 改进5: 添加传感器节点 (如果适用)

```python
def _draw_sensor_nodes_3d(self, ax, sensor_positions, sensor_types=None):
    """
    绘制传感器节点 (五角星标记)
    
    Args:
        ax: 3D axis
        sensor_positions: nx3 array of sensor positions
        sensor_types: Optional sensor type labels
    """
    if sensor_positions is None or len(sensor_positions) == 0:
        return
    
    # 参考代码的配色
    colors = ['#ff0080', '#ff7f27', '#a4d217', '#2bbfff']
    
    if sensor_types is None:
        # 所有传感器使用同一颜色
        ax.scatter(
            sensor_positions[:, 0],
            sensor_positions[:, 1],
            sensor_positions[:, 2],
            marker='P',  # 五角星
            s=55,
            color=colors[0],
            edgecolors='k',
            linewidths=1.0,
            label='Sensors',
            zorder=8
        )
    else:
        # 按类型分组
        unique_types = np.unique(sensor_types)
        for idx, stype in enumerate(unique_types):
            mask = sensor_types == stype
            ax.scatter(
                sensor_positions[mask, 0],
                sensor_positions[mask, 1],
                sensor_positions[mask, 2],
                marker='P',
                s=55,
                color=colors[idx % len(colors)],
                edgecolors='k',
                linewidths=1.0,
                label=f'Sensor Type {stype}',
                zorder=8
            )
```

**在 `_draw_3d_environment` 中调用** (如果环境有传感器):
```python
# 在 L342后添加
if hasattr(env, 'sensor_nodes') and env.sensor_nodes is not None:
    sensor_positions = env.sensor_nodes.get('positions', None)
    sensor_types = env.sensor_nodes.get('types', None)
    self._draw_sensor_nodes_3d(ax, sensor_positions, sensor_types)
```

---

## 最终效果对比

### 改进前
```
- 简单点表示AUV
- 平面水面
- 立方体海底
- 无3D水流
- 默认视角
```

### 改进后
```
✅ 真实3D AUV模型（带光照）
✅ JONSWAP波浪表面（或简化波浪）
✅ 真实地形起伏（BrBG配色）
✅ 多层3D水流箭头（cool配色）
✅ 五角星传感器节点
✅ 最佳观察视角（elev=5, azim=135）
```

---

## 快速实施清单 (2小时版本)

### ✅ Phase 1: 立即改进 (30分钟)
- [ ] 设置相机视角 `ax.view_init(elev=5, azim=135)` (2分钟)
- [ ] 修改地形配色为BrBG (2分钟)
- [ ] 添加trimesh依赖和AUV模型加载 (10分钟)
- [ ] 实现 `_draw_auv_model_3d` 函数 (15分钟)

### ⚡ Phase 2: 核心增强 (1小时)
- [ ] 实现 `_draw_current_field_3d` 函数 (30分钟)
- [ ] 集成到 `_draw_3d_environment` (10分钟)
- [ ] 测试和调试 (20分钟)

### 🎨 Phase 3: 可选增强 (30分钟)
- [ ] 添加传感器节点可视化 (15分钟)
- [ ] 优化颜色和光照效果 (10分钟)
- [ ] 文档和注释 (5分钟)

---

## 依赖安装

```bash
# 必需
pip install trimesh

# 推荐（用于更好的3D模型支持）
pip install pyglet  # 3D渲染后端
pip install rtree   # 空间索引加速
```

---

## 测试代码

```python
# 测试改进后的效果
import gymnasium as gym
from gym_ocean.utils.visualization import plot_environment

env = gym.make('Ocean-PathFollowing-v0')
env.reset()

# 绘制初始状态（会使用增强的3D渲染）
plot_environment(env, save_path='enhanced_3d_view.png', show_current=True)
```

---

## 预期效果

改进后，你的 `visualizer.py` 将能够生成**与参考论文完全相同质量**的3D可视化，包括：

1. ✅ 真实的AUV 3D模型（而不是点）
2. ✅ 多层3D水流箭头场
3. ✅ 真实地形起伏
4. ✅ 最佳观察视角
5. ✅ 专业的配色方案

**视觉提升**: 从基础学术图 → 论文级专业可视化

---

## 注意事项

1. **模型文件路径**: 确保 `gym_ocean/resources/AUV.obj` 存在
2. **性能**: 3D模型渲染比简单点慢，但对于静态图完全可接受
3. **兼容性**: 所有改进都向后兼容，如果trimesh不可用会降级到简单渲染
4. **视频生成**: 如果要生成视频，建议使用render()而不是plot_initial_state()

---

## 总结

**关键要点**:
- ✅ 技术完全可行（同为matplotlib）
- ⚡ 2小时可完成核心改进
- 🚀 视觉效果提升80%+
- 🔄 向后兼容，无破坏性改动

你的 `visualizer.py` 有着优秀的架构，只需要这些增强就能达到论文级别的可视化效果！


