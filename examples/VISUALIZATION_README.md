# 任务可视化说明

## 概述

本目录包含两个可视化脚本，用于展示不同任务的执行过程和环境要素。

## 可视化脚本

### 1. `task_visualization_demo.py`
基础任务可视化，展示关键性能指标。

**功能：**
- 车辆轨迹（2D俯视图）
- 即时奖励和累积奖励曲线
- 速度变化
- 任务特定指标（能量消耗/进度）
- 综合统计信息

**使用方法：**
```bash
python examples/task_visualization_demo.py
```

**生成图片：**
- `task_energy_efficiency_visualization.png`
- `task_path_following_visualization.png`
- `task_comparison.png`

---

### 2. `task_visualization_with_environment.py`
增强版任务可视化，包含环境要素（洋流和地形）。

**功能：**

#### 2D可视化（俯视图）
- **车辆轨迹**：红色实线显示运动轨迹
- **洋流矢量场**：蓝色箭头显示洋流方向和强度
- **海底地形**：彩色等高线显示深度分布
- **深度剖面**：显示车辆深度随时间的变化
- **速度对比**：车辆速度 vs 洋流速度
- **累积奖励**：任务性能总体评估
- **即时奖励**：每步的奖励变化
- **任务指标**：能量消耗或任务进度

#### 3D可视化
- **3D轨迹**：完整的三维运动路径
- **海底地形**：3D地形表面（绿色）
- **海面**：半透明的水面（青色）
- **起点/终点**：清晰的标记点

**使用方法：**
```bash
python examples/task_visualization_with_environment.py
```

**生成图片：**
- `task_energy_efficiency_enhanced.png` - 2D增强视图
- `task_energy_efficiency_3d.png` - 3D视图
- `task_path_following_enhanced.png` - 2D增强视图
- `task_path_following_3d.png` - 3D视图

---

## 可视化元素说明

### 洋流显示
- **箭头方向**：洋流流动方向
- **箭头长度**：洋流速度大小
- **颜色**：dodgerblue（道奇蓝）
- **比例尺**：显示实际速度参考（0.5 m/s）

### 地形显示
- **2D视图**：等高线图，颜色从浅到深表示深度变化
- **3D视图**：曲面图，绿色表示海底地形
- **颜色映射**：使用 'ocean' 配色方案
- **深度范围**：默认50米深度

### 车辆轨迹
- **主轨迹**：红色粗实线
- **起点**：绿色圆点（●）
- **终点**：红色星号（★）
- **采样点**：黑色小点，显示轨迹上的关键位置

---

## 参数定制

### 修改洋流参数

在 `task_visualization_with_environment.py` 中修改：

```python
self.current = SimpleCurrent(
    mu=0.2,          # 阻尼系数（0.1-0.5，越大越平滑）
    V_min=0.1,       # 最小洋流速度 [m/s]
    V_max=0.8,       # 最大洋流速度 [m/s]
    V_init=0.5,      # 初始洋流速度 [m/s]
    alpha_init=np.pi/4,  # 水平方向角 [rad] (0=北, π/2=东)
    beta_init=0.0    # 垂直方向角 [rad]
)
```

### 修改地形参数

```python
self.terrain = Terrain(
    x_bounds=(-50, 50),      # X轴范围 [m]
    y_bounds=(-50, 50),      # Y轴范围 [m]
    default_depth=50.0       # 默认深度 [m]
)
```

### 修改运行步数

```python
visualizer = EnhancedTaskVisualizer(
    'energy_efficiency',
    max_steps=400,      # 增加或减少步数
    with_current=True   # 启用/禁用洋流
)
```

---

## 可视化示例解读

### 能效任务特点
- **低推力策略**：使用较低的推力（0.3）以节省能量
- **平滑控制**：控制输入变化较小
- **能量追踪**：实时显示累积能量消耗
- **洋流影响**：洋流会影响车辆轨迹和能量消耗

### 路径跟随任务特点
- **中等推力**：使用中等推力（0.5）以跟随路径
- **进度追踪**：显示任务完成进度
- **路径偏差**：可观察车辆与期望路径的偏差
- **环境适应**：车辆需要应对洋流扰动

---

## 技术细节

### 洋流模型
- **类型**：SimpleCurrent（一阶随机微分方程）
- **特性**：时变、有界、平滑演化
- **坐标系**：NED（北-东-深）坐标系

### 地形模型
- **类型**：Terrain（规则网格插值）
- **分辨率**：可配置的网格分辨率
- **插值方法**：双线性插值

### 图形渲染
- **库**：matplotlib + mpl_toolkits.mplot3d
- **分辨率**：150 DPI
- **格式**：PNG（可修改为PDF或SVG）

---

## 扩展功能

### 添加障碍物可视化

可以在脚本中添加障碍物绘制：

```python
# 在 visualize_2d() 方法中添加
for obstacle in self.obstacles:
    circle = plt.Circle(
        (obstacle['x'], obstacle['y']),
        obstacle['radius'],
        color='red', alpha=0.5
    )
    ax_main.add_patch(circle)
```

### 添加路径点可视化

```python
# 绘制期望路径
if hasattr(self.env, 'path') and self.env.path is not None:
    path_x = [wp[0] for wp in self.env.path]
    path_y = [wp[1] for wp in self.env.path]
    ax_main.plot(path_x, path_y, 'g--', linewidth=2, 
                alpha=0.5, label='Desired Path')
```

### 动态可视化（实时动画）

可以使用 `matplotlib.animation` 创建动画：

```python
from matplotlib.animation import FuncAnimation

def animate(frame):
    # 更新绘图
    pass

anim = FuncAnimation(fig, animate, frames=len(self.steps),
                    interval=50, blit=True)
anim.save('animation.mp4', fps=20)
```

---

## 常见问题

### Q: 洋流箭头不显示？
A: 确保 `with_current=True` 并且洋流对象正确初始化。

### Q: 地形显示为平面？
A: 默认地形是平坦的（50米深度）。可以加载自定义地形数据或生成复杂地形。

### Q: 轨迹很短或只有一个点？
A: 检查环境是否正常运行，增加 `max_steps` 参数。

### Q: 图片太大或太小？
A: 修改 `figsize=(width, height)` 和 `dpi=150` 参数。

---

## 相关文档

- [环境架构文档](../documents/ARCHITECTURE.md)
- [任务环境指南](../documents/TASK_ENVIRONMENTS_GUIDE.md)
- [洋流集成指南](../documents/JONSWAP_INTEGRATION_GUIDE.md)
- [渲染指南](../documents/RENDERING_GUIDE.md)

---

## 版本历史

- **v1.0** (2024-11-03): 基础可视化功能
- **v2.0** (2024-11-03): 添加洋流和地形显示
- **v2.1** (2024-11-03): 改进3D可视化，优化颜色配置

---

## 贡献

欢迎提出改进建议和新功能请求！

