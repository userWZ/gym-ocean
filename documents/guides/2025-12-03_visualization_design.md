# Gym-Ocean 可视化系统设计文档

## 概述

Gym-Ocean 可视化系统提供统一的环境和轨迹可视化功能，支持：
- 环境初始状态展示
- 实时渲染（Gymnasium render 接口）
- 回放结果分析
- 高质量3D交互式查看（PyVista）

## 文件结构

```
gym_ocean/utils/visualization/
├── __init__.py         # 统一导出接口
├── visualizer.py       # 主可视化类（matplotlib）
└── ocean_3d_viewer.py  # 3D查看器（PyVista）
```

## 核心类

### 1. AUVVisualizer（主可视化器）

基于 matplotlib 的统一可视化系统。

```python
from gym_ocean.utils.visualization import AUVVisualizer

viz = AUVVisualizer(render_mode='rgb_array', render_fps=10)
```

**主要方法：**

| 方法 | 用途 | 输出 |
|------|------|------|
| `plot_initial_state(env)` | 环境初始化后查看场景配置 | 2x2组图 |
| `render(env)` | 实时渲染（Gymnasium接口） | 2x3组图/RGB数组 |
| `plot_rollout_results()` | 回放完成后保存曲线图 | 5张独立图 |
| `update(env, action)` | 更新内部数据历史 | - |
| `reset()` | 重置可视化状态 | - |

### 2. Ocean3DViewer（3D查看器）

基于 PyVista 的高质量3D可视化。

```python
from gym_ocean.utils.visualization import Ocean3DViewer, show_ocean_interactive

# 交互式查看
show_ocean_interactive(env)

# 自定义配置
from gym_ocean.utils.visualization import Ocean3DConfig
config = Ocean3DConfig(
    show_water_surface=True,
    wave_amplitude=1.5,
    show_current=True,
)
viewer = Ocean3DViewer(config)
viewer.plot_environment(env, save_path='ocean_3d.png')
```

## 坐标系统

所有可视化使用统一的坐标系统：
- **X轴（North）**：北向
- **Y轴（East）**：东向
- **Z轴（Depth）**：深度
  - `z = 0`：水面
  - `z < 0`：水下（负值）
  - 显示范围：水面以上3m，水面以下动态计算（基于路径深度+10m边界）

## 3D视图元素

### matplotlib组图（简化3D）

1. **海洋立方体**：蓝色半透明填充，显示水下空间边界
2. **水面**：z=0平面，蓝色半透明
3. **路径**：绿色虚线，带航点标记
4. **AUV**：橙色圆点
5. **障碍物**：紫色球体
6. **声纳射线**：红/绿射线显示探测状态

### PyVista 3D（逼真效果）

1. **水面波浪**：多频率正弦波模拟
2. **水下体积效果**：渐变蓝色滤镜
3. **3D洋流向量**：箭头显示流速流向
4. **地形**：铜色渐变海底
5. **交互控制**：旋转、缩放、平移

## 使用示例

### 1. 环境初始状态可视化

```python
from gym_ocean import AUVEnv
from gym_ocean.utils.visualization import AUVVisualizer

env = AUVEnv(task='path_following')
env.reset()

viz = AUVVisualizer()
viz.plot_initial_state(env, save_path='initial_state.png')
```

### 2. 实时渲染（视频录制）

```python
import imageio
from gym_ocean import AUVEnv
from gym_ocean.utils.visualization import AUVVisualizer

env = AUVEnv(task='path_following')
env.reset()

viz = AUVVisualizer(render_mode='rgb_array')
frames = []

for _ in range(100):
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    viz.update(env, action)
    frame = viz.render(env, force_update=True)  # force_update跳过帧率控制
    frames.append(frame)

imageio.mimsave('trajectory.mp4', frames, fps=10)
```

### 3. 回放结果分析

```python
# 运行完episode后
viz.plot_rollout_results(save_dir='results/', show=True)
```

### 4. 交互式3D查看

```python
from gym_ocean.utils.visualization import show_ocean_interactive

env = AUVEnv(task='path_following')
env.reset()
show_ocean_interactive(env)
```

**交互控制：**
- 左键拖动：旋转视角
- 滚轮：缩放
- 右键拖动：平移
- R键：重置相机
- Q键：退出

## 配置选项

### VisualizationConfig（matplotlib）

```python
@dataclass
class VisualizationConfig:
    colors: Dict[str, str]           # 颜色配置
    render_figsize: Tuple[int, int]  # 渲染图大小 (18, 10)
    static_figsize: Tuple[int, int]  # 静态图大小 (14, 10)
    history_length: int              # 历史缓冲长度 1000
    render_fps: int                  # 渲染帧率 10
    show_water_surface: bool         # 显示水面 True
```

### Ocean3DConfig（PyVista）

```python
@dataclass
class Ocean3DConfig:
    show_water_surface: bool     # 显示水面 True
    water_opacity: float         # 水面透明度 0.3
    wave_amplitude: float        # 波浪振幅 1.0
    show_underwater_volume: bool # 显示水下体积 True
    show_current: bool           # 显示洋流 True
    current_density: int         # 洋流向量密度 5
```

## 与Gymnasium集成

环境自动使用可视化器：

```python
import gymnasium as gym

# 人类可视化模式
env = gym.make('gym_ocean/Ocean-PathFollowing-v0', render_mode='human')

# RGB数组模式（视频录制）
env = gym.make('gym_ocean/Ocean-PathFollowing-v0', render_mode='rgb_array')

env.reset()
for _ in range(100):
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    frame = env.render()  # 自动调用visualizer.render()
```

## 性能说明

- **帧率控制**：默认10fps，避免渲染过于频繁
- **静态元素缓存**：海洋立方体、路径等只绘制一次
- **帧复制**：视频录制时每帧独立复制，避免引用问题
- **强制更新**：`force_update=True`跳过帧率控制，确保每帧都更新

## 依赖

- **必需**：matplotlib, numpy
- **可选**：pyvista（3D交互式查看）, imageio（视频录制）

```bash
pip install pyvista  # 安装PyVista支持
```
