---
title: 可视化模块
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
status: published
---

# 可视化模块

`visualization/` 模块提供环境渲染功能。

## 模块结构

```
visualization/
├── renderers/
│   ├── pyvista_renderer.py    # 3D 渲染
│   └── matplotlib_renderer.py  # 2D 渲染
└── resources/
    └── models/                  # 3D 模型资源
```

---

## PyVistaRenderer（3D 渲染）

使用 PyVista 进行高质量 3D 可视化。

```python
from gym_ocean.visualization.renderers import PyVistaRenderer

renderer = PyVistaRenderer(bounds, terrain)
renderer.render(vehicle_state, path, obstacles)
```

### 功能

- **地形渲染**: 海底地形表面
- **路径显示**: 预设路径和已行驶轨迹
- **障碍物**: 动态/静态障碍物
- **载具**: AUV 3D 模型
- **洋流场**: 流场可视化

### 使用方式

```python
# 创建环境时指定 render_mode
env = PathFollowingEnv(env_config=config, render_mode='human')

# 或手动渲染
env = PathFollowingEnv(env_config=config, render_mode='rgb_array')
frame = env.render()  # 返回 RGB 数组
```

### 视频录制

```python
# 在评估脚本中启用录制
renderer.start_recording('output.mp4')
for step in range(max_steps):
    obs, reward, done, truncated, info = env.step(action)
    if done or truncated:
        break
renderer.stop_recording()
```

---

## MatplotlibRenderer（2D 渲染）

轻量级 2D 俯视图渲染。

```python
from gym_ocean.visualization.renderers import MatplotlibRenderer

renderer = MatplotlibRenderer(bounds)
renderer.render(vehicle_state, path, obstacles)
```

### 功能

- 俯视图轨迹显示
- 障碍物位置
- 目标点标记

---

## 渲染模式

| 模式 | 说明 |
|------|------|
| `None` | 不渲染 |
| `'human'` | 交互式窗口 |
| `'rgb_array'` | 返回 RGB 数组 |

---

## 示例

### 交互式查看

```python
import gymnasium as gym

env = gym.make('Ocean-PathFollowing-v0', render_mode='human')
obs, info = env.reset()

for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()
    if terminated or truncated:
        break
        
env.close()
```

### 保存视频

```python
from gymnasium.wrappers import RecordVideo

env = gym.make('Ocean-PathFollowing-v0', render_mode='rgb_array')
env = RecordVideo(env, video_folder='./videos')

obs, info = env.reset()
for _ in range(1000):
    action = policy(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
        
env.close()
```
