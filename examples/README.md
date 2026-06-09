# Gym-Ocean 示例

本目录包含 `gym-ocean` 的各类演示示例，帮助您快速上手 AUV 仿真平台。

## 目录结构

```
examples/
├── 01_quick_start/     # 快速入门
├── 02_task_demos/      # 任务演示
├── 03_visualization/   # 可视化演示
└── 04_advanced/        # 高级功能
```

---

## 01_quick_start - 快速入门

| 文件 | 说明 |
|------|------|
| `env_creation_guide.py` | 环境创建指南，展示三种推荐方式 |

```bash
python examples/01_quick_start/env_creation_guide.py
```

---

## 02_task_demos - 任务演示

演示所有可用的 AUV 任务类型，使用 PyVista 3D 可视化。

| 文件 | 任务 | 说明 |
|------|------|------|
| `path_following_demo.py` | PathFollowing | 路径跟踪任务 |
| `terrain_following_demo.py` | TerrainFollowing | 海底地形跟踪任务 |
| `trajectory_tracking_demo.py` | TrajectoryTracking | 时间参数化轨迹跟踪 |
| `hover_demo.py` | Hover | 悬停/定点保持任务 |
| `docking_demo.py` | Docking | 对接任务 |
| `data_collection_demo.py` | DataCollection | 数据采集任务 |
| `dynamic_obstacles_demo.py` | - | 动态障碍物演示 |
| `run_all.py` | - | 运行所有任务演示 |

```bash
# 运行单个任务
python examples/02_task_demos/path_following_demo.py

# 运行所有任务
python examples/02_task_demos/run_all.py
```

---

## 03_visualization - 可视化演示

### Matplotlib 可视化

| 文件 | 说明 |
|------|------|
| `matplotlib_initial_state_demo.py` | 环境初始状态可视化（四视图） |
| `matplotlib_rollout_demo.py` | Rollout 结果分析（轨迹/状态/误差） |
| `task_visualizers_demo.py` | 任务可视化器插件系统演示 |

```bash
# 初始状态可视化
python examples/03_visualization/matplotlib_initial_state_demo.py --save

# Rollout 分析
python examples/03_visualization/matplotlib_rollout_demo.py --task terrain_following

# 任务可视化器系统
python examples/03_visualization/task_visualizers_demo.py
```

### PyVista 3D 可视化

| 文件 | 说明 |
|------|------|
| `render_modes_demo.py` | 渲染模式演示（human/rgb_array/无渲染） |
| `pyvista_3d_demo.py` | PyVista 3D 可视化完整演示 |
| `pyvista_terrain_demo.py` | 地形预设 3D 可视化 |
| `terrain_visualization.py` | 地形预设可视化 |

```bash
# PyVista 3D 可视化
python examples/03_visualization/pyvista_3d_demo.py

# 地形可视化
python examples/03_visualization/terrain_visualization.py
```

---

## 04_advanced - 高级功能

| 文件 | 说明 |
|------|------|
| `control_methods_demo.py` | 控制方法演示（PID/LOS/RL/混合控制） |
| `ocean_currents_demo.py` | 洋流系统演示（涡旋/OU过程/湍流） |
| `verify_environments.py` | 环境验证脚本 |
| `safe_rl_demo.py` | Safe RL 功能演示 |

```bash
# 控制方法对比
python examples/04_advanced/control_methods_demo.py

# 环境验证
python examples/04_advanced/verify_environments.py
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install -e .
pip install pyvista  # 可选，用于 3D 可视化
```

### 2. 运行基础示例

```python
from gym_ocean import PathFollowingEnv

# 创建环境
env = PathFollowingEnv()
obs, info = env.reset(seed=42)

# 运行仿真
for _ in range(100):
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    if done or truncated:
        break

env.close()
```

### 3. 使用 YAML 配置

```python
from gym_ocean import TerrainFollowingEnv
from gym_ocean.config import Config

# 使用 YAML 预设配置
config = Config.from_yaml('terrain_following/default')
env = TerrainFollowingEnv(env_config=config)
```

### 4. 使用 Gymnasium API

```python
import gymnasium as gym
import gym_ocean

env = gym.make('Ocean-PathFollowing-v0')
```

---

## 输出目录

可视化脚本会将截图保存到 `demo_output/` 目录。
