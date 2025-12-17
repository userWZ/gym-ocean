---
title: 任务环境模块
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
status: published
---

# 任务环境模块

`envs/` 模块定义了 6 种 AUV 任务环境，所有环境继承自 `BaseAUVEnv`。

## 模块结构

```
envs/
├── base_env.py             # 基类
├── path_following/         # 路径跟踪
├── trajectory_tracking/    # 轨迹跟踪
├── terrain_following/      # 地形跟随
├── hover/                  # 定点悬停
├── docking/                # 对接任务
├── data_collection/        # 数据采集
├── components/             # 共享组件
│   ├── navigation/         # 导航器
│   ├── reward_calculator.py
│   ├── termination_tracker.py
│   └── ...
└── wrappers/               # 环境包装器
```

---

## BaseAUVEnv（基类）

所有任务环境的公共基类，处理：
- 载具动力学更新
- 传感器与能量监控
- 洋流模拟与碰撞检测
- 回合生命周期管理

### 状态向量

```python
state = [x, y, z, φ, θ, ψ, u, v, w, p, q, r]  # 12D

# position [x, y, z]: NED 坐标位置 (m)
# attitude [φ, θ, ψ]: 姿态角 (roll, pitch, yaw) (rad)
# linear_velocity [u, v, w]: 体坐标系线速度 (m/s)
# angular_velocity [p, q, r]: 体坐标系角速度 (rad/s)
```

### 动作空间

| 推力模式 | 动作维度 | 说明 |
|----------|----------|------|
| `manual` | 3 | [thrust, δs (pitch), δr (yaw)] |
| `auto` | 2 | [δs (pitch), δr (yaw)]，推力自动 |

### 生命周期方法

```python
class BaseAUVEnv:
    def reset(self, seed=None, options=None):
        """重置环境"""
        # 1. 生成世界（地形、障碍、洋流）
        # 2. 重置载具状态
        # 3. 调用 _task_reset()
        # 4. 返回首帧观测
        
    def step(self, action):
        """单步仿真"""
        # 1. 处理动作
        # 2. 更新障碍物、洋流
        # 3. 积分动力学
        # 4. 更新传感器、碰撞检测
        # 5. 调用 _task_step()
        # 6. 计算奖励
        # 7. 判断终止/截断
```

### 子类扩展点

| 方法 | 职责 |
|------|------|
| `_initialize_vehicle_state()` | 初始化载具状态 |
| `_task_reset()` | 任务特定的 reset 逻辑 |
| `_task_step()` | 任务特定的 step 逻辑 |
| `_build_task_state()` | 构建任务状态字典 |
| `_get_observation()` | 构建观测向量 |
| `_is_terminated()` | 判断是否完成 |
| `_is_truncated()` | 判断是否截断 |

---

## 任务环境

### PathFollowingEnv（路径跟踪）

跟踪预设的 3D 路径到达目标点。

```python
from gym_ocean.envs import PathFollowingEnv
from gym_ocean.config import Config

config = Config.from_yaml('path_following/curriculum/beginner')
env = PathFollowingEnv(env_config=config)
```

**观测**: 载具状态 + 路径跟踪误差 + 声纳数据 + 洋流（可选）

**奖励组件**: `tracking`, `obstacle_avoidance`, `roll_stability`, `energy`

**终止条件**: 到达目标点、碰撞、偏离过大

---

### TrajectoryTrackingEnv（轨迹跟踪）

跟踪带有时间约束的参考轨迹。

```python
from gym_ocean.envs import TrajectoryTrackingEnv

env = TrajectoryTrackingEnv(env_config=config)
```

**特点**: 除了空间位置，还需要满足时间约束

**观测**: 载具状态 + 轨迹跟踪误差 + 时间进度

---

### TerrainFollowingEnv（地形跟随）

跟踪沿海底地形生成的路径，保持安全高度。

```python
from gym_ocean.envs import TerrainFollowingEnv

config = Config.from_yaml('terrain_following/beginner')
env = TerrainFollowingEnv(env_config=config)
```

**特点**: 路径根据海底地形生成，保持指定间隙

**观测**: 载具状态 + 地形高度 + 路径误差

---

### HoverEnv（定点悬停）

在指定位置保持稳定悬停。

```python
from gym_ocean.envs import HoverEnv
from gym_ocean.config import TaskConfig

config = Config(
    task_config=TaskConfig.for_hover(position=[50, 50, -20])
)
env = HoverEnv(env_config=config)
```

**观测**: 载具状态 + 位置误差 + 姿态误差

**奖励组件**: `position_holding`, `attitude_stability`, `energy`

---

### DockingEnv（对接任务）

接近并对接到目标站点。

```python
from gym_ocean.envs import DockingEnv

config = Config(
    task_config=TaskConfig.for_docking(
        docking_position=[100, 100, -30],
        approach_direction=[1, 0, 0],
    )
)
env = DockingEnv(env_config=config)
```

**观测**: 载具状态 + 对接误差 + 接近角度

**终止条件**: 成功对接（位置+姿态在容差内）

---

### DataCollectionEnv（数据采集）

访问多个数据采集点。

```python
from gym_ocean.envs import DataCollectionEnv

env = DataCollectionEnv(env_config=config)
```

**观测**: 载具状态 + 已访问点 + 下一目标点

**奖励组件**: `collection_progress`, `coverage`, `energy`

---

## Components（共享组件）

### Navigation（导航器）

```python
from gym_ocean.envs.components.navigation import (
    PathFollower,      # LOS 路径跟踪
    WaypointManager,   # 航点管理
    TrajectoryTracker, # 时间轨迹跟踪
)
```

### RewardCalculator（奖励计算）

```python
from gym_ocean.envs.components import RewardCalculator

calculator = RewardCalculator(enabled_rewards, reward_weights)
reward = calculator.compute(state_dict, action)
```

### TerminationTracker（终止检测）

```python
from gym_ocean.envs.components import TerminationTracker

tracker = TerminationTracker(config)
terminated, reason = tracker.check(state_dict)
```

### SensorSystem（传感器系统）

```python
from gym_ocean.envs.components import SensorSystem

sensors = SensorSystem(sonar_config)
sensors.update(position, terrain, obstacles)
sonar_data = sensors.get_sonar_data()
```

### AutoThrustController（自动推力）

```python
from gym_ocean.envs.components import AutoThrustController

controller = AutoThrustController(Kp, Ki, target_speed)
thrust = controller.compute(current_speed, dt)
```

---

## Wrappers（环境包装器）

### SafeRLWrapper

用于安全强化学习，添加约束信息。

```python
from gym_ocean.envs.wrappers import SafeRLWrapper, wrap_safe_rl

# 使用包装函数
env = wrap_safe_rl(base_env)

# 或直接包装
env = SafeRLWrapper(base_env)

# step 返回值包含 cost
obs, reward, terminated, truncated, info = env.step(action)
cost = info['cost']  # 约束违反成本
```
