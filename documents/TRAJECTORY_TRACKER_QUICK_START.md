# Trajectory Tracker 快速入门指南

## 快速使用

### 1. 基础用法

```python
import numpy as np
from gym_ocean.navigation import TrajectoryTracker, Trajectory

# 创建时间参数化轨迹
waypoints = np.array([
    [0, 0, -10],
    [50, 50, -15],
    [100, 0, -10],
])
timing = np.array([0.0, 25.0, 50.0])  # 时间戳（秒）

trajectory = Trajectory(waypoints, timing)

# 创建轨迹跟踪器
tracker = TrajectoryTracker(
    K_p=1.0,  # 位置增益
    K_d=2.0,  # 速度增益
    use_feedforward=True
)

# 在仿真循环中使用
t = 10.0  # 当前时间
result = tracker.update(
    t=t,
    vehicle_position=vehicle.position,
    vehicle_velocity=vehicle.velocity,
    vehicle_attitude=vehicle.attitude,
    trajectory=trajectory
)

# 使用结果
position_error = result['position_error']  # 3D 位置误差
velocity_error = result['velocity_error']  # 3D 速度误差
commanded_acc = result['commanded_acceleration']  # 期望加速度
```

### 2. 与 PathFollower 对比

```python
# Path Following (现有实现)
from gym_ocean.navigation import PathFollower

path_follower = PathFollower(lookahead_distance=10.0)
result = path_follower.update(
    vehicle_position,
    vehicle_attitude,
    path,  # 几何路径 (空间参数)
    progress  # 路径参数 s
)
# 返回: cross_track_error, altitude_error, heading_error, pitch_error

# Trajectory Tracking (新实现)
from gym_ocean.navigation import TrajectoryTracker

trajectory_tracker = TrajectoryTracker(K_p=1.0, K_d=2.0)
result = trajectory_tracker.update(
    t,  # 时间参数 t (关键区别!)
    vehicle_position,
    vehicle_velocity,  # 需要速度!
    vehicle_attitude,
    trajectory  # 时间参数化轨迹
)
# 返回: position_error (3D), velocity_error (3D), commanded_acceleration
```

## 核心差异

| 特性 | PathFollower | TrajectoryTracker |
|------|--------------|-------------------|
| **参数** | 空间参数 s | 时间参数 t ⏰ |
| **输入** | position, attitude, path, **progress** | **t**, position, **velocity**, attitude, trajectory |
| **输出** | 横向误差, 高度误差 | **3D 位置误差, 3D 速度误差** |
| **控制目标** | 几何路径跟随 | **时空轨迹跟踪** |
| **速度** | 自由 | **受约束** |

## 何时使用

### 使用 PathFollower ✅

- 巡航任务：不关心到达时间
- 探测任务：沿路径收集数据
- 能量优化：可以自主调节速度
- 避障：需要灵活调整速度

### 使用 TrajectoryTracker ✅

- **编队协同**：多个载具需要时间同步
- **时间关键任务**：必须在特定时间到达
- **动作复现**：精确重复时间序列动作
- **拦截任务**：需要在特定时刻到达特定位置

## 创建轨迹的方法

### 方法 1: 直接指定时间戳

```python
from gym_ocean.navigation import Trajectory

waypoints = np.array([[0,0,0], [10,0,0], [10,10,0]])
timing = np.array([0.0, 5.0, 10.0])  # 手动指定时间

trajectory = Trajectory(waypoints, timing)
```

### 方法 2: 使用恒定速度

```python
from gym_ocean.navigation.trajectory_tracker import create_constant_velocity_trajectory

waypoints = np.array([[0,0,0], [10,0,0], [10,10,0]])
velocity = 2.0  # m/s

trajectory = create_constant_velocity_trajectory(
    waypoints, 
    velocity, 
    start_time=0.0
)
```

### 方法 3: 从 Path 转换（带速度剖面）

```python
from gym_ocean.navigation.trajectory_tracker import create_trajectory_from_path
from gym_ocean.environment.terrain import Path3D

path = Path3D(waypoints)
velocity_profile = np.array([1.0, 2.0, 1.5])  # 每个航点的速度

trajectory = create_trajectory_from_path(
    path, 
    velocity_profile, 
    start_time=0.0
)
```

## 参数调优

### K_p (位置增益)

- **较小** (0.5-1.0): 柔和响应，可能跟踪慢
- **中等** (1.0-2.0): 平衡响应 ✅ 推荐
- **较大** (2.0-5.0): 激进响应，可能震荡

### K_d (速度增益)

- **经验法则**: K_d ≈ 2 * K_p （临界阻尼）
- **较小** (1.0-2.0): 欠阻尼，可能震荡
- **中等** (2.0-4.0): 临界阻尼 ✅ 推荐
- **较大** (4.0-8.0): 过阻尼，响应慢

### use_feedforward

- **True** ✅: 使用期望加速度前馈，更好的跟踪性能
- **False**: 仅 PD 控制，适合不确定的动力学模型

## 与环境集成

### 修改 OceanNavigationEnv

```python
class OceanNavigationEnv:
    def __init__(self, ..., tracking_mode='path'):
        """
        Args:
            tracking_mode: 'path' 或 'trajectory'
        """
        self.tracking_mode = tracking_mode
        
        if tracking_mode == 'path':
            self.controller = PathFollower(lookahead_distance=10.0)
        elif tracking_mode == 'trajectory':
            self.controller = TrajectoryTracker(K_p=1.0, K_d=2.0)
        
        # 仿真时钟（用于 trajectory tracking）
        self.sim_time = 0.0
    
    def reset(self, ...):
        self.sim_time = 0.0
        
        if self.tracking_mode == 'path':
            # 创建路径
            self.path = scenario_config.path
        else:
            # 创建轨迹（时间参数化）
            waypoints = scenario_config.path.waypoints
            timing = self._compute_timing(waypoints)
            self.trajectory = Trajectory(waypoints, timing)
    
    def step(self, action):
        dt = self.config['step_size']
        self.sim_time += dt  # 更新仿真时间
        
        # 更新载具
        self.vehicle.step(action, dt, current_velocity)
        
        if self.tracking_mode == 'path':
            # Path following logic
            progress = self.path.get_closest_u(self.vehicle.position)
            errors = self.controller.update(
                self.vehicle.position,
                self.vehicle.attitude,
                self.path,
                progress
            )
        else:
            # Trajectory tracking logic
            errors = self.controller.update(
                self.sim_time,  # 使用仿真时间!
                self.vehicle.position,
                self.vehicle.velocity,  # 需要速度信息
                self.vehicle.attitude,
                self.trajectory
            )
        
        # 使用误差计算奖励...
```

## 观测空间

### PathFollower 观测

```python
observation = [
    cross_track_error,   # 1D: 横向误差
    altitude_error,      # 1D: 高度误差
    heading_error,       # 1D: 航向误差
    pitch_error,         # 1D: 俯仰角误差
    # ... 其他传感器
]
# 总共: 4 维路径跟踪信息
```

### TrajectoryTracker 观测

```python
observation = [
    position_error_x,    # 1D
    position_error_y,    # 1D
    position_error_z,    # 1D
    velocity_error_x,    # 1D
    velocity_error_y,    # 1D
    velocity_error_z,    # 1D
    roll_error,          # 1D
    pitch_error,         # 1D
    yaw_error,           # 1D
    # ... 其他传感器
]
# 总共: 9 维轨迹跟踪信息
```

## 奖励函数

### PathFollower 奖励

```python
def compute_reward(state):
    # 基于几何误差
    cross_track_penalty = -k1 * state['cross_track_error']**2
    heading_penalty = -k2 * state['heading_error']**2
    progress_reward = k3 * state['progress_delta']
    
    return cross_track_penalty + heading_penalty + progress_reward
```

### TrajectoryTracker 奖励

```python
def compute_reward(state):
    # 基于位置和速度误差
    position_penalty = -k1 * np.linalg.norm(state['position_error'])**2
    velocity_penalty = -k2 * np.linalg.norm(state['velocity_error'])**2
    
    # 时间同步奖励（如果提前/延迟完成有惩罚）
    time_penalty = -k3 * abs(state['time_error'])
    
    return position_penalty + velocity_penalty + time_penalty
```

## 运行示例

### 测试实现

```bash
# 运行单元测试
python3 -m pytest tests/unit/test_trajectory_tracker.py -v

# 运行对比演示
python3 examples/trajectory_tracking_demo.py
```

### 预期输出

```
============================= test session starts ==============================
...
tests/unit/test_trajectory_tracker.py::TestTrajectory::test_trajectory_creation PASSED
tests/unit/test_trajectory_tracker.py::TestTrajectory::test_trajectory_position PASSED
...
============================== 16 passed in 0.97s ==============================
```

## 调试技巧

### 1. 可视化误差

```python
import matplotlib.pyplot as plt

times = []
position_errors = []
velocity_errors = []

for step in range(n_steps):
    t = step * dt
    result = tracker.update(t, pos, vel, att, trajectory)
    
    times.append(t)
    position_errors.append(np.linalg.norm(result['position_error']))
    velocity_errors.append(np.linalg.norm(result['velocity_error']))

plt.plot(times, position_errors, label='Position Error')
plt.plot(times, velocity_errors, label='Velocity Error')
plt.legend()
plt.show()
```

### 2. 检查轨迹合理性

```python
# 检查速度是否合理
for t in np.linspace(0, trajectory.duration, 100):
    v = trajectory.velocity(t)
    speed = np.linalg.norm(v)
    print(f"t={t:.2f}s, speed={speed:.2f}m/s")
    
    if speed > 5.0:  # AUV 通常不超过 5 m/s
        print(f"WARNING: Speed too high at t={t:.2f}s!")
```

### 3. 监控控制命令

```python
result = tracker.update(...)
acc = result['commanded_acceleration']
acc_norm = np.linalg.norm(acc)

if acc_norm > 1.0:  # AUV 通常加速度不超过 1 m/s²
    print(f"WARNING: High acceleration: {acc_norm:.2f} m/s²")
```

## 常见问题

### Q1: 轨迹跟踪误差比路径跟随大很多？

**可能原因**:
- 速度剖面不合理（要求速度过高）
- K_p 和 K_d 增益太小
- 载具动力学限制（推力不足）

**解决方案**:
- 降低期望速度
- 增加 K_p 和 K_d
- 检查载具动力学约束

### Q2: 轨迹跟踪出现震荡？

**可能原因**:
- K_p 太大
- K_d 太小（欠阻尼）

**解决方案**:
- 降低 K_p
- 增加 K_d (尝试 K_d = 2*K_p)

### Q3: 如何在轨迹中间开始跟踪？

```python
# 从 t=10s 开始跟踪
start_time = 10.0
sim_time = start_time

# 重置载具到轨迹上的对应位置
vehicle.position = trajectory.position(start_time)
vehicle.velocity = trajectory.velocity(start_time)

# 然后正常跟踪
while not done:
    result = tracker.update(sim_time, ...)
    sim_time += dt
```

### Q4: 轨迹完成后如何处理？

```python
if trajectory.is_complete(sim_time):
    # 选项 1: 悬停在终点
    desired_pos = trajectory.position(trajectory.end_time)
    desired_vel = np.zeros(3)
    
    # 选项 2: 环回到起点
    trajectory = Trajectory(waypoints, timing)  # 重新创建
    
    # 选项 3: 终止 episode
    done = True
```

## 进一步阅读

- [PATH_FOLLOWING_VS_TRAJECTORY_TRACKING.md](PATH_FOLLOWING_VS_TRAJECTORY_TRACKING.md) - 详细对比
- [PATH_FOLLOWING_PROBLEM_DEFINITION.md](PATH_FOLLOWING_PROBLEM_DEFINITION.md) - 数学定义
- [PATH_TRACKING_ARCHITECTURE.md](PATH_TRACKING_ARCHITECTURE.md) - 架构说明

## 文件位置

```
gym_ocean/navigation/
├── path_follower.py           # Path Following 实现
├── trajectory_tracker.py      # Trajectory Tracking 实现 ← 新增
└── waypoint_manager.py        # 航点管理

tests/unit/
├── test_path_follower_correctness.py
└── test_trajectory_tracker.py  # Trajectory Tracker 测试 ← 新增

examples/
├── basic_usage.py
└── trajectory_tracking_demo.py  # 对比演示 ← 新增
```

## 总结

✅ **Path Following** → 自由速度，几何跟随  
✅ **Trajectory Tracking** → 受约束速度，时空同步

选择合适的方法取决于你的任务需求！


