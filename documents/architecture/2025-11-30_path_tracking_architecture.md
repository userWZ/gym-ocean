# 路径跟踪架构说明

## 概述

本文档详细说明了 Gym-Ocean 中如何使用 `PathFollower` 和 `WaypointManager` 实现 3D 路径跟踪任务。

## 架构组件

### 1. PathFollower (路径跟随器)

**职责**: 细粒度的路径跟踪控制

**功能**:
- 计算载具相对于期望路径的位置误差（横向误差、高度误差）
- 使用前视制导法计算期望的航向角和俯仰角
- 计算载具姿态误差（航向误差、俯仰角误差）
- 提供归一化的误差信息用于强化学习观测

**关键参数**:
- `lookahead_distance`: 前视距离（默认 10.0 米）

**输出**:
```python
{
    'cross_track_error': float,     # 横向误差 (米)
    'altitude_error': float,        # 高度误差 (米)
    'heading_error': float,         # 航向误差 (弧度)
    'pitch_error': float,           # 俯仰角误差 (弧度)
    'desired_heading': float,       # 期望航向角 (弧度)
    'desired_pitch': float,         # 期望俯仰角 (弧度)
    'path_heading': float,          # 路径航向角 (弧度)
    'path_pitch': float,            # 路径俯仰角 (弧度)
}
```

### 2. WaypointManager (航点管理器)

**职责**: 粗粒度的航点管理和切换

**功能**:
- 管理一系列航点
- 跟踪当前目标航点
- 自动切换到下一个航点（当载具进入接受半径时）
- 判断是否到达最终目标
- 计算到目标的距离

**关键参数**:
- `waypoints`: 航点列表 `[[x1, y1, z1], [x2, y2, z2], ...]`
- `acceptance_radius`: 接受半径（默认 5.0 米）

**输出**:
```python
{
    'current_waypoint_index': int,   # 当前目标航点索引
    'current_waypoint': np.ndarray,  # 当前目标航点坐标
    'goal_distance': float,          # 到当前航点的距离
    'all_reached': bool,             # 是否所有航点都已到达
    'progress': float,               # 整体进度 [0, 1]
}
```

## 工作流程

### 初始化阶段

在 `OceanNavigationEnv.__init__()` 中：

```python
def _initialize_navigation(self) -> None:
    """初始化导航组件"""
    # 创建 PathFollower
    self.path_follower = PathFollower(
        lookahead_distance=self.config.get('la_dist', 10.0)
    )
    
    # WaypointManager 将在 reset() 中初始化
    self.waypoint_manager = None
```

**说明**: 
- `PathFollower` 在环境创建时就初始化，因为它的参数是固定的
- `WaypointManager` 延迟到 reset() 中初始化，因为它依赖于具体的路径配置

### Reset 阶段

在 `OceanNavigationEnv.reset()` 中：

```python
# 1. 生成环境（包括路径）
self._generate_environment()

# 2. 重置 PathFollower
self.path_follower.reset()

# 3. 从路径中提取航点，创建 WaypointManager
if self.path is not None:
    waypoints = self.path.waypoints
    self.waypoint_manager = WaypointManager(
        waypoints,
        acceptance_radius=self.config.get('accept_rad', 5.0)
    )
```

**说明**:
- 场景生成器会创建一个 `Path3D` 对象，其中包含航点列表
- 这些航点被用来初始化 `WaypointManager`
- 同时重置 `PathFollower` 的内部状态

### Step 阶段

在每个仿真步骤中，两个组件协同工作：

#### 1. 更新路径跟踪 (`_update_path_tracking`)

```python
def _update_path_tracking(self) -> float:
    """更新路径跟踪"""
    if self.path is not None:
        # 步骤 1: 使用当前航点索引辅助查找最近点
        current_waypoint = self.waypoint_manager.current_waypoint_index
        progress = self.path.get_closest_u(
            self.vehicle.position,
            current_waypoint  # 提供提示，加速搜索
        )
        
        # 步骤 2: 更新 PathFollower
        self.path_follower.update(
            self.vehicle.position,
            self.vehicle.attitude,
            self.path,
            progress
        )
        
        return progress
    return 0.0
```

**关键点**:
- `WaypointManager.current_waypoint_index` 作为提示，帮助 `path.get_closest_u()` 更快地找到最近点
- `PathFollower.update()` 计算所有的跟踪误差和期望制导命令
- 返回的 `progress` 是路径参数（0 到 length），用于跟踪载具在路径上的位置

#### 2. 更新航点状态

```python
# 在 step() 方法中
waypoint_info = self.waypoint_manager.update(self.vehicle.position)
```

**功能**:
- 检查载具是否进入当前航点的接受半径
- 如果是，自动切换到下一个航点
- 更新整体进度信息

#### 3. 构建状态字典

```python
def _build_state_dict(self, progress, waypoint_info, collision_info):
    """构建状态字典用于任务评估"""
    tracking = self.path_follower.get_normalized_errors()
    
    state_dict = {
        # 来自 PathFollower 的信息
        'cross_track_error': self.path_follower.cross_track_error,
        'heading_error': tracking['heading_error_norm'] * np.pi,
        'pitch_error': tracking['pitch_error_norm'] * np.pi,
        
        # 来自 WaypointManager 的信息
        'reached_goal': waypoint_info['all_reached'],
        'goal_distance': waypoint_info.get('goal_distance', 0.0),
        
        # 路径进度
        'progress': progress,
        
        # 其他信息...
    }
    
    return state_dict
```

#### 4. 获取观测

```python
def _get_observation(self, current_velocity):
    """获取当前观测"""
    # 从 PathFollower 获取误差
    chi_error = self.path_follower.heading_error
    upsilon_error = self.path_follower.pitch_error
    
    # 构建观测向量
    observation = self.observation_manager.observe(
        self.vehicle,
        current_velocity,
        chi_error,      # 来自 PathFollower
        upsilon_error,  # 来自 PathFollower
        sensor_readings,
        step_count,
        energy_monitor
    )
    
    return observation
```

## 组件协作关系

```
场景生成器 (Scenario Generator)
    ↓
生成路径 (Path3D with waypoints)
    ↓
    ├─→ WaypointManager (管理航点)
    │      ↓
    │   current_waypoint_index
    │      ↓
    └─→ Path.get_closest_u(position, waypoint_hint) 
           ↓
        progress (路径参数)
           ↓
        PathFollower (计算跟踪误差)
           ↓
        误差信息 + 期望制导命令
           ↓
        观测 & 奖励计算
```

### 信息流

1. **WaypointManager** → **路径搜索**
   - `current_waypoint_index` 作为搜索提示

2. **路径搜索** → **PathFollower**
   - `progress` (路径参数) 

3. **PathFollower** → **观测系统**
   - `heading_error`, `pitch_error` (用于 RL 观测)

4. **PathFollower** → **任务评估**
   - `cross_track_error`, `heading_error`, `pitch_error` (用于奖励计算)

5. **WaypointManager** → **任务评估**
   - `all_reached` (用于终止条件)
   - `goal_distance` (用于奖励计算)

## 与原始实现的对比

### 原始 PathColav3d 实现

```python
# 在 step() 中
def step(self, action):
    # ...
    
    # 1. 更新路径进度
    if self.path:
        self.prog = self.path.get_closest_u(
            self.vessel.position, 
            self.waypoint_index
        )
        
        # 2. 检查航点切换
        k = self.path.get_u_index(self.prog)
        if k > self.waypoint_index:
            print("Passed waypoint {:d}".format(k+1))
            self.waypoint_index = k
    
    # 3. 更新控制误差
    self.update_control_errors()
```

**特点**:
- 所有逻辑在一个大的 `step()` 方法中
- 航点管理和误差计算混在一起
- 难以测试和维护

### 新架构实现

```python
# 在 step() 中
def step(self, action):
    # ...
    
    # 1. 更新路径跟踪（使用 PathFollower）
    progress = self._update_path_tracking()
    
    # 2. 更新航点管理（使用 WaypointManager）
    waypoint_info = self.waypoint_manager.update(self.vehicle.position)
    
    # 3. 构建状态字典
    state_dict = self._build_state_dict(progress, waypoint_info, collision_info)
```

**优点**:
- 职责分离：航点管理和误差计算是独立的模块
- 可测试性：每个组件都可以独立测试
- 可维护性：修改一个组件不影响另一个
- 可复用性：PathFollower 和 WaypointManager 可以在其他项目中使用

## 关键算法

### PathFollower 的前视制导

基于 Line-of-Sight (LOS) 制导法：

```python
def _compute_guidance(self, path_heading, path_pitch, cross_track_error, altitude_error):
    """计算期望航向和俯仰角"""
    # 航向修正
    chi_correction = arctan2(-e, lookahead_distance)
    desired_heading = path_heading + chi_correction
    
    # 俯仰角修正
    lateral_distance = sqrt(e² + lookahead_distance²)
    upsilon_correction = arctan2(h, lateral_distance)
    desired_pitch = path_pitch + upsilon_correction
    
    return desired_heading, desired_pitch
```

详见 [PATH_FOLLOWING_PROBLEM_DEFINITION.md](PATH_FOLLOWING_PROBLEM_DEFINITION.md)

### WaypointManager 的航点切换

```python
def update(self, position):
    """更新航点状态"""
    # 计算到当前航点的距离
    distance = norm(position - current_waypoint)
    
    # 如果进入接受半径，切换到下一个航点
    if distance < acceptance_radius:
        current_waypoint_index += 1
        if current_waypoint_index >= len(waypoints):
            all_reached = True
    
    return waypoint_info
```

## 配置参数

### PathFollower 相关

```python
config = {
    'la_dist': 10.0,  # 前视距离 (米)
}
```

### WaypointManager 相关

```python
config = {
    'accept_rad': 5.0,  # 航点接受半径 (米)
}
```

## 使用示例

### 基本用法

```python
import gymnasium as gym
import gym_ocean

# 创建环境
env = gym.make('OceanNavigation-v0')

# Reset 环境
obs, info = env.reset()

# 运行一个 episode
done = False
while not done:
    # 选择动作（这里用随机动作示例）
    action = env.action_space.sample()
    
    # 执行动作
    obs, reward, terminated, truncated, info = env.step(action)
    
    # 检查是否结束
    done = terminated or truncated
    
    # 访问路径跟踪信息
    if 'waypoints' in info:
        print(f"当前航点: {info['waypoints']['current_waypoint_index']}")
        print(f"到航点距离: {info['waypoints']['goal_distance']:.2f}m")
        print(f"所有航点已到达: {info['waypoints']['all_reached']}")
    
    print(f"进度: {info['progress']:.2f}")

env.close()
```

### 高级用法：自定义路径

```python
from gym_ocean.navigation import PathFollower, WaypointManager
from gym_ocean.environment.terrain import Path3D

# 定义自定义航点
waypoints = [
    [0, 0, -10],
    [50, 50, -15],
    [100, 0, -20],
    [150, -50, -15],
    [200, 0, -10],
]

# 创建路径
path = Path3D(waypoints)

# 创建导航组件
path_follower = PathFollower(lookahead_distance=12.0)
waypoint_manager = WaypointManager(waypoints, acceptance_radius=6.0)

# 在仿真循环中使用
while not done:
    # 获取载具状态
    position = vehicle.position
    attitude = vehicle.attitude
    
    # 更新路径跟踪
    current_waypoint = waypoint_manager.current_waypoint_index
    progress = path.get_closest_u(position, current_waypoint)
    
    # 计算跟踪误差
    errors = path_follower.update(position, attitude, path, progress)
    
    # 更新航点
    waypoint_info = waypoint_manager.update(position)
    
    # 使用误差信息进行控制或奖励计算
    cross_track_error = errors['cross_track_error']
    heading_error = errors['heading_error']
    # ...
```

## 测试

### PathFollower 测试

见 `tests/unit/test_path_follower_correctness.py`

测试内容：
- 位置误差计算正确性
- 前视制导法正确性
- 与 geomutils 的集成
- 完整更新周期

### WaypointManager 测试

见 `tests/unit/test_navigation.py`

测试内容：
- 航点切换逻辑
- 距离计算
- 进度跟踪
- 边界条件

### 集成测试

见 `tests/integration/test_complete_simulation.py`

测试内容：
- PathFollower 和 WaypointManager 协同工作
- 完整的仿真流程
- 终止条件正确性

## 常见问题

### Q1: PathFollower 和 WaypointManager 哪个更重要？

两者职责不同，都很重要：
- **WaypointManager**: 决定"去哪里"（粗粒度导航）
- **PathFollower**: 决定"怎么去"（细粒度控制）

### Q2: 为什么需要 waypoint_index 作为提示？

路径可能很长，航点之间的间隔也可能很大。使用当前航点索引作为提示可以：
- 加速最近点搜索（不需要从头开始搜索整条路径）
- 避免在路径有自交或环路时找到错误的最近点

### Q3: lookahead_distance 如何选择？

`lookahead_distance` 影响控制的激进程度：
- **较小值** (e.g., 5-10m): 更快地纠正误差，但可能导致震荡
- **较大值** (e.g., 15-25m): 更平滑的轨迹，但纠正误差较慢

通常选择为载具长度的 3-5 倍。

### Q4: acceptance_radius 如何选择？

`acceptance_radius` 影响航点切换的时机：
- **较小值** (e.g., 2-3m): 要求更精确地到达航点
- **较大值** (e.g., 8-10m): 允许更宽松的航点通过判定

通常选择为载具预期跟踪误差的 2-3 倍。

### Q5: 能否只用 WaypointManager 而不用 PathFollower？

不建议。WaypointManager 只提供离散的目标点，而：
- PathFollower 提供连续的路径跟踪
- PathFollower 计算的误差对于 RL 训练和控制都很重要
- PathFollower 的前视制导提供了平滑的参考轨迹

## 参考文献

1. Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion Control*. Wiley.
   - 第 10 章：Path Following and Trajectory Tracking

2. Breivik, M., & Fossen, T. I. (2008). "Guidance Laws for Autonomous Underwater Vehicles". 
   *Underwater Vehicles*, pp. 51-76.

3. Børhaug, E., Pavlov, A., & Pettersen, K. Y. (2008). "Integral LOS control for path following of underactuated marine surface vessels in the presence of constant ocean currents". 
   *47th IEEE Conference on Decision and Control*, pp. 4984-4991.

## 总结

Gym-Ocean 使用 **PathFollower** 和 **WaypointManager** 的组合实现了模块化、可测试的路径跟踪系统：

- **PathFollower**: 负责计算跟踪误差和期望制导命令（细粒度）
- **WaypointManager**: 负责管理航点和判断任务完成（粗粒度）

这种设计相比原始的单体实现具有更好的：
- **可维护性**: 职责分离，易于理解和修改
- **可测试性**: 每个组件可以独立测试
- **可复用性**: 组件可以在其他项目中使用
- **可扩展性**: 易于添加新的导航策略或航点管理逻辑

