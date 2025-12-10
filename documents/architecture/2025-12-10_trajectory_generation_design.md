# TrajectoryTracking 轨迹初始化设计

**日期**: 2025-12-10
**任务**: 分析 TT_OA 项目的轨迹生成策略，提出 gym-ocean 的轨迹初始化改进方案
**状态**: 📝 规划中

---

## 🎯 背景

TrajectoryTracking 任务需要生成时间参数化的参考轨迹。TT_OA 项目提供了丰富的轨迹生成方法，包括：
- **螺旋轨迹**（内螺旋/外螺旋）
- **避障轨迹**（动态障碍物规避）
- **折线轨迹**
- **随机轨迹**

gym-ocean 目前主要使用 `Trajectory` 类（基于 scipy 插值），需要借鉴 TT_OA 的策略。

---

## 📊 TT_OA 轨迹生成分析

### **1. 核心轨迹类型**

#### **A. 螺旋轨迹（Spiral Trajectory）**
**文件**: `AvoidObstacles.py:277-292`

```python
def trajectory(self, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """生成3D螺旋下潜轨迹"""
    x = (30 - 0.2 * t) * np.sin((math.pi / 25) * t)
    y = (30 - 0.2 * t) * np.cos((math.pi / 25) * t)
    z = 60 - 0.6 * t  # 从60m下潜
    return x, y, z
```

**特征**：
- 半径递减：`r(t) = 30 - 0.2t`（从 30m 逐渐收缩）
- 角速度：`ω = π/25` rad/step
- 下潜率：`0.6 m/step`
- 总时长：`100.2` 秒（1002 步，dt=0.1）
- 最终深度：`60 - 0.6*100 = 0m`（到达表面）

**变种**：
- `inner_helix`: 半径递减（`RandomTraj3D.py:52`）
- `outer_helix`: 半径递增（`RandomTraj3D.py:54`）

---

#### **B. 避障轨迹（Obstacle Avoidance Trajectory）**
**文件**: `AvoidObstacles.py:333-451`

**生成流程**：
1. **基础轨迹**：螺旋轨迹
2. **障碍物放置**：随机时间 `t ∈ [4, 94]` 处放置球形障碍物
3. **交点求解**：计算轨迹与避障球（radius + safe_distance）的交点
4. **避障路径**：
   - 使用**垂直圆弧**（perpendicular circle）绕过障碍物
   - 分段 `clip_parts=5` 段
   - 使用**三次样条插值**平滑过渡

**关键参数**：
- `r_obstacle = 3.0m`：障碍物半径
- `avoid_dis = 3.0m`：安全距离
- `r_avoid = 6.0m`：避障半径

**数学原理**：
- 球面交点方程：`(x-x0)² + (y-y0)² + (z-z0)² = R²`
- 垂直圆算法：计算穿过两交点的球面最短弧
- 三次样条插值：`scipy.interpolate.interp1d(kind='cubic')`

---

#### **C. 随机轨迹（Random Trajectory）**
**文件**: `RandomTraj3D.py:99-132`

**生成逻辑**：
```python
theta = random.uniform(-π/3, π/3)  # 水平航向角
phi = random.uniform(-π/3, π/3)    # 垂直俯仰角
d = random.uniform(0.2, 0.3)       # 步长

# 每50步更新一次方向
if i % 50 == 0:
    delta_theta = random.uniform(-π/120, π/120)
    delta_phi = random.uniform(-π/180, π/180)
```

**特征**：
- 平滑随机游走
- 航向角限制：`[-π/3, π/3]`（±60°）
- 俯仰角限制：`[-π/3, π/3]`
- 步长范围：`[0.2, 0.3]m`

---

#### **D. 三维折线轨迹（Polyline Trajectory）**
**文件**: `RandomTraj3D.py:66-97`

**生成逻辑**：
```python
num_segments = random.randint(5, 9)  # 5-8段
segment_length = max_step // num_segments

# 每段随机旋转方向
delta_angle = random.uniform(-max_angle, max_angle, 3)
rotation = Rotation.from_euler('xyz', delta_angle)
current_dir = rotation.apply(current_dir)
```

**特征**：
- 5-8 个直线段
- 每段转向角：`±π/3`（±60°）
- 使用四元数旋转（`scipy.spatial.transform.Rotation`）

---

### **2. TT_OA 环境初始化流程**

**文件**: `auv_tracking_obstacle_avoidance_env.py:194-276`

```python
def reset(self, seed=None):
    # 1. 生成轨迹
    if config['obstacle_enabled']:
        # 生成避障轨迹
        (x_traj, y_traj, z_traj, obstacle, ...) = AvoidObstacles.avoid_obstacles_trajectory()
    else:
        # 简单螺旋轨迹
        t = np.arange(0, 100.2, 0.1)
        x_traj = (30 - 0.2*t) * sin(π*t/25)
        y_traj = (30 - 0.2*t) * cos(π*t/25)
        z_traj = 60 - 0.6*t

    # 2. 初始化洋流（可选）
    if config['current_enabled']:
        ocean_current = OceanCurrent(...)

    # 3. 随机化初始状态
    if config['random_start']:
        self._randomize_initial_state()

    # 4. LOS 制导（更新期望状态）
    self._update_desired_states()
```

---

## 🏗️ gym-ocean 当前轨迹系统

### **现有实现**

**类**: `Trajectory` (`gym_ocean/envs/trajectory_tracking/navigation/trajectory_tracker.py:138-266`)

```python
class Trajectory:
    def __init__(self, waypoints: np.ndarray, timing: np.ndarray,
                 interpolation_method: str = 'cubic'):
        self.waypoints = waypoints  # Nx3 array
        self.timing = timing        # N array
        # 使用 scipy.interpolate.CubicSpline

    def position(self, t: float) -> np.ndarray:
        return np.array([x_spline(t), y_spline(t), z_spline(t)])

    def velocity(self, t: float) -> np.ndarray:
        return np.array([x'(t), y'(t), z'(t)])

    def acceleration(self, t: float) -> np.ndarray:
        return np.array([x''(t), y''(t), z''(t)])

    def attitude(self, t: float) -> np.ndarray:
        """从速度向量推导姿态"""
        v = self.velocity(t)
        yaw = arctan2(v[1], v[0])
        pitch = arctan2(-v[2], sqrt(v[0]² + v[1]²))
        return [0, pitch, yaw]
```

**工厂函数**:
```python
def create_constant_velocity_trajectory(waypoints, velocity, start_time=0.0):
    """根据恒定速度计算时间戳"""
    timing = [start_time]
    for i in range(1, len(waypoints)):
        distance = norm(waypoints[i] - waypoints[i-1])
        dt = distance / velocity
        timing.append(timing[-1] + dt)
    return Trajectory(waypoints, timing)
```

---

### **现有问题**

1. **轨迹生成单一**：只支持从 waypoints 插值，缺少多样化生成方法
2. **缺少随机化**：无随机轨迹生成（PathFollowing 有 `generate_random_waypoints`）
3. **无避障集成**：没有自动避障轨迹生成
4. **参数化不足**：难以控制轨迹复杂度、曲率等特���
5. **配置不灵活**：`PathConfig.trajectory_duration` 和 `trajectory_velocity` 需要更好的封装

---

## 🎨 改进方案

### **方案 1：扩展 Trajectory 类（推荐）**

在现有 `Trajectory` 基础上添加工厂方法。

#### **新增模块结构**

```
gym_ocean/envs/trajectory_tracking/navigation/
├── trajectory_tracker.py         # 现有
├── trajectory.py                 # 重构：Trajectory 类
└── trajectory_generators.py      # 新增：轨迹生成器
```

#### **trajectory_generators.py 设计**

```python
"""
轨迹生成器模块（参考 TT_OA）

提供多种预定义轨迹生成方法：
- create_spiral_trajectory(): 螺旋轨迹
- create_random_trajectory(): 随机游走轨迹
- create_polyline_trajectory(): 折线轨迹
- create_obstacle_avoidance_trajectory(): 避障轨迹（集成 AvoidObstacles）
"""

from typing import Tuple, Optional
import numpy as np
from dataclasses import dataclass
from .trajectory import Trajectory


@dataclass
class SpiralConfig:
    """螺旋轨迹配置"""
    base_radius: float = 30.0      # 初始半径 (m)
    radius_rate: float = -0.2      # 半径变化率 (m/step), 负值=内螺旋
    angular_rate: float = np.pi/25 # 角速度 (rad/step)
    descent_rate: float = 0.6      # 下潜速度 (m/step)
    start_depth: float = -60.0     # 起始深度 (NED, m)
    duration: float = 100.0        # 总时长 (s)
    dt: float = 0.1                # 时间步长 (s)


def create_spiral_trajectory(config: SpiralConfig) -> Trajectory:
    """
    生成螺旋轨迹（参考 TT_OA）

    Args:
        config: 螺旋轨迹配置

    Returns:
        Trajectory 对象

    Example:
        >>> config = SpiralConfig(radius_rate=0.2)  # 外螺旋
        >>> traj = create_spiral_trajectory(config)
    """
    t = np.arange(0, config.duration + config.dt, config.dt)
    n_steps = len(t)

    # 半径随时间变化
    radius = config.base_radius + config.radius_rate * t

    # 计算坐标
    x = radius * np.sin(config.angular_rate * t)
    y = radius * np.cos(config.angular_rate * t)
    z = config.start_depth + config.descent_rate * t

    # 构建 waypoints
    waypoints = np.column_stack([x, y, z])
    timing = t

    return Trajectory(waypoints, timing, interpolation_method='cubic')


@dataclass
class RandomTrajectoryConfig:
    """随机轨迹配置"""
    max_steps: int = 1000
    dt: float = 0.1
    step_size_range: Tuple[float, float] = (0.2, 0.3)   # 步长范围 (m)
    heading_range: Tuple[float, float] = (-np.pi/3, np.pi/3)  # 航向角范围 (rad)
    pitch_range: Tuple[float, float] = (-np.pi/6, np.pi/6)    # 俯仰角范围 (rad)
    update_interval: int = 50  # 方向更新间隔 (steps)
    start_position: np.ndarray = np.array([0.0, 0.0, -30.0])


def create_random_trajectory(config: RandomTrajectoryConfig) -> Trajectory:
    """
    生成随机游走轨迹（参考 TT_OA RandomTraj3D）

    使用平滑随机游走生成轨迹。
    """
    x, y, z = [config.start_position[0]], [config.start_position[1]], [config.start_position[2]]

    theta = np.random.uniform(*config.heading_range)
    phi = np.random.uniform(*config.pitch_range)
    d = np.random.uniform(*config.step_size_range)

    for i in range(config.max_steps):
        if i % config.update_interval == 0:
            delta_theta = np.random.uniform(-np.pi/120, np.pi/120)
            delta_phi = np.random.uniform(-np.pi/180, np.pi/180)
            delta_d = np.random.uniform(-0.05, 0.05)

            theta = np.clip(theta + delta_theta, *config.heading_range)
            phi = np.clip(phi + delta_phi, *config.pitch_range)
            d = np.clip(d + delta_d, *config.step_size_range)

        x_new = x[-1] + np.cos(theta) * d
        y_new = y[-1] + np.sin(theta) * d
        z_new = z[-1] + np.sin(phi) * d

        x.append(x_new)
        y.append(y_new)
        z.append(z_new)

    waypoints = np.column_stack([x, y, z])
    timing = np.arange(0, len(x) * config.dt, config.dt)

    return Trajectory(waypoints, timing, interpolation_method='cubic')


@dataclass
class PolylineConfig:
    """折线轨迹配置"""
    num_segments: int = 6          # 段数
    segment_length: float = 50.0   # 每段长度 (m)
    max_turn_angle: float = np.pi/3  # 最大转向角 (rad)
    start_position: np.ndarray = np.array([0.0, 0.0, -30.0])
    start_direction: Optional[np.ndarray] = None


def create_polyline_trajectory(config: PolylineConfig) -> Trajectory:
    """
    生成3D折线轨迹（参考 TT_OA RandomTraj3D.polyline）

    使用四元数旋转生成随机折线轨迹。
    """
    from scipy.spatial.transform import Rotation

    waypoints = [config.start_position]

    if config.start_direction is None:
        current_dir = np.random.randn(3)
        current_dir /= np.linalg.norm(current_dir)
    else:
        current_dir = config.start_direction / np.linalg.norm(config.start_direction)

    for seg in range(config.num_segments):
        # 随机旋转方向
        delta_angles = np.random.uniform(
            -config.max_turn_angle,
            config.max_turn_angle,
            3
        )
        rotation = Rotation.from_euler('xyz', delta_angles)
        current_dir = rotation.apply(current_dir)

        # 计算下一个航点
        next_point = waypoints[-1] + current_dir * config.segment_length
        waypoints.append(next_point)

    waypoints = np.array(waypoints)

    # 计算时间戳（假设恒定速度）
    velocity = 1.5  # m/s
    timing = [0.0]
    for i in range(1, len(waypoints)):
        distance = np.linalg.norm(waypoints[i] - waypoints[i-1])
        timing.append(timing[-1] + distance / velocity)
    timing = np.array(timing)

    return Trajectory(waypoints, timing, interpolation_method='cubic')


@dataclass
class ObstacleAvoidanceConfig:
    """避障轨迹配置"""
    base_trajectory_config: SpiralConfig = SpiralConfig()
    obstacle_radius: float = 3.0      # 障碍物半径 (m)
    safety_distance: float = 3.0      # 安全距离 (m)
    obstacle_time_range: Tuple[float, float] = (10.0, 90.0)  # 障碍物时间范围 (s)
    clip_parts: int = 5               # 避障弧分段数


def create_obstacle_avoidance_trajectory(
    config: ObstacleAvoidanceConfig
) -> Tuple[Trajectory, Optional[dict]]:
    """
    生成带避障的轨迹（参考 TT_OA AvoidObstacles）

    Returns:
        trajectory: Trajectory 对象
        obstacle_info: 障碍物信息字典（如果生成了避障路径）
            - position: [x, y, z]
            - radius: float
            - safety_distance: float
            - intersection_points: [[x1,y1,z1], [x2,y2,z2]]

    Example:
        >>> config = ObstacleAvoidanceConfig()
        >>> traj, obs_info = create_obstacle_avoidance_trajectory(config)
    """
    # TODO: 集成 TT_OA 的 AvoidObstacles 逻辑
    # 1. 生成基础轨迹
    # 2. 随机放置障碍物
    # 3. 求解交点
    # 4. 生成避障弧（垂直圆 + 三次样条）
    # 5. 替换交点区域轨迹

    # 暂时返回基础轨迹
    base_traj = create_spiral_trajectory(config.base_trajectory_config)
    return base_traj, None
```

---

#### **配置集成**

**更新 `PathConfig`** (`gym_ocean/envs/world/world_config.py:158-185`):

```python
@dataclass
class PathConfig:
    """Path/Trajectory configuration."""

    # Path following 参数（保留）
    type: str = 'random_3d'
    n_waypoints: int = 5
    waypoints: Optional[List[List[float]]] = None

    # Trajectory tracking 新增参数
    trajectory_type: str = 'spiral'  # 'spiral', 'random', 'polyline', 'obstacle_avoidance', 'custom'

    # Spiral 配置
    spiral_config: dict = field(default_factory=lambda: {
        'base_radius': 30.0,
        'radius_rate': -0.2,
        'angular_rate': 3.14159/25,
        'descent_rate': 0.6,
        'start_depth': -60.0,
        'duration': 100.0,
    })

    # Random 配置
    random_config: dict = field(default_factory=lambda: {
        'max_steps': 1000,
        'step_size_range': [0.2, 0.3],
        'heading_range': [-1.047, 1.047],  # ±60°
        'update_interval': 50,
    })

    # Polyline 配置
    polyline_config: dict = field(default_factory=lambda: {
        'num_segments': 6,
        'segment_length': 50.0,
        'max_turn_angle': 1.047,  # 60°
    })

    # Obstacle avoidance 配置
    obstacle_avoidance_config: dict = field(default_factory=lambda: {
        'obstacle_radius': 3.0,
        'safety_distance': 3.0,
        'obstacle_time_range': [10.0, 90.0],
        'clip_parts': 5,
    })
```

---

#### **TrajectoryTrackingEnv 集成**

```python
class TrajectoryTrackingEnv(BaseAUVEnv):
    def __init__(self, trajectory: Optional[Any] = None, *args, **kwargs):
        self._external_trajectory = trajectory
        super().__init__(*args, **kwargs)

        # 如果没有外部轨迹，根据配置生成
        if self.trajectory is None:
            self.trajectory = self._generate_trajectory()

    def _generate_trajectory(self) -> Trajectory:
        """根据配置生成轨迹"""
        path_config = self._world_config.path
        traj_type = path_config.trajectory_type

        if traj_type == 'spiral':
            from .navigation.trajectory_generators import (
                create_spiral_trajectory, SpiralConfig
            )
            config = SpiralConfig(**path_config.spiral_config)
            return create_spiral_trajectory(config)

        elif traj_type == 'random':
            from .navigation.trajectory_generators import (
                create_random_trajectory, RandomTrajectoryConfig
            )
            config = RandomTrajectoryConfig(**path_config.random_config)
            return create_random_trajectory(config)

        elif traj_type == 'polyline':
            from .navigation.trajectory_generators import (
                create_polyline_trajectory, PolylineConfig
            )
            config = PolylineConfig(**path_config.polyline_config)
            return create_polyline_trajectory(config)

        elif traj_type == 'obstacle_avoidance':
            from .navigation.trajectory_generators import (
                create_obstacle_avoidance_trajectory, ObstacleAvoidanceConfig
            )
            config = ObstacleAvoidanceConfig(**path_config.obstacle_avoidance_config)
            traj, obs_info = create_obstacle_avoidance_trajectory(config)
            self._obstacle_info = obs_info
            return traj

        elif traj_type == 'custom':
            # 使用 waypoints + timing
            waypoints = np.array(path_config.waypoints)
            timing = np.linspace(0, path_config.trajectory_duration, len(waypoints))
            return Trajectory(waypoints, timing)

        else:
            raise ValueError(f"Unknown trajectory type: {traj_type}")
```

---

### **方案 2：直接集成 TT_OA 代码**

**优点**：
- 快速复用成熟代码
- 避障算法已验证

**缺点**：
- 代码风格不一致
- 依赖 TT_OA 项目结构
- 难以维护

**实现**：
```python
# 1. 复制 TT_OA 代码到 gym_ocean/envs/trajectory_tracking/utils/
gym_ocean/envs/trajectory_tracking/utils/
├── avoid_obstacles.py  # 从 TT_OA 复制
├── obstacle3d.py       # 从 TT_OA 复制
└── random_traj_3d.py   # 从 TT_OA 复制

# 2. 在 TrajectoryTrackingEnv 中直接调用
from .utils.avoid_obstacles import AvoidObstacles
x, y, z, obstacle, ... = AvoidObstacles().avoid_obstacles_trajectory()
```

---

## 🎓 使用示例

### **示例 1：螺旋轨迹**

```python
# 配置文件：config/trajectory_tracking/spiral.yaml
task: trajectory_tracking
world:
  path:
    trajectory_type: spiral
    spiral_config:
      base_radius: 40.0
      radius_rate: -0.3    # 内螺旋
      descent_rate: 0.5
      duration: 120.0

# Python
env = create_env_from_config('trajectory_tracking/spiral')
```

### **示例 2：避障轨迹**

```python
# 配置文件：config/trajectory_tracking/obstacle_avoidance.yaml
world:
  path:
    trajectory_type: obstacle_avoidance
    obstacle_avoidance_config:
      obstacle_radius: 5.0
      safety_distance: 4.0

env = create_env_from_config('trajectory_tracking/obstacle_avoidance')
```

### **示例 3：随机轨迹**

```python
from gym_ocean.envs.trajectory_tracking.navigation.trajectory_generators import (
    create_random_trajectory, RandomTrajectoryConfig
)

config = RandomTrajectoryConfig(
    max_steps=1000,
    heading_range=(-np.pi/4, np.pi/4),
)
traj = create_random_trajectory(config)

env = TrajectoryTrackingEnv(trajectory=traj)
```

---

## 📊 对比总结

| 特性 | TT_OA | gym-ocean 现状 | 建议方案 |
|------|-------|---------------|---------|
| **轨迹类型** | 4种（螺旋/随机/折线/避障） | 1种（waypoints插值） | ✅ 新增 3-4 种 |
| **避障集成** | ✅ 自动生成 | ❌ 无 | ✅ 集成 AvoidObstacles |
| **配置灵活性** | ⚠️ 硬编码参数 | ⚠️ PathConfig 不完善 | ✅ Dataclass 配置 |
| **速度/加速度** | ❌ 仅位置 | ✅ 一阶/二阶导数 | ✅ 保持优势 |
| **姿态推导** | ❌ 需要 LOS 算法 | ✅ 从速度自动推导 | ✅ 保持优势 |
| **代码质量** | ⚠️ 风格不一致 | ✅ 规范 | ✅ 保持质量 |

---

## 🚀 实施计划

### **阶段 1：基础轨迹生成器** (优先级: 高)
- [ ] 创建 `trajectory_generators.py` 模块
- [ ] 实现 `create_spiral_trajectory()`
- [ ] 实现 `create_random_trajectory()`
- [ ] 实现 `create_polyline_trajectory()`
- [ ] 更新 `PathConfig` 数据类
- [ ] 集成到 `TrajectoryTrackingEnv._generate_trajectory()`

### **阶段 2：避障轨迹** (优先级: 中)
- [ ] 移植 `AvoidObstacles` 类（重构代码风格）
- [ ] 移植 `Obstacle` 类
- [ ] 实现 `create_obstacle_avoidance_trajectory()`
- [ ] 添加避障可视化工具

### **阶段 3：配置预设** (优先级: 低)
- [ ] 创建 `config/trajectory_tracking/presets/`:
  - `spiral_inner.yaml`
  - `spiral_outer.yaml`
  - `random_exploration.yaml`
  - `obstacle_challenge.yaml`
- [ ] 文档和示例

---

## 📝 相关 Issue

- TT_OA 轨迹生成的优势：多样化、自动避障、训练难度可控
- gym-ocean 需要增强：轨迹多样性、自动化配置、Safe RL 场景支持

---

## 总结

通过借鉴 TT_OA 的轨迹生成策略，gym-ocean 可以：

✅ **增强训练多样性**：4 种轨迹类型
✅ **简化配置**：Dataclass + YAML 配置
✅ **支持 Safe RL**：避障轨迹自动生成
✅ **保持架构一致性**：与现有 PathFollowing 对齐
✅ **提升可扩展性**：工厂模式 + 生成器模块

**推荐方案**：方案 1（扩展 Trajectory 类）+ 选择性集成 TT_OA 避障算法
