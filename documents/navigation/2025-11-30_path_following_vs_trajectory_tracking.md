# Path Following vs Trajectory Tracking

## 核心区别

### Path Following（路径跟随）

**定义**: 跟随一条**几何路径**，不考虑时间约束

**数学表示**:
- 路径: **p**_d(s) = [x(s), y(s), z(s)]^T，其中 s 是路径参数（例如弧长）
- 目标: 使载具位置 **p**(t) 尽可能接近路径上的某个点 **p**_d(s*)
- **关键**: s* 不依赖于时间 t，载具可以以任意速度沿路径移动

**控制目标**:
```
最小化空间误差：
- 横向误差 (cross-track error)
- 高度误差 (altitude error)

不关心：
- 载具在什么时间到达路径上的哪个点
- 速度是否与期望速度一致
```

**误差定义**:
- **e** = 横向偏离（垂直于路径的偏差）
- **h** = 高度偏离（垂直方向的偏差）

**适用场景**:
- 巡航任务：只需要按照指定路线行驶，不关心到达时间
- 探测任务：沿着预定路径收集数据
- 自由速度调节：可以根据能量、障碍物等自主调节速度

---

### Trajectory Tracking（轨迹跟踪）

**定义**: 跟随一条**时间参数化的轨迹**，需要同时满足空间和时间约束

**数学表示**:
- 轨迹: **p**_d(t) = [x(t), y(t), z(t)]^T，其中 t 是时间
- 期望速度: **v**_d(t) = d**p**_d(t)/dt
- 期望加速度: **a**_d(t) = d²**p**_d(t)/dt²
- 目标: 使 **p**(t) → **p**_d(t) 且 **v**(t) → **v**_d(t)

**控制目标**:
```
最小化时空误差：
- 位置误差（所有三个方向）: Δ**p** = **p**(t) - **p**_d(t)
- 速度误差: Δ**v** = **v**(t) - **v**_d(t)

关心：
- 载具在特定时间 t 必须在特定位置 **p**_d(t)
- 载具速度必须与期望速度 **v**_d(t) 匹配
```

**误差定义**:
- **e**_p = [e_x, e_y, e_z]^T = **p**(t) - **p**_d(t)  （三维位置误差）
- **e**_v = [e_u, e_v, e_w]^T = **v**(t) - **v**_d(t)  （三维速度误差）

**适用场景**:
- 编队协同：多个载具需要在同一时刻到达指定位置
- 时间敏感任务：必须在特定时间完成特定动作（如拦截、交会对接）
- 动作复现：需要精确重复一个时间序列动作

---

## 直观类比

| 概念 | Path Following | Trajectory Tracking |
|------|----------------|---------------------|
| **类比** | 沿着铁轨行驶，速度自选 | 按照列车时刻表行驶，必须准点到站 |
| **参数** | 空间参数 s（弧长） | 时间参数 t |
| **自由度** | 速度自由 | 速度受约束 |
| **误差维度** | 2D（横向+高度） | 6D（3D位置+3D速度） |
| **控制难度** | 较简单 | 较复杂 |

---

## 数学对比

### Path Following 误差

在 Serret-Frenet 坐标系（路径坐标系）中：

```
ε = R^T(χ_p, υ_p) · [p(t) - p_d(s*)]

其中：
- s* = arg min_s ||p(t) - p_d(s)||  (最近点)
- ε = [ε_tangent, ε_cross, ε_vertical]^T
- 只关心 ε_cross（横向）和 ε_vertical（高度）
```

### Trajectory Tracking 误差

在惯性坐标系（世界坐标系）中：

```
e_p(t) = p(t) - p_d(t)
e_v(t) = v(t) - v_d(t)

误差动态：
ė_p = v(t) - v_d(t) = e_v
ė_v = a(t) - a_d(t)

需要同时驱使 e_p → 0 和 e_v → 0
```

---

## 控制器对比

### Path Following 控制器（例如 LOS）

```python
# 只考虑几何误差
def path_following_control(p, ψ, p_d, χ_p, υ_p, Δ):
    """
    Args:
        p: 当前位置
        ψ: 当前航向
        p_d: 路径上的最近点
        χ_p, υ_p: 路径的航向和俯仰角
        Δ: 前视距离
    """
    # 1. 计算横向误差
    e = cross_track_error(p, p_d, χ_p, υ_p)
    
    # 2. LOS 制导
    χ_d = χ_p + atan2(-e, Δ)  # 期望航向
    
    # 3. 航向误差
    χ_error = ψ - χ_d
    
    # 4. 控制律（只控制航向，速度自由）
    δ = -K_ψ * χ_error  # 舵角
    
    return δ
```

### Trajectory Tracking 控制器（例如 PD + Feedforward）

```python
# 需要考虑位置和速度误差
def trajectory_tracking_control(p, v, ψ, p_d, v_d, a_d, ψ_d):
    """
    Args:
        p: 当前位置
        v: 当前速度
        ψ: 当前姿态
        p_d(t): 期望位置（时间函数）
        v_d(t): 期望速度（时间函数）
        a_d(t): 期望加速度（时间函数）
        ψ_d(t): 期望姿态（时间函数）
    """
    # 1. 计算位置和速度误差
    e_p = p - p_d
    e_v = v - v_d
    
    # 2. PD 控制 + 前馈
    a_cmd = a_d - K_p * e_p - K_d * e_v  # 期望加速度
    
    # 3. 姿态误差
    ψ_error = ψ - ψ_d
    
    # 4. 控制律（需要控制推力和姿态）
    thrust = compute_thrust(a_cmd, v, ψ)  # 推力必须跟踪速度
    δ = -K_ψ * ψ_error  # 舵角
    
    return thrust, δ
```

---

## 从 Path Following 到 Trajectory Tracking

### 当前实现（Path Following）

你现有的 `PathFollower` 实现的是 **Path Following**：

```python
class PathFollower:
    def update(self, vehicle_position, vehicle_attitude, path, progress):
        # 1. 找到路径上的最近点（progress 是空间参数）
        path_position = path(progress)
        
        # 2. 计算横向和高度误差
        cross_track_error = ...
        altitude_error = ...
        
        # 3. LOS 制导（基于几何误差）
        desired_heading = path_heading + atan2(-e, la_dist)
        desired_pitch = path_pitch + atan2(h, ...)
        
        # 没有速度跟踪！
```

**特点**:
- ✅ 跟踪空间路径
- ✅ 计算横向/高度误差
- ❌ 不关心时间
- ❌ 不跟踪速度

### 扩展为 Trajectory Tracking

需要添加：
1. **时间参数化轨迹**（而非空间参数化路径）
2. **速度误差计算**
3. **期望速度跟踪**
4. **前馈控制**（利用期望加速度）

---

## 实现 Trajectory Tracker

### 设计思路

```
Trajectory = Path + Timing Law

trajectory(t) = {
    position: p_d(t),
    velocity: v_d(t),
    acceleration: a_d(t),
    attitude: [φ_d(t), θ_d(t), ψ_d(t)]
}
```

### 代码框架

```python
class TrajectoryTracker:
    """
    3D Trajectory tracking with time-parameterized reference.
    """
    
    def __init__(
        self,
        K_p: np.ndarray,  # 位置增益 (3x3)
        K_d: np.ndarray,  # 速度增益 (3x3)
        use_feedforward: bool = True
    ):
        self.K_p = K_p
        self.K_d = K_d
        self.use_feedforward = use_feedforward
        
        # Tracking errors
        self.position_error = np.zeros(3)
        self.velocity_error = np.zeros(3)
        self.attitude_error = np.zeros(3)
        
    def update(
        self,
        t: float,  # 当前时间（关键！）
        vehicle_position: np.ndarray,
        vehicle_velocity: np.ndarray,
        vehicle_attitude: np.ndarray,
        trajectory: Trajectory  # 时间参数化轨迹
    ) -> dict:
        """
        Update trajectory tracking errors.
        
        Args:
            t: Current time (critical for trajectory tracking!)
            vehicle_position: [x, y, z]
            vehicle_velocity: [u, v, w] in body frame or [ẋ, ẏ, ż] in world frame
            vehicle_attitude: [roll, pitch, yaw]
            trajectory: Trajectory object with methods:
                - trajectory.position(t) -> [x, y, z]
                - trajectory.velocity(t) -> [vx, vy, vz]
                - trajectory.acceleration(t) -> [ax, ay, az]
                - trajectory.attitude(t) -> [roll, pitch, yaw]
        
        Returns:
            Dictionary with tracking errors and desired commands
        """
        # 1. 获取期望轨迹状态（在时刻 t）
        p_d = trajectory.position(t)
        v_d = trajectory.velocity(t)
        a_d = trajectory.acceleration(t) if self.use_feedforward else np.zeros(3)
        attitude_d = trajectory.attitude(t)
        
        # 2. 计算位置误差（世界坐标系）
        self.position_error = vehicle_position - p_d
        
        # 3. 计算速度误差（需要转换到同一坐标系）
        # 假设 vehicle_velocity 是世界坐标系下的速度
        self.velocity_error = vehicle_velocity - v_d
        
        # 4. 计算期望加速度（PD + 前馈）
        desired_acceleration = (
            a_d 
            - self.K_p @ self.position_error 
            - self.K_d @ self.velocity_error
        )
        
        # 5. 计算姿态误差
        self.attitude_error = vehicle_attitude - attitude_d
        
        return {
            'position_error': self.position_error,
            'velocity_error': self.velocity_error,
            'attitude_error': self.attitude_error,
            'desired_position': p_d,
            'desired_velocity': v_d,
            'desired_acceleration': desired_acceleration,
            'desired_attitude': attitude_d,
        }
    
    def get_control_command(
        self,
        tracking_result: dict,
        vehicle_mass: float,
        vehicle_inertia: np.ndarray
    ) -> dict:
        """
        Convert tracking errors to control commands.
        
        Args:
            tracking_result: Output from update()
            vehicle_mass: Vehicle mass
            vehicle_inertia: Vehicle inertia matrix
        
        Returns:
            Control commands (thrust, rudder, elevator)
        """
        # 从期望加速度计算所需推力
        desired_acc = tracking_result['desired_acceleration']
        
        # 简化：假设推力主要用于前向加速
        # 完整实现需要考虑载具动力学
        thrust = self._acceleration_to_thrust(
            desired_acc, 
            vehicle_mass
        )
        
        # 从姿态误差计算舵角
        attitude_error = tracking_result['attitude_error']
        rudder = -self.K_attitude[2] * attitude_error[2]  # yaw
        elevator = -self.K_attitude[1] * attitude_error[1]  # pitch
        
        return {
            'thrust': thrust,
            'rudder': rudder,
            'elevator': elevator,
        }
```

### 轨迹类定义

```python
class Trajectory:
    """
    Time-parameterized trajectory.
    """
    
    def __init__(
        self,
        waypoints: List[np.ndarray],
        timing: np.ndarray,  # 时间戳 [t0, t1, t2, ...]
        velocity_profile: Optional[Callable] = None
    ):
        """
        Args:
            waypoints: List of 3D waypoints [[x0,y0,z0], [x1,y1,z1], ...]
            timing: Time stamps for each waypoint [t0, t1, t2, ...]
            velocity_profile: Optional velocity profile function v(t)
        """
        self.waypoints = np.array(waypoints)
        self.timing = np.array(timing)
        
        # 创建时间插值的轨迹
        self._create_trajectory()
    
    def _create_trajectory(self):
        """创建平滑的时间参数化轨迹"""
        from scipy.interpolate import CubicSpline
        
        # 对每个坐标分别插值
        self.x_spline = CubicSpline(self.timing, self.waypoints[:, 0])
        self.y_spline = CubicSpline(self.timing, self.waypoints[:, 1])
        self.z_spline = CubicSpline(self.timing, self.waypoints[:, 2])
    
    def position(self, t: float) -> np.ndarray:
        """获取时刻 t 的期望位置"""
        return np.array([
            self.x_spline(t),
            self.y_spline(t),
            self.z_spline(t),
        ])
    
    def velocity(self, t: float) -> np.ndarray:
        """获取时刻 t 的期望速度（轨迹的一阶导数）"""
        return np.array([
            self.x_spline.derivative()(t),
            self.y_spline.derivative()(t),
            self.z_spline.derivative()(t),
        ])
    
    def acceleration(self, t: float) -> np.ndarray:
        """获取时刻 t 的期望加速度（轨迹的二阶导数）"""
        return np.array([
            self.x_spline.derivative(2)(t),
            self.y_spline.derivative(2)(t),
            self.z_spline.derivative(2)(t),
        ])
    
    def attitude(self, t: float) -> np.ndarray:
        """从速度向量计算期望姿态"""
        v = self.velocity(t)
        v_norm = np.linalg.norm(v)
        
        if v_norm < 1e-6:
            return np.array([0, 0, 0])
        
        # 期望航向（yaw）
        psi_d = np.arctan2(v[1], v[0])
        
        # 期望俯仰（pitch）
        theta_d = np.arctan2(-v[2], np.sqrt(v[0]**2 + v[1]**2))
        
        # 横滚通常为 0（对于 AUV）
        phi_d = 0.0
        
        return np.array([phi_d, theta_d, psi_d])
```

---

## 集成到 Gym-Ocean

### 方案 1: 独立实现（推荐）

创建 `TrajectoryTracker` 作为 `PathFollower` 的兄弟类：

```
gym_ocean/navigation/
├── __init__.py
├── path_follower.py       # 现有的 Path Following
├── trajectory_tracker.py  # 新增的 Trajectory Tracking
└── waypoint_manager.py
```

### 方案 2: 统一接口

创建一个抽象基类，让两者都继承：

```python
class GuidanceController(ABC):
    @abstractmethod
    def update(self, vehicle_state, reference, ...):
        pass

class PathFollower(GuidanceController):
    # 现有实现
    
class TrajectoryTracker(GuidanceController):
    # 新实现
```

### 环境使用

```python
class OceanNavigationEnv:
    def __init__(self, ..., tracking_mode='path'):
        if tracking_mode == 'path':
            self.controller = PathFollower(...)
        elif tracking_mode == 'trajectory':
            self.controller = TrajectoryTracker(...)
    
    def step(self, action):
        if isinstance(self.controller, PathFollower):
            # Path following logic
            progress = self.path.get_closest_u(position)
            errors = self.controller.update(position, attitude, path, progress)
        
        elif isinstance(self.controller, TrajectoryTracker):
            # Trajectory tracking logic
            t = self.episode_manager.current_time  # 使用仿真时间！
            errors = self.controller.update(t, position, velocity, attitude, trajectory)
```

---

## 何时使用哪个？

### 使用 Path Following 的场景

✅ **适合**:
- 巡航、探测、监测任务
- 速度可以根据环境自适应调节
- 不需要多载具协同
- 能量效率优化（可以选择最优速度）

❌ **不适合**:
- 需要精确时间同步的任务
- 编队控制
- 动态目标拦截

### 使用 Trajectory Tracking 的场景

✅ **适合**:
- 编队协同（需要时间同步）
- 时间关键任务（如拦截、交会）
- 动作复现和回放
- 需要精确速度控制

❌ **不适合**:
- 长距离巡航（轨迹规划复杂）
- 需要频繁避障的场景（轨迹需要频繁重规划）
- 能量受限场景（速度不能自由调节）

---

## 实现建议

### 第一阶段：基础实现

1. 创建 `Trajectory` 类（时间参数化）
2. 创建 `TrajectoryTracker` 类（基础 PD 控制）
3. 添加单元测试

### 第二阶段：集成

4. 在 `OceanNavigationEnv` 中添加模式切换
5. 创建 trajectory-tracking 专用的 scenario
6. 添加集成测试

### 第三阶段：高级功能

7. 添加前馈控制（利用期望加速度）
8. 添加自适应增益
9. 添加轨迹重规划功能

---

## 参考文献

1. **Fossen, T. I. (2011)**. *Handbook of Marine Craft Hydrodynamics and Motion Control*. Wiley.
   - 第 10.1 节: Path Following
   - 第 10.2 节: Trajectory Tracking

2. **Khalil, H. K. (2002)**. *Nonlinear Systems*. Prentice Hall.
   - 第 12 章: Tracking Control

3. **Slotine, J. J. E., & Li, W. (1991)**. *Applied Nonlinear Control*. Prentice Hall.
   - 第 5 章: Model Reference Adaptive Control

4. **Aguiar, A. P., & Hespanha, J. P. (2007)**. "Trajectory-tracking and path-following of underactuated autonomous vehicles with parametric modeling uncertainty." 
   *IEEE Transactions on Automatic Control*, 52(8), 1362-1379.

---

## 总结

| 特性 | Path Following | Trajectory Tracking |
|------|----------------|---------------------|
| **参数** | 空间 (s) | 时间 (t) |
| **约束** | 仅位置 | 位置 + 速度 |
| **误差** | 横向 + 高度 | 3D 位置 + 3D 速度 |
| **控制器** | 几何制导（如 LOS） | PD + 前馈 |
| **速度** | 自由选择 | 必须跟踪 |
| **复杂度** | 低 | 高 |
| **应用** | 巡航、探测 | 编队、时间关键 |

**建议**: 
- 如果你的任务**不需要时间同步**，继续使用 `PathFollower`（更简单、更高效）
- 如果你的任务**需要精确的时间-位置关系**，实现 `TrajectoryTracker`


