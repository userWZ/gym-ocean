# TrajectoryTrackingEnv - 轨迹跟踪环境

## 1. 任务定义

**目标**：控制 AUV 跟踪时间参数化轨迹 $\mathbf{p}_d(t)$，在指定时间内完成轨迹跟踪。

**与路径跟踪的区别**：
- **路径跟踪**：跟踪空间曲线，进度由位置决定
- **轨迹跟踪**：跟踪时变参考点，进度由时间决定

**成功条件**：在轨迹持续时间内完成跟踪。

**失败条件**：
- 与障碍物碰撞
- 与海底碰撞
- 位置跟踪误差超过阈值

**代码位置**：`gym_ocean/envs/trajectory_tracking/env.py`

```python
class TrajectoryTrackingEnv(BaseAUVEnv):
    """
    时间参数化轨迹跟踪环境。

    目标：跟踪时间参数化轨迹。
    成功：在时间内完成轨迹跟踪。
    失败：跟踪误差过大或碰撞。
    """
    task_name = 'trajectory_tracking'
```

## 2. 任务初始化

### 初始化流程

1. 存储外部传入的轨迹对象（可选）
2. 调用基类 `BaseAUVEnv.__init__()`
3. 从 `self.config` 读取任务参数
4. 加载奖励权重

### 任务参数

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `max_position_error` | 10.0 | 最大位置跟踪误差（米），超过则截断回合 |

### 外部轨迹注入

```python
# 可以在构造时传入自定义轨迹
env = TrajectoryTrackingEnv(trajectory=my_trajectory)
```

### 代码位置

```42:49:gym_ocean/envs/trajectory_tracking/env.py
    def __init__(self, trajectory: Optional[Any] = None, *args, **kwargs):
        self._external_trajectory = trajectory
        super().__init__(*args, **kwargs)
        
        self._max_position_error = self.config.get('max_position_error', 10.0)
        self._trajectory_duration = 0.0
        self._reward_weights = self._load_reward_weights()
        self.trajectory = self._external_trajectory
```

## 3. 动作空间

与其他环境相同，继承自 `BaseAUVEnv`。

### Auto 模式

```python
action_space = Box([-1.0, -1.0], [1.0, 1.0])  # 2D
```

### Manual 模式

```python
action_space = Box([0.0, -1.0, -1.0], [1.0, 1.0, 1.0])  # 3D
```

## 4. 观测空间

### 观测向量组成

轨迹跟踪任务使用基础观测（无任务特定观测）：

| 组件 | 维度 | 说明 |
|-----|------|------|
| 载具状态 | 9 | 位置、速度、姿态 |
| 跟踪误差 | 2 | 位置误差、速度误差 |
| 控制输入 | 3 | 当前推力控制 |
| 海流观测 | 3 | 海流速度（可选） |

### 代码位置

```106:107:gym_ocean/envs/trajectory_tracking/env.py
    def _get_task_observation(self) -> Optional[np.ndarray]:
        return None  # 使用基础观测
```

## 5. Step 执行逻辑

### 任务步进 (_task_step)

```python
def _task_step(self, state_dict):
    if self.trajectory is None:
        return current_time, {}
    
    # 1. 计算世界坐标系下的速度
    R = Rzyx(φ, θ, ψ)  # 姿态旋转矩阵
    velocity_world = R @ vehicle.relative_velocity[:3]
    
    # 2. 更新轨迹跟踪器
    trajectory_tracker.update(
        t=current_time,
        vehicle_position=vehicle.position,
        vehicle_velocity=velocity_world,
        vehicle_attitude=vehicle.attitude,
        trajectory=trajectory
    )
    
    return current_time, {}
```

### 轨迹跟踪器公式

**位置误差**：

$$\mathbf{e}_p(t) = \mathbf{p}_{auv}(t) - \mathbf{p}_d(t)$$

**速度误差**：

$$\mathbf{e}_v(t) = \mathbf{v}_{auv}(t) - \mathbf{v}_d(t)$$

**期望位置/速度**：

$$\mathbf{p}_d(t) = \text{trajectory}(t)$$
$$\mathbf{v}_d(t) = \frac{d\mathbf{p}_d}{dt}$$

### 代码位置

```74:88:gym_ocean/envs/trajectory_tracking/env.py
    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        if self.trajectory is None:
            return self.current_time, {}

        R = geomutils.Rzyx(*self.vehicle.attitude)
        velocity_world = R @ self.vehicle.relative_velocity[:3]

        self.trajectory_tracker.update(
            t=self.current_time,
            vehicle_position=self.vehicle.position,
            vehicle_velocity=velocity_world,
            vehicle_attitude=self.vehicle.attitude,
            trajectory=self.trajectory
        )
        return self.current_time, {}
```

## 6. 奖励公式

### 奖励组件

| 组件 | 公式 | 权重（默认） | 类型 |
|-----|------|-------------|------|
| 位置误差 | $r_{pos} = -w_p \cdot \frac{\|\mathbf{e}_p\|}{e_{max}}$ | 0.1 | 惩罚 |
| 速度误差 | $r_{vel} = -w_v \cdot \|\mathbf{e}_v\|$ | 0.05 | 惩罚 |
| 碰撞惩罚 | $r_{collision} = -w_c$ | 10.0 | 惩罚 |
| 完成奖励 | $r_{complete} = w_{comp}$ | 10.0 | 奖励 |

### 总奖励

$$r_{total} = r_{pos} + r_{vel} + r_{collision} + r_{complete}$$

### 代码位置

```109:139:gym_ocean/envs/trajectory_tracking/env.py
    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        reward = 0.0
        info = {}
        w = self._reward_weights

        position_error = state_dict.get('position_error', np.zeros(3))
        pos_norm = np.linalg.norm(position_error) if isinstance(position_error, np.ndarray) else position_error
        r_position = w['position'] * pos_norm / self._max_position_error
        reward += r_position
        info['r_position'] = r_position

        velocity_error = state_dict.get('velocity_error', np.zeros(3))
        vel_norm = np.linalg.norm(velocity_error) if isinstance(velocity_error, np.ndarray) else velocity_error
        r_velocity = w['velocity'] * vel_norm
        reward += r_velocity
        info['r_velocity'] = r_velocity

        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward += w['collision']
            info['r_collision'] = w['collision']

        if state_dict.get('trajectory_complete', False):
            reward += w['complete']
            info['r_complete'] = w['complete']

        info['total'] = reward
        return reward, info
```

## 7. 配置项

### 完整配置示例

```yaml
# config/trajectory_tracking/default.yaml
task: trajectory_tracking

# 任务参数
max_position_error: 10.0

# 轨迹跟踪器参数
trajectory_K_p: 1.0    # 位置增益
trajectory_K_d: 2.0    # 阻尼增益

# 奖励权重
reward_weights:
  position: 0.1
  velocity: 0.05
  collision: 10.0
  complete: 10.0

# 世界配置
world:
  obstacles: none
  ocean: calm
```

### 使用方式

```python
from gym_ocean.envs import TrajectoryTrackingEnv

# 使用自定义轨迹
class MyTrajectory:
    def __init__(self, duration=100.0):
        self.duration = duration
    
    def __call__(self, t):
        # 圆形轨迹
        x = 10 * np.cos(2 * np.pi * t / self.duration)
        y = 10 * np.sin(2 * np.pi * t / self.duration)
        z = -20
        return np.array([x, y, z])
    
    def velocity(self, t):
        omega = 2 * np.pi / self.duration
        x_dot = -10 * omega * np.sin(2 * np.pi * t / self.duration)
        y_dot = 10 * omega * np.cos(2 * np.pi * t / self.duration)
        z_dot = 0
        return np.array([x_dot, y_dot, z_dot])
    
    def is_complete(self, t):
        return t >= self.duration

trajectory = MyTrajectory(duration=50.0)
env = TrajectoryTrackingEnv(trajectory=trajectory)
```

## 8. 关键机制

### 轨迹接口

轨迹对象需要实现以下接口：

```python
class Trajectory:
    duration: float  # 轨迹持续时间
    
    def __call__(self, t: float) -> np.ndarray:
        """返回时刻 t 的期望位置"""
        pass
    
    def velocity(self, t: float) -> np.ndarray:
        """返回时刻 t 的期望速度"""
        pass
    
    def is_complete(self, t: float) -> bool:
        """判断轨迹是否完成"""
        return t >= self.duration
```

### 轨迹跟踪器 (TrajectoryTracker)

```python
class TrajectoryTracker:
    def __init__(self, K_p=1.0, K_d=2.0):
        self.K_p = K_p  # 位置增益
        self.K_d = K_d  # 阻尼增益
        self.position_error = np.zeros(3)
        self.velocity_error = np.zeros(3)
    
    def update(self, t, vehicle_position, vehicle_velocity, vehicle_attitude, trajectory):
        # 获取期望状态
        p_d = trajectory(t)
        v_d = trajectory.velocity(t)
        
        # 计算误差
        self.position_error = vehicle_position - p_d
        self.velocity_error = vehicle_velocity - v_d
```

**代码位置**：`gym_ocean/envs/trajectory_tracking/navigation/trajectory_tracker.py`

### 坐标变换

轨迹跟踪需要将载具速度从体坐标系转换到世界坐标系：

$$\mathbf{v}_{world} = R_{zyx}(\phi, \theta, \psi) \cdot \mathbf{v}_{body}$$

其中 $R_{zyx}$ 是 ZYX 欧拉角旋转矩阵。

## 9. 终止与截断判定

### 判定流程

```
每个 step 结束后
       ↓
更新轨迹跟踪器，计算位置/速度误差
       ↓
┌──────────────────────────────────────┐
│  _is_terminated(state_dict)          │
│  检查轨迹是否完成                       │
└──────────────────────────────────────┘
       ↓
┌──────────────────────────────────────┐
│  _is_truncated(state_dict)           │
│  检查是否碰撞或误差过大                 │
└──────────────────────────────────────┘
       ↓
返回 (obs, reward, terminated, truncated, info)
```

### 终止条件 (Terminated)

**定义**：任务成功完成，轨迹跟踪时间结束。

| 条件 | 判定公式 | 说明 |
|-----|---------|------|
| 轨迹完成 | `trajectory.is_complete(t)` | 当前时间超过轨迹持续时间 |

**轨迹完成判定**：

$$\text{trajectory\_complete} = \begin{cases}
\text{True} & \text{if } t_{current} \geq T_{duration} \\
\text{False} & \text{otherwise}
\end{cases}$$

其中 $T_{duration}$ 为轨迹持续时间（由 `trajectory.duration` 提供）。

### 截断条件 (Truncated)

**定义**：任务异常中断，跟踪失败。

| 条件 | 判定公式 | 说明 |
|-----|---------|------|
| 障碍物碰撞 | `collided == True` | 与障碍物发生碰撞 |
| 海底碰撞 | `seafloor_collision == True` | 与海底地形碰撞 |
| 位置误差过大 | $\|\mathbf{e}_p\| > e_{max}$ | 跟踪误差超过阈值 |
| 步数超限 | `step_count >= max_steps` | 超过最大步数（基类） |
| 奖励过低 | `cumulative_reward < min_reward` | 累积奖励低于阈值（基类） |

**位置误差检测**：

$$\text{tracking\_failure} = \|\mathbf{p}_{auv}(t) - \mathbf{p}_d(t)\| > e_{max}$$

其中：
- $\mathbf{p}_{auv}(t)$：当前 AUV 位置
- $\mathbf{p}_d(t)$：期望轨迹位置
- $e_{max}$：`max_position_error`（默认 10.0m）

**注意**：位置误差可能是向量，需要计算范数：

```python
error = state_dict.get('position_error', 0.0)
if isinstance(error, np.ndarray):
    error = np.linalg.norm(error)
```

### 代码位置

```141:152:gym_ocean/envs/trajectory_tracking/env.py
    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        return state_dict.get('trajectory_complete', False)

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            return True
        error = state_dict.get('position_error', 0.0)
        if isinstance(error, np.ndarray):
            error = np.linalg.norm(error)
        if error > self._max_position_error:
            return True
        return self._check_base_truncation()
```

### 返回值说明

| 情况 | terminated | truncated | 含义 |
|-----|-----------|-----------|------|
| 轨迹完成 | True | False | 任务成功 |
| 碰撞 | False | True | 任务失败（碰撞） |
| 跟踪误差过大 | False | True | 任务失败（偏离） |
| 步数超限 | False | True | 任务超时 |
| 进行中 | False | False | 任务继续 |

### 与路径跟踪的比较

| 特性 | 路径跟踪 | 轨迹跟踪 |
|-----|---------|---------|
| 参考信号 | 空间曲线 $\mathbf{p}(s)$ | 时变曲线 $\mathbf{p}(t)$ |
| 进度定义 | 沿路径的弧长 | 时间 |
| 速度约束 | 无明确约束 | 需要跟踪期望速度 |
| 适用场景 | 避障导航 | 协调运动、编队 |
| 时间敏感性 | 低 | 高 |
| 终止条件 | 到达终点 | 时间结束 |
