# PathFollowingEnv - 路径跟踪环境

## 1. 任务定义

**目标**：控制 AUV 跟踪预定义的三维路径，从起点航行至终点。

**成功条件**：到达最后一个航路点（目标点）。

**失败条件**：
- 与障碍物碰撞
- 与海底碰撞
- 横向偏离路径超过阈值

**代码位置**：`gym_ocean/envs/path_following/env.py`

```python
class PathFollowingEnv(BaseAUVEnv):
    """
    路径跟踪环境。
    
    目标：跟踪预定义路径并到达目标点。
    成功：到达最后一个航路点。
    失败：碰撞或路径偏离过大。
    """
    task_name = 'path_following'
```

## 2. 任务初始化

### 初始化流程

1. 调用基类 `BaseAUVEnv.__init__()` 完成通用初始化
2. 从 `self.config` 读取任务参数
3. 加载奖励权重
4. 初始化航点管理器状态

### 任务参数

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `max_cross_track_error` | 15.0 | 最大横向误差阈值（米），超过则截断回合 |
| `goal_threshold` | 5.0 | 目标到达判定距离（米） |

### 代码位置

```48:59:gym_ocean/envs/path_following/env.py
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 任务参数（从 self.config 读取）
        self._max_cross_track_error = self.config.get('max_cross_track_error', 15.0)
        self._goal_threshold = self.config.get('goal_threshold', 5.0)
        
        # 奖励权重
        self._reward_weights = self._load_reward_weights()
        
        self._last_waypoint_info: Dict[str, Any] = self._empty_waypoint_info()
        self._last_progress = 0.0
```

## 3. 动作空间

继承自 `BaseAUVEnv`，根据推力模式不同：

### Auto 模式（自动推力）

```python
action_space = Box([-1.0, -1.0], [1.0, 1.0])  # 2D
```

- `action[0]`: 偏航角控制 $\delta_r \in [-1, 1]$
- `action[1]`: 俯仰角控制 $\delta_s \in [-1, 1]$

推力由 `AutoThrustController` 自动计算。

### Manual 模式（手动推力）

```python
action_space = Box([0.0, -1.0, -1.0], [1.0, 1.0, 1.0])  # 3D
```

- `action[0]`: 推力 $n \in [0, 1]$
- `action[1]`: 偏航角控制 $\delta_r \in [-1, 1]$
- `action[2]`: 俯仰角控制 $\delta_s \in [-1, 1]$

### 代码位置

```178:190:gym_ocean/envs/base_env.py
    def _setup_spaces(self) -> None:
        if self.thrust_mode == ThrustControlMode.AUTO:
            self.action_space = gym.spaces.Box(
                low=np.array([-1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0], dtype=np.float32),
                dtype=np.float32
            )
        else:
            self.action_space = gym.spaces.Box(
                low=np.array([0.0, -1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
                dtype=np.float32
            )
```

## 4. 观测空间

### 观测向量组成

路径跟踪任务使用基础观测（无任务特定观测）：

| 组件 | 维度 | 说明 |
|-----|------|------|
| 载具状态 | 9 | 位置、速度、姿态 |
| 跟踪误差 | 2 | 横向误差、航向误差 |
| 控制输入 | 3 | 当前推力控制 |
| 海流观测 | 3 | 海流速度（可选） |
| 声纳读数 | N | 障碍物检测（可选） |

### 观测空间定义

```python
observation_space = Box(low=-1.0, high=1.0, shape=(obs_dim,))
```

所有观测值归一化到 $[-1, 1]$。

### 代码位置

```137:138:gym_ocean/envs/path_following/env.py
    def _get_task_observation(self) -> Optional[np.ndarray]:
        return None  # 使用基础观测
```

## 5. Step 执行逻辑

### 执行流程

```
action
   ↓
1. _prepare_action()         # 动作预处理（自动推力模式）
   ↓
2. vehicle.step()            # 载具动力学更新
   ↓
3. collision_detector.check()  # 碰撞检测
   ↓
4. _task_step()              # 任务步进（更新路径跟踪器）
   ↓
5. _build_task_state()       # 构建任务状态
   ↓
6. _compute_reward()         # 计算奖励
   ↓
7. _is_terminated/truncated()  # 判断终止
   ↓
(obs, reward, terminated, truncated, info)
```

### 任务步进 (_task_step)

```python
def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    # 1. 获取当前航点索引
    current_waypoint = self.waypoint_manager.current_waypoint_index
    
    # 2. 计算路径进度 u ∈ [0, path_length]
    progress = self.path.get_closest_u(self.vehicle.position, current_waypoint)
    
    # 3. 更新路径跟踪器
    self.path_follower.update(
        self.vehicle.position,
        self.vehicle.relative_velocity,
        self.vehicle.attitude,
        self.path,
        progress
    )
    
    # 4. 更新航点状态
    waypoint_info = self._update_waypoints(progress)
    
    return progress, {'waypoints': waypoint_info}
```

### 路径跟踪器公式

**横向误差 (Cross-Track Error)**：

$$e_{ct} = \| \mathbf{p}_{auv} - \mathbf{p}_{path}(u^*) \|$$

其中 $u^* = \arg\min_u \| \mathbf{p}_{auv} - \mathbf{p}_{path}(u) \|$

**航向误差 (Heading Error)**：

$$\chi_{error} = \chi_{desired} - \chi_{auv}$$

其中 $\chi_{desired}$ 由前瞻点 (lookahead point) 计算：

$$\chi_{desired} = \arctan2(y_{la} - y_{auv}, x_{la} - x_{auv})$$

### 代码位置

```92:113:gym_ocean/envs/path_following/env.py
    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """执行路径跟踪任务步骤。"""
        if self.path is None:
            self._last_waypoint_info = self._empty_waypoint_info()
            return 0.0, {'waypoints': self._last_waypoint_info}

        current_waypoint = (
            self.waypoint_manager.current_waypoint_index
            if self.waypoint_manager is not None else 0
        )
        progress = self.path.get_closest_u(self.vehicle.position, current_waypoint)

        self.path_follower.update(
            self.vehicle.position,
            self.vehicle.relative_velocity,
            self.vehicle.attitude,
            self.path,
            progress
        )

        self._last_waypoint_info = self._update_waypoints(progress)
        return progress, {'waypoints': self._last_waypoint_info}
```

## 6. 奖励公式

### 奖励组件

| 组件 | 公式 | 权重（默认） | 类型 |
|-----|------|-------------|------|
| 进度奖励 | $r_{progress} = w_p \cdot \Delta p \cdot 10$ | 1.0 | 奖励 |
| 横向误差 | $r_{cte} = -w_{ct} \cdot \frac{\|e_{ct}\|}{e_{max}}$ | 0.1 | 惩罚 |
| 航向误差 | $r_{heading} = -w_h \cdot \|\chi_{error}\|$ | 0.05 | 惩罚 |
| 碰撞惩罚 | $r_{collision} = -w_c$ | 10.0 | 惩罚 |
| 目标奖励 | $r_{goal} = w_g$ | 10.0 | 奖励 |

### 总奖励

$$r_{total} = r_{progress} + r_{cte} + r_{heading} + r_{collision} + r_{goal}$$

### 进度计算

$$\Delta p = \frac{u_{current} - u_{last}}{L_{path}}$$

其中 $L_{path}$ 为路径总长度。

### 代码位置

```140:183:gym_ocean/envs/path_following/env.py
    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """计算路径跟踪奖励。"""
        reward = 0.0
        info = {}
        w = self._reward_weights

        # 进度奖励
        progress = state_dict.get('progress', 0.0)
        path_length = state_dict.get('path_length', 1.0)
        progress_normalized = progress / max(path_length, 1.0)
        delta_progress = progress_normalized - self._last_progress
        r_progress = w['progress'] * delta_progress * 10
        self._last_progress = progress_normalized
        reward += r_progress
        info['r_progress'] = r_progress

        # 横向误差惩罚
        cte = abs(state_dict.get('cross_track_error', 0.0))
        r_cross_track = w['cross_track'] * cte / self._max_cross_track_error
        reward += r_cross_track
        info['r_cross_track'] = r_cross_track

        # 航向误差惩罚
        heading_error = abs(state_dict.get('chi_error', 0.0))
        r_heading = w['heading'] * heading_error
        reward += r_heading
        info['r_heading'] = r_heading

        # 碰撞惩罚
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward += w['collision']
            info['r_collision'] = w['collision']

        # 到达目标奖励
        if state_dict.get('reached_goal', False):
            reward += w['goal']
            info['r_goal'] = w['goal']

        info['total'] = reward
        return reward, info
```

## 7. 配置项

### 完整配置示例

```yaml
# config/path_following/default.yaml
task: path_following

# 任务参数
max_cross_track_error: 15.0
goal_threshold: 5.0

# 奖励权重
reward_weights:
  progress: 1.0
  cross_track: 0.1
  heading: 0.05
  collision: 10.0
  goal: 10.0

# 导航参数
la_dist: 10.0          # 前瞻距离
cruise_speed: 1.5      # 巡航速度
accept_rad: 5.0        # 航点接受半径

# 世界配置
world:
  path:
    type: curved
    n_waypoints: 5
  obstacles: sparse
  ocean: calm
```

### 使用方式

```python
from gym_ocean.envs import PathFollowingEnv

# 默认配置
env = PathFollowingEnv()

# 自定义配置
env = PathFollowingEnv(config={
    'max_cross_track_error': 10.0,
    'reward_weights': {
        'progress': 2.0,
        'collision': 20.0,
    }
})
```

## 8. 关键机制

### 路径表示 (Path3D)

路径由 B 样条曲线表示，支持：
- 位置查询：`path(u)` → 返回位置
- 切线查询：`path.tangent(u)` → 返回切线方向
- 最近点查询：`path.get_closest_u(position)` → 返回参数 u

**代码位置**：`gym_ocean/envs/path_following/navigation/path3d.py`

### 航点管理器 (WaypointManager)

管理航点序列，判断航点到达状态：

```python
class WaypointManager:
    def update(self, position, progress):
        # 判断是否到达当前航点
        if distance < self.acceptance_radius:
            self.current_waypoint_index += 1
        return {
            'current_waypoint': self.current_waypoint_index,
            'all_reached': self.current_waypoint_index >= len(self.waypoints)
        }
```

**代码位置**：`gym_ocean/envs/path_following/navigation/waypoint_manager.py`

### 路径跟踪器 (PathFollower)

计算期望航向和俯仰角：

1. **前瞻点计算**：在当前位置前方 `la_dist` 处选取路径点
2. **期望航向**：指向前瞻点的水平角度
3. **期望俯仰**：指向前瞻点的垂直角度
4. **跟踪误差**：当前姿态与期望姿态的差值

**代码位置**：`gym_ocean/envs/path_following/navigation/path_follower.py`

## 9. 终止与截断判定

### 判定流程

```
每个 step 结束后
       ↓
计算 state_dict（包含碰撞、进度等信息）
       ↓
┌──────────────────────────────────────┐
│  _is_terminated(state_dict)          │
│  检查任务是否成功完成                   │
└──────────────────────────────────────┘
       ↓
┌──────────────────────────────────────┐
│  _is_truncated(state_dict)           │
│  检查任务是否异常中断                   │
└──────────────────────────────────────┘
       ↓
返回 (obs, reward, terminated, truncated, info)
```

### 终止条件 (Terminated)

**定义**：任务成功完成，智能体达成目标。

| 条件 | 判定公式 | 说明 |
|-----|---------|------|
| 到达目标 | `reached_goal == True` | 到达最后一个航路点 |

**到达目标判定**：

$$\text{reached\_goal} = \begin{cases} 
\text{True} & \text{if } \text{current\_waypoint\_index} \geq \text{total\_waypoints} \\
\text{False} & \text{otherwise}
\end{cases}$$

航路点到达判定（在 `WaypointManager` 中）：

$$\text{waypoint\_reached} = \|\mathbf{p}_{auv} - \mathbf{p}_{waypoint}\| < r_{accept}$$

其中 $r_{accept}$ 为航点接受半径（默认 5.0m）。

### 截断条件 (Truncated)

**定义**：任务异常中断，未能成功完成。

| 条件 | 判定公式 | 说明 |
|-----|---------|------|
| 障碍物碰撞 | `collided == True` | 与障碍物发生碰撞 |
| 海底碰撞 | `seafloor_collision == True` | 与海底地形碰撞 |
| 路径偏离 | $\|e_{ct}\| > e_{max}$ | 横向误差超过阈值 |
| 步数超限 | `step_count >= max_steps` | 超过最大步数（基类） |
| 奖励过低 | `cumulative_reward < min_reward` | 累积奖励低于阈值（基类） |

**碰撞检测**：

$$\text{collided} = \begin{cases}
\text{True} & \text{if } \exists \text{obstacle}: \|\mathbf{p}_{auv} - \mathbf{p}_{obs}\| < r_{auv} + r_{obs} \\
\text{False} & \text{otherwise}
\end{cases}$$

**海底碰撞检测**：

$$\text{seafloor\_collision} = \begin{cases}
\text{True} & \text{if } z_{auv} > z_{seafloor}(x, y) \\
\text{False} & \text{otherwise}
\end{cases}$$

（注：NED 坐标系中 z 向下为正）

**路径偏离检测**：

$$\text{path\_deviation} = |e_{ct}| > e_{max}$$

其中 $e_{max}$ 为 `max_cross_track_error`（默认 15.0m）。

### 基类截断检查

```python
def _check_base_truncation(self) -> bool:
    # 步数超限
    if self._step_count >= self._max_steps:
        return True
    # 奖励过低
    if self._cumulative_reward < self._min_reward:
        return True
    return False
```

| 参数 | 默认值 | 配置键 |
|-----|--------|-------|
| `max_steps` | 2000 | `max_t_steps` |
| `min_reward` | -50.0 | `min_reward` |

### 代码位置

```185:195:gym_ocean/envs/path_following/env.py
    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        return state_dict.get('reached_goal', False)

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        if state_dict.get('collided', False):
            return True
        if state_dict.get('seafloor_collision', False):
            return True
        if abs(state_dict.get('cross_track_error', 0.0)) > self._max_cross_track_error:
            return True
        return self._check_base_truncation()
```

### 返回值说明

| 情况 | terminated | truncated | 含义 |
|-----|-----------|-----------|------|
| 到达目标 | True | False | 任务成功 |
| 碰撞 | False | True | 任务失败（碰撞） |
| 路径偏离 | False | True | 任务失败（偏离） |
| 步数超限 | False | True | 任务超时 |
| 进行中 | False | False | 任务继续 |
