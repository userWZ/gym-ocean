# DockingEnv - 对接环境

## 1. 任务定义

**目标**：控制 AUV 接近并与目标对接站对接。

**成功条件**：
- 距离对接站小于对接阈值
- 对准角度小于对准阈值

**失败条件**：
- 与障碍物碰撞
- 与海底碰撞
- 距离对接站超过最大距离

**代码位置**：`gym_ocean/envs/docking/env.py`

```python
class DockingEnv(BaseAUVEnv):
    """
    对接任务环境。

    目标：接近并与目标站对接。
    成功：以正确的对准角度进入对接区域。
    失败：碰撞或距离过远。
    """
    task_name = 'docking'
```

## 2. 任务初始化

### 初始化流程

1. 存储外部传入的对接位置（可选）
2. 调用基类 `BaseAUVEnv.__init__()`
3. 从 `self.config` 读取任务参数
4. 加载奖励权重
5. 初始化接近阶段状态

### 任务参数

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `docking_distance` | 1.0 | 对接距离阈值（米） |
| `alignment_threshold` | 10 | 对准角度阈值（度） |
| `max_distance` | 50.0 | 最大允许距离（米），超过则截断 |

### 外部对接位置注入

```python
docking_pos = np.array([50, 50, -20])
env = DockingEnv(docking_position=docking_pos)
```

### 代码位置

```44:56:gym_ocean/envs/docking/env.py
    def __init__(self, docking_position: Optional[np.ndarray] = None, *args, **kwargs):
        self._external_docking_position = docking_position
        super().__init__(*args, **kwargs)
        
        self._docking_distance_threshold = self.config.get('docking_distance', 1.0)
        self._alignment_threshold = np.deg2rad(self.config.get('alignment_threshold', 10))
        self._max_distance = self.config.get('max_distance', 50.0)
        self._reward_weights = self._load_reward_weights()
        
        self._docking_position = self._external_docking_position
        self._approach_phase = 'approach'
        self._last_distance = None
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

对接任务使用基础观测（无任务特定观测）：

| 组件 | 维度 | 说明 |
|-----|------|------|
| 载具状态 | 9 | 位置、速度、姿态 |
| 跟踪误差 | 2 | 距离误差、对准误差 |
| 控制输入 | 3 | 当前推力控制 |
| 海流观测 | 3 | 海流速度（可选） |

### 代码位置

```117:118:gym_ocean/envs/docking/env.py
    def _get_task_observation(self) -> Optional[np.ndarray]:
        return None  # 使用基础观测
```

## 5. Step 执行逻辑

### 任务步进 (_task_step)

```python
def _task_step(self, state_dict):
    # 1. 计算到对接站的距离
    distance = ||p_auv - p_dock||
    
    # 2. 计算对准误差
    alignment_error = compute_alignment_error()
    
    # 3. 更新接近阶段
    if distance <= docking_threshold * 3 and alignment <= alignment_threshold * 2:
        approach_phase = 'alignment'
    if distance <= docking_threshold * 1.5 and alignment <= alignment_threshold * 1.5:
        approach_phase = 'docking'
    
    # 4. 计算进度
    progress = max(0, 1 - distance / max_distance)
    
    return progress, {
        'docking_distance': distance,
        'docking_alignment': alignment_error,
        'approach_phase': approach_phase,
    }
```

### 对准误差计算

**期望航向**：

$$\chi_{desired} = \arctan2(y_{dock} - y_{auv}, x_{dock} - x_{auv})$$

**期望俯仰**：

$$\upsilon_{desired} = \arctan2(-(z_{dock} - z_{auv}), \|\mathbf{p}_{dock,xy} - \mathbf{p}_{auv,xy}\|)$$

**对准误差**：

$$e_{align} = \max(|\chi_{error}|, |\upsilon_{error}|)$$

其中：
- $\chi_{error} = \text{ssa}(\chi_{auv} - \chi_{desired})$（航向误差）
- $\upsilon_{error} = \text{ssa}(\upsilon_{auv} - \upsilon_{desired})$（俯仰误差）
- $\text{ssa}()$ 为最短角度函数

### 代码位置

```85:101:gym_ocean/envs/docking/env.py
    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        distance = float(np.linalg.norm(self.vehicle.position - self._docking_position))
        alignment_error = self._compute_alignment_error()

        max_dist = max(distance, self._max_distance)
        progress = max(0.0, 1 - distance / max(1.0, max_dist))

        if distance <= self._docking_distance_threshold * 3 and alignment_error <= self._alignment_threshold * 2:
            self._approach_phase = 'alignment'
        if distance <= self._docking_distance_threshold * 1.5 and alignment_error <= self._alignment_threshold * 1.5:
            self._approach_phase = 'docking'

        return progress, {
            'docking_distance': distance,
            'docking_alignment': alignment_error,
            'approach_phase': self._approach_phase,
        }
```

```156:167:gym_ocean/envs/docking/env.py
    def _compute_alignment_error(self) -> float:
        if self._docking_position is None:
            return 0.0

        direction = self._docking_position - self.vehicle.position
        horizontal = np.linalg.norm(direction[:2]) + 1e-8
        desired_heading = np.arctan2(direction[1], direction[0])
        desired_pitch = np.arctan2(-direction[2], horizontal)

        heading_error = abs(geomutils.ssa(self.vehicle.heading - desired_heading))
        pitch_error = abs(geomutils.ssa(self.vehicle.pitch - desired_pitch))
        return max(heading_error, pitch_error)
```

## 6. 奖励公式

### 奖励组件

| 组件 | 公式 | 权重（默认） | 类型 |
|-----|------|-------------|------|
| 距离减少 | $r_{dist} = w_d \cdot (d_{last} - d_{current})$ | 0.5 | 奖励 |
| 对准惩罚 | $r_{align} = -w_a \cdot \frac{e_{align}}{\pi}$ | 0.05 | 惩罚 |
| 碰撞惩罚 | $r_{collision} = -w_c$ | 10.0 | 惩罚 |
| 对接成功 | $r_{docked} = w_{dock}$ | 10.0 | 奖励 |

### 总奖励

$$r_{total} = r_{dist} + r_{align} + r_{collision} + r_{docked}$$

### 距离减少奖励

奖励与距离变化成正比，鼓励持续接近目标：

$$r_{dist} = w_d \cdot \Delta d = w_d \cdot (d_{t-1} - d_t)$$

### 代码位置

```120:154:gym_ocean/envs/docking/env.py
    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        reward = 0.0
        info = {}
        w = self._reward_weights

        distance = state_dict.get('docking_distance', self._max_distance)
        alignment = state_dict.get('docking_alignment', np.pi)

        # 距离减少奖励
        if self._last_distance is not None:
            delta = self._last_distance - distance
            r_distance = w['distance'] * delta
            reward += r_distance
            info['r_distance'] = r_distance
        self._last_distance = distance

        # 对准惩罚
        r_alignment = w['alignment'] * alignment / np.pi
        reward += r_alignment
        info['r_alignment'] = r_alignment

        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward += w['collision']
            info['r_collision'] = w['collision']

        if distance <= self._docking_distance_threshold and alignment <= self._alignment_threshold:
            reward += w['docked']
            info['r_docked'] = w['docked']

        info['total'] = reward
        return reward, info
```

## 7. 配置项

### 完整配置示例

```yaml
# config/docking/default.yaml
task: docking

# 任务参数
docking_distance: 1.0
alignment_threshold: 10    # 度
max_distance: 50.0

# 奖励权重
reward_weights:
  distance: 0.5
  alignment: 0.05
  collision: 10.0
  docked: 10.0

# 世界配置
world:
  obstacles: none
  ocean: calm
```

### 使用方式

```python
from gym_ocean.envs import DockingEnv

# 默认配置（对接位置从路径终点获取）
env = DockingEnv()

# 指定对接位置
env = DockingEnv(
    docking_position=np.array([50, 50, -20]),
    config={
        'docking_distance': 0.5,  # 更精确的对接
        'alignment_threshold': 5,  # 更严格的对准
    }
)
```

## 8. 关键机制

### 对接位置初始化

在 `_task_reset()` 中确定对接位置：

1. 首先使用外部传入的对接位置
2. 如果未传入，使用路径终点
3. 如果都没有，使用默认位置 (0, 0, 0)

```python
def _task_reset(self):
    if self._external_docking_position is None:
        if self.path is not None and hasattr(self.path, 'waypoints'):
            self._docking_position = np.asarray(self.path.waypoints[-1])
        else:
            self._docking_position = np.zeros(3)
    else:
        self._docking_position = np.asarray(self._external_docking_position)
    
    self._approach_phase = 'approach'
    self._last_distance = None
```

**代码位置**：

```65:83:gym_ocean/envs/docking/env.py
    def _task_reset(self) -> Dict[str, Any]:
        if self._external_docking_position is None:
            if self.path is not None and hasattr(self.path, 'waypoints'):
                self._docking_position = np.asarray(self.path.waypoints[-1])
            else:
                self._docking_position = np.zeros(3)
        else:
            self._docking_position = np.asarray(self._external_docking_position)

        self._approach_phase = 'approach'
        self._last_distance = None

        return {
            'task_name': self.task_name,
            'docking_position': self._docking_position.tolist(),
            'docking_distance_threshold': self._docking_distance_threshold,
            'alignment_threshold': np.rad2deg(self._alignment_threshold),
            'max_distance': self._max_distance,
        }
```

### 接近阶段状态机

对接过程分为三个阶段：

```
approach → alignment → docking
```

| 阶段 | 进入条件 | 说明 |
|-----|---------|------|
| approach | 初始阶段 | 远距离接近 |
| alignment | $d < 3 \cdot d_{threshold}$ 且 $e_{align} < 2 \cdot \theta_{threshold}$ | 开始对准 |
| docking | $d < 1.5 \cdot d_{threshold}$ 且 $e_{align} < 1.5 \cdot \theta_{threshold}$ | 精确对接 |

## 9. 终止与截断判定

### 判定流程

```
每个 step 结束后
       ↓
计算 docking_distance 和 docking_alignment
       ↓
┌──────────────────────────────────────┐
│  _is_terminated(state_dict)          │
│  检查距离和对准是否满足对接条件          │
└──────────────────────────────────────┘
       ↓
┌──────────────────────────────────────┐
│  _is_truncated(state_dict)           │
│  检查是否碰撞或距离过远                 │
└──────────────────────────────────────┘
       ↓
返回 (obs, reward, terminated, truncated, info)
```

### 终止条件 (Terminated)

**定义**：任务成功完成，AUV 成功对接。

| 条件 | 判定公式 | 说明 |
|-----|---------|------|
| 对接成功 | $d \leq d_{threshold}$ 且 $e_{align} \leq \theta_{threshold}$ | 距离和对准同时满足 |

**对接成功判定**：

$$\text{docked} = \begin{cases}
\text{True} & \text{if } d \leq d_{threshold} \land e_{align} \leq \theta_{threshold} \\
\text{False} & \text{otherwise}
\end{cases}$$

其中：
- $d = \|\mathbf{p}_{auv} - \mathbf{p}_{dock}\|$：到对接站的距离
- $e_{align} = \max(|\chi_{error}|, |\upsilon_{error}|)$：对准误差
- $d_{threshold}$：`docking_distance`（默认 1.0m）
- $\theta_{threshold}$：`alignment_threshold`（默认 10° = 0.175 rad）

**对准误差计算**：

$$\chi_{desired} = \arctan2(y_{dock} - y_{auv}, x_{dock} - x_{auv})$$

$$\upsilon_{desired} = \arctan2(-(z_{dock} - z_{auv}), \|\mathbf{p}_{dock,xy} - \mathbf{p}_{auv,xy}\|)$$

$$e_{align} = \max\left(|\text{ssa}(\chi_{auv} - \chi_{desired})|, |\text{ssa}(\upsilon_{auv} - \upsilon_{desired})|\right)$$

### 截断条件 (Truncated)

**定义**：任务异常中断，对接失败。

| 条件 | 判定公式 | 说明 |
|-----|---------|------|
| 障碍物碰撞 | `collided == True` | 与障碍物发生碰撞 |
| 海底碰撞 | `seafloor_collision == True` | 与海底地形碰撞 |
| 距离过远 | $d > d_{max}$ | 距离对接站超过最大值 |
| 步数超限 | `step_count >= max_steps` | 超过最大步数（基类） |
| 奖励过低 | `cumulative_reward < min_reward` | 累积奖励低于阈值（基类） |

**距离过远检测**：

$$\text{too\_far} = \|\mathbf{p}_{auv} - \mathbf{p}_{dock}\| > d_{max}$$

其中 $d_{max}$ 为 `max_distance`（默认 50.0m）。

### 代码位置

```169:179:gym_ocean/envs/docking/env.py
    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        distance = state_dict.get('docking_distance', float('inf'))
        alignment = state_dict.get('docking_alignment', float('inf'))
        return distance <= self._docking_distance_threshold and alignment <= self._alignment_threshold

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            return True
        if state_dict.get('docking_distance', 0.0) > self._max_distance:
            return True
        return self._check_base_truncation()
```

### 返回值说明

| 情况 | terminated | truncated | 含义 |
|-----|-----------|-----------|------|
| 对接成功 | True | False | 任务成功 |
| 碰撞 | False | True | 任务失败（碰撞） |
| 距离过远 | False | True | 任务失败（偏离） |
| 步数超限 | False | True | 任务超时 |
| 进行中 | False | False | 任务继续 |

### 任务难度调节

| 参数 | 降低难度 | 增加难度 |
|-----|---------|---------|
| `docking_distance` | 增大（如 2.0m） | 减小（如 0.5m） |
| `alignment_threshold` | 增大（如 20°） | 减小（如 5°） |
| `max_distance` | 增大（如 100m） | 减小（如 30m） |
| 海流强度 | calm | rough |
| 初始距离 | 近 | 远 |
