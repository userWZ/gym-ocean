# HoverEnv - 悬停环境

## 1. 任务定义

**目标**：控制 AUV 在指定目标点保持位置（定点悬停）。

**成功条件**：在位置容差范围内连续保持指定步数。

**失败条件**：
- 与障碍物碰撞
- 与海底碰撞
- 位置误差超过最大阈值

**代码位置**：`gym_ocean/envs/hover/env.py`

```python
class HoverEnv(BaseAUVEnv):
    """
    悬停任务环境。

    目标：在目标点保持位置。
    成功：在容差范围内保持足够长的时间。
    失败：位置误差过大或碰撞。
    """
    task_name = 'hover'
```

## 2. 任务初始化

### 初始化流程

1. 调用基类 `BaseAUVEnv.__init__()` 完成通用初始化
2. 从 `self.config` 读取任务参数
3. 加载奖励权重
4. 初始化目标位置和稳定步数计数器

### 任务参数

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `position_tolerance` | 1.0 | 位置容差（米），在此范围内视为稳定 |
| `hold_duration` | 100 | 需要保持稳定的步数 |
| `max_position_error` | 20.0 | 最大位置误差（米），超过则截断回合 |

### 代码位置

```47:56:gym_ocean/envs/hover/env.py
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self._position_tolerance = self.config.get('position_tolerance', 1.0)
        self._hold_duration = self.config.get('hold_duration', 100)
        self._max_position_error = self.config.get('max_position_error', 20.0)
        self._reward_weights = self._load_reward_weights()
        
        self._target_position: Optional[np.ndarray] = None
        self._consecutive_stable_steps = 0
```

## 3. 动作空间

与 `PathFollowingEnv` 相同，继承自 `BaseAUVEnv`。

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

悬停任务使用基础观测（无任务特定观测）：

| 组件 | 维度 | 说明 |
|-----|------|------|
| 载具状态 | 9 | 位置、速度、姿态 |
| 跟踪误差 | 2 | 横向误差、航向误差（基于目标点） |
| 控制输入 | 3 | 当前推力控制 |
| 海流观测 | 3 | 海流速度（可选） |
| 声纳读数 | N | 障碍物检测（可选） |

### 代码位置

```111:112:gym_ocean/envs/hover/env.py
    def _get_task_observation(self) -> Optional[np.ndarray]:
        return None  # 使用基础观测
```

## 5. Step 执行逻辑

### 任务步进 (_task_step)

```python
def _task_step(self, state_dict):
    # 1. 计算到目标点的位置误差
    position_error = ||p_auv - p_target||
    
    # 2. 更新稳定步数
    if is_stable():
        consecutive_stable_steps += 1
    else:
        consecutive_stable_steps = 0
    
    return current_time, {
        'target_position': target_position,
        'position_error': position_error,
        'consecutive_stable_steps': consecutive_stable_steps,
    }
```

### 稳定性判断

$$\text{is\_stable} = \|\mathbf{p}_{auv} - \mathbf{p}_{target}\| \leq \epsilon_{position}$$

其中 $\epsilon_{position}$ 为位置容差。

### 代码位置

```81:95:gym_ocean/envs/hover/env.py
    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        position_error = 0.0
        if self._target_position is not None:
            position_error = float(np.linalg.norm(self.vehicle.position - self._target_position))

        if self._is_stable():
            self._consecutive_stable_steps += 1
        else:
            self._consecutive_stable_steps = 0

        return self.current_time, {
            'target_position': self._target_position,
            'position_error': position_error,
            'consecutive_stable_steps': self._consecutive_stable_steps,
        }
```

## 6. 奖励公式

### 奖励组件

| 组件 | 公式 | 权重（默认） | 类型 |
|-----|------|-------------|------|
| 位置误差 | $r_{pos} = -w_p \cdot \frac{e_{pos}}{e_{max}}$ | 0.1 | 惩罚 |
| 速度惩罚 | $r_{vel} = -w_v \cdot \|\mathbf{v}\|$ | 0.05 | 惩罚 |
| 稳定奖励 | $r_{stable} = w_s$ (如果稳定) | 0.1 | 奖励 |
| 碰撞惩罚 | $r_{collision} = -w_c$ | 10.0 | 惩罚 |
| 成功奖励 | $r_{success} = w_{success}$ | 10.0 | 奖励 |

### 总奖励

$$r_{total} = r_{pos} + r_{vel} + r_{stable} + r_{collision} + r_{success}$$

### 位置误差计算

$$e_{pos} = \|\mathbf{p}_{auv} - \mathbf{p}_{target}\|$$

### 代码位置

```114:147:gym_ocean/envs/hover/env.py
    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        reward = 0.0
        info = {}
        w = self._reward_weights

        position_error = state_dict.get('position_error', 0.0)
        r_position = w['position'] * position_error / self._max_position_error
        reward += r_position
        info['r_position'] = r_position

        velocity = state_dict.get('velocity', np.zeros(3))
        speed = np.linalg.norm(velocity)
        r_velocity = w['velocity'] * speed
        reward += r_velocity
        info['r_velocity'] = r_velocity

        if self._is_stable():
            reward += w['stable']
            info['r_stable'] = w['stable']

        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward += w['collision']
            info['r_collision'] = w['collision']

        if self._consecutive_stable_steps >= self._hold_duration:
            reward += w['success']
            info['r_success'] = w['success']

        info['total'] = reward
        return reward, info
```

## 7. 配置项

### 完整配置示例

```yaml
# config/hover/default.yaml
task: hover

# 任务参数
position_tolerance: 1.0
hold_duration: 100
max_position_error: 20.0

# 奖励权重
reward_weights:
  position: 0.1
  velocity: 0.05
  stable: 0.1
  collision: 10.0
  success: 10.0

# 世界配置
world:
  obstacles: none
  ocean: calm
```

### 使用方式

```python
from gym_ocean.envs import HoverEnv

# 默认配置
env = HoverEnv()

# 自定义配置
env = HoverEnv(config={
    'position_tolerance': 0.5,  # 更严格的位置要求
    'hold_duration': 50,        # 更短的保持时间
    'reward_weights': {
        'position': 0.2,
        'success': 20.0,
    }
})
```

## 8. 关键机制

### 目标位置初始化

目标位置在 `_task_reset()` 中设置：

1. 首先检查世界配置中的 `hover_position`
2. 如果未设置，使用路径起点作为目标
3. 如果都没有，使用默认位置

```python
def _task_reset(self):
    hover_pos = self._world_config.path.hover_position
    if hover_pos is None and self.path is not None:
        hover_pos = self.path(0.0)  # 使用路径起点
    
    self._target_position = np.asarray(hover_pos) if hover_pos is not None else None
    self._consecutive_stable_steps = 0
```

**代码位置**：

```66:79:gym_ocean/envs/hover/env.py
    def _task_reset(self) -> Dict[str, Any]:
        hover_pos = self._world_config.path.hover_position
        if hover_pos is None and self.path is not None:
            hover_pos = self.path(0.0)

        self._target_position = np.asarray(hover_pos) if hover_pos is not None else None
        self._consecutive_stable_steps = 0

        return {
            'task_name': self.task_name,
            'target_position': self._target_position.tolist() if self._target_position is not None else None,
            'position_tolerance': self._position_tolerance,
            'hold_duration': self._hold_duration,
        }
```

### 稳定性判断

```python
def _is_stable(self) -> bool:
    if self._target_position is None:
        return False
    return np.linalg.norm(self.vehicle.position - self._target_position) <= self._position_tolerance
```

**代码位置**：

```149:152:gym_ocean/envs/hover/env.py
    def _is_stable(self) -> bool:
        if self._target_position is None:
            return False
        return np.linalg.norm(self.vehicle.position - self._target_position) <= self._position_tolerance
```

### 稳定进度计算

任务状态中包含稳定进度：

$$\text{stability\_progress} = \min\left(\frac{\text{consecutive\_stable\_steps}}{\text{hold\_duration}}, 1.0\right)$$

## 9. 终止与截断判定

### 判定流程

```
每个 step 结束后
       ↓
更新 consecutive_stable_steps
       ↓
┌──────────────────────────────────────┐
│  _is_terminated(state_dict)          │
│  检查是否稳定保持足够时间               │
└──────────────────────────────────────┘
       ↓
┌──────────────────────────────────────┐
│  _is_truncated(state_dict)           │
│  检查是否碰撞或偏离过大                 │
└──────────────────────────────────────┘
       ↓
返回 (obs, reward, terminated, truncated, info)
```

### 终止条件 (Terminated)

**定义**：任务成功完成，AUV 在目标点稳定悬停。

| 条件 | 判定公式 | 说明 |
|-----|---------|------|
| 稳定悬停 | `consecutive_stable_steps >= hold_duration` | 连续稳定步数达到要求 |

**稳定判定**：

$$\text{is\_stable} = \|\mathbf{p}_{auv} - \mathbf{p}_{target}\| \leq \epsilon_{pos}$$

其中 $\epsilon_{pos}$ 为 `position_tolerance`（默认 1.0m）。

**成功判定**：

$$\text{success} = \begin{cases}
\text{True} & \text{if } n_{stable} \geq T_{hold} \\
\text{False} & \text{otherwise}
\end{cases}$$

其中：
- $n_{stable}$：连续稳定步数
- $T_{hold}$：`hold_duration`（默认 100 步）

### 截断条件 (Truncated)

**定义**：任务异常中断，未能成功完成。

| 条件 | 判定公式 | 说明 |
|-----|---------|------|
| 障碍物碰撞 | `collided == True` | 与障碍物发生碰撞 |
| 海底碰撞 | `seafloor_collision == True` | 与海底地形碰撞 |
| 位置偏离 | $e_{pos} > e_{max}$ | 位置误差超过阈值 |
| 步数超限 | `step_count >= max_steps` | 超过最大步数（基类） |
| 奖励过低 | `cumulative_reward < min_reward` | 累积奖励低于阈值（基类） |

**位置偏离检测**：

$$\text{position\_deviation} = \|\mathbf{p}_{auv} - \mathbf{p}_{target}\| > e_{max}$$

其中 $e_{max}$ 为 `max_position_error`（默认 20.0m）。

### 稳定步数计数器逻辑

```python
# 每步更新
if is_stable():
    consecutive_stable_steps += 1
else:
    consecutive_stable_steps = 0  # 不稳定则重置
```

**关键点**：必须**连续**稳定，中间有任何不稳定状态都会重置计数器。

### 代码位置

```154:162:gym_ocean/envs/hover/env.py
    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        return self._consecutive_stable_steps >= self._hold_duration

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            return True
        if self._target_position is not None and state_dict.get('position_error', 0.0) > self._max_position_error:
            return True
        return self._check_base_truncation()
```

### 返回值说明

| 情况 | terminated | truncated | 含义 |
|-----|-----------|-----------|------|
| 稳定悬停成功 | True | False | 任务成功 |
| 碰撞 | False | True | 任务失败（碰撞） |
| 位置偏离 | False | True | 任务失败（偏离） |
| 步数超限 | False | True | 任务超时 |
| 进行中 | False | False | 任务继续 |

### 任务难度调节

通过配置参数可以调节任务难度：

| 参数 | 降低难度 | 增加难度 |
|-----|---------|---------|
| `position_tolerance` | 增大（如 2.0m） | 减小（如 0.5m） |
| `hold_duration` | 减小（如 50 步） | 增大（如 200 步） |
| `max_position_error` | 增大（如 30m） | 减小（如 10m） |
| 海流强度 | calm | rough |
