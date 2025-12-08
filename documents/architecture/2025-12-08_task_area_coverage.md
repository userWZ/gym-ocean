# AreaCoverageEnv - 区域覆盖环境

## 1. 任务定义

**目标**：控制 AUV 使用传感器完成指定区域的覆盖探测。

**成功条件**：达到目标覆盖率（默认 95%）。

**失败条件**：
- 与障碍物碰撞
- 与海底碰撞
- 离开任务边界过远

**应用场景**：
- 海底测绘
- 搜救任务
- 环境监测

**代码位置**：`gym_ocean/envs/area_coverage/env.py`

```python
class AreaCoverageEnv(BaseAUVEnv):
    """
    区域覆盖环境。

    目标：使用 AUV 传感器完成指定区域的覆盖。
    成功：达到目标覆盖率（如 95%）。
    失败：碰撞、能量耗尽或离开任务边界。
    """
    task_name = 'area_coverage'
```

## 2. 任务初始化

### 初始化流程

1. 存储局部覆盖地图尺寸参数
2. 调用基类 `BaseAUVEnv.__init__()`
3. 从 `self.config` 读取任务参数
4. 加载奖励权重
5. 初始化覆盖地图

### 任务参数

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `bounds` | [0, 100, 0, 100] | 覆盖区域边界 [x_min, x_max, y_min, y_max] |
| `resolution` | 5.0 | 网格分辨率（米） |
| `sensor_radius` | 10.0 | 传感器覆盖半径（米） |
| `target_coverage` | 0.95 | 目标覆盖率 |
| `max_bounds_violation` | 20.0 | 最大允许越界距离（米） |
| `coverage_milestones` | [0.25, 0.5, 0.75, 0.9, 0.95] | 覆盖里程碑 |

### 代码位置

```51:76:gym_ocean/envs/area_coverage/env.py
    def __init__(self, coverage_local_size: int = 11, *args, **kwargs):
        self.coverage_local_size = coverage_local_size
        super().__init__(*args, **kwargs)
        
        bounds = self.config.get('bounds', [0.0, 100.0, 0.0, 100.0])
        self._bounds: Tuple[float, float, float, float] = tuple(bounds)
        self._resolution = self.config.get('resolution', 5.0)
        self._sensor_radius = self.config.get('sensor_radius', 10.0)
        self._target_coverage = self.config.get('target_coverage', 0.95)
        self._max_bounds_violation = self.config.get('max_bounds_violation', 20.0)
        self._coverage_milestones: List[float] = self.config.get('coverage_milestones', [0.25, 0.5, 0.75, 0.9, 0.95])
        
        self._reward_weights = self._load_reward_weights()
        
        map_config = CoverageMapConfig(
            bounds=self._bounds,
            resolution=self._resolution,
            sensor_radius=self._sensor_radius,
        )
        self.coverage_map = CoverageMap(map_config)
        
        self._achieved_milestones: set = set()
        self._total_distance = 0.0
        self._last_position: Optional[np.ndarray] = None
        self._last_coverage = 0.0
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

区域覆盖任务包含任务特定观测：

| 组件 | 维度 | 说明 |
|-----|------|------|
| 基础观测 | ~17 | 位置、速度、姿态、跟踪误差 |
| **局部覆盖地图** | 121 | 11×11 网格的覆盖状态 |
| **未覆盖方向** | 2 | 指向最近未覆盖区域的方向 |
| **覆盖率** | 1 | 当前覆盖率 |

总观测维度 = 基础观测 + 124

### 任务观测生成

```python
def _get_task_observation(self) -> Optional[np.ndarray]:
    coverage_obs = self._get_coverage_observation(self.vehicle.position, local_size=11)
    local_map = coverage_obs['local_coverage'].flatten()      # 121 维
    uncovered_dir = coverage_obs['uncovered_direction']       # 2 维
    coverage_rate = coverage_obs['coverage_rate']             # 1 维
    return np.concatenate([local_map, uncovered_dir, coverage_rate])
```

### 代码位置

```138:146:gym_ocean/envs/area_coverage/env.py
    def _get_task_observation(self) -> Optional[np.ndarray]:
        coverage_obs = self._get_coverage_observation(self.vehicle.position, local_size=self.coverage_local_size)
        local_map = coverage_obs['local_coverage'].flatten()
        uncovered_dir = coverage_obs['uncovered_direction']
        coverage_rate = coverage_obs['coverage_rate']
        return np.concatenate([local_map, uncovered_dir, coverage_rate])

    def _task_observation_space_size(self) -> int:
        return self.coverage_local_size ** 2 + 2 + 1
```

## 5. Step 执行逻辑

### 任务步进 (_task_step)

```python
def _task_step(self, state_dict):
    position = self.vehicle.position
    
    # 1. 更新覆盖地图
    self.coverage_map.update(position)
    
    # 2. 更新行驶距离
    if last_position is not None:
        total_distance += ||position[:2] - last_position[:2]||
    last_position = position.copy()
    
    # 3. 获取当前覆盖率
    current_coverage = self.coverage_map.get_coverage_rate()
    
    # 4. 检查里程碑
    new_milestones = []
    for milestone in coverage_milestones:
        if milestone not in achieved_milestones and current_coverage >= milestone:
            achieved_milestones.add(milestone)
            new_milestones.append(milestone)
    
    return current_coverage, {
        'coverage_rate': current_coverage,
        'new_milestones': new_milestones,
        'total_distance': total_distance,
    }
```

### 覆盖地图更新

```python
class CoverageMap:
    def update(self, position):
        # 计算传感器覆盖的网格单元
        x, y = position[0], position[1]
        
        # 遍历传感器范围内的所有网格
        for i, j in cells_in_sensor_range(x, y, sensor_radius):
            if not self.obstacle_map[i, j]:  # 非障碍物
                self.coverage_map[i, j] = 1  # 标记为已覆盖
```

### 代码位置

```104:123:gym_ocean/envs/area_coverage/env.py
    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        position = self.vehicle.position
        self.coverage_map.update(position)
        
        if self._last_position is not None:
            self._total_distance += np.linalg.norm(position[:2] - self._last_position[:2])
        self._last_position = position.copy()
        
        current_coverage = self.coverage_map.get_coverage_rate()
        new_milestones = []
        for milestone in self._coverage_milestones:
            if milestone not in self._achieved_milestones and current_coverage >= milestone:
                self._achieved_milestones.add(milestone)
                new_milestones.append(milestone)
        
        return current_coverage, {
            'coverage_rate': current_coverage,
            'new_milestones': new_milestones,
            'total_distance': self._total_distance,
        }
```

## 6. 奖励公式

### 奖励组件

| 组件 | 公式 | 权重（默认） | 类型 |
|-----|------|-------------|------|
| 覆盖进度 | $r_{cov} = w_c \cdot \Delta c \cdot 10$ | 1.0 | 奖励 |
| 里程碑 | $r_{mile} = w_m \cdot n_{milestones}$ | 2.0 | 奖励 |
| 碰撞惩罚 | $r_{collision} = -w_{col}$ | 10.0 | 惩罚 |
| 完成奖励 | $r_{complete} = w_{comp}$ | 10.0 | 奖励 |

### 总奖励

$$r_{total} = r_{cov} + r_{mile} + r_{collision} + r_{complete}$$

### 覆盖进度奖励

$$r_{cov} = w_c \cdot (c_{current} - c_{last}) \cdot 10$$

其中 $c$ 为覆盖率（0-1）。

### 代码位置

```162:194:gym_ocean/envs/area_coverage/env.py
    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        reward = 0.0
        info = {}
        w = self._reward_weights

        current_coverage = state_dict.get('current_coverage', 0.0)
        
        delta_coverage = current_coverage - self._last_coverage
        r_coverage = w['coverage'] * delta_coverage * 10
        self._last_coverage = current_coverage
        reward += r_coverage
        info['r_coverage'] = r_coverage

        new_milestones = state_dict.get('new_milestones', [])
        if new_milestones:
            r_milestone = w['milestone'] * len(new_milestones)
            reward += r_milestone
            info['r_milestone'] = r_milestone

        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward += w['collision']
            info['r_collision'] = w['collision']

        if current_coverage >= self._target_coverage:
            reward += w['complete']
            info['r_complete'] = w['complete']

        info['total'] = reward
        return reward, info
```

## 7. 配置项

### 完整配置示例

```yaml
# config/area_coverage/default.yaml
task: area_coverage

# 覆盖区域
bounds: [0, 100, 0, 100]    # [x_min, x_max, y_min, y_max]
resolution: 5.0              # 网格分辨率（米）
sensor_radius: 10.0          # 传感器覆盖半径（米）

# 任务参数
target_coverage: 0.95
max_bounds_violation: 20.0
coverage_milestones: [0.25, 0.5, 0.75, 0.9, 0.95]

# 奖励权重
reward_weights:
  coverage: 1.0
  new_cell: 0.1
  revisit: 0.01
  milestone: 2.0
  collision: 10.0
  complete: 10.0

# 世界配置
world:
  obstacles: sparse
  ocean: calm
```

### 使用方式

```python
from gym_ocean.envs import AreaCoverageEnv

# 默认配置
env = AreaCoverageEnv()

# 自定义配置
env = AreaCoverageEnv(
    coverage_local_size=15,  # 更大的局部观测
    config={
        'bounds': [0, 200, 0, 200],  # 更大的区域
        'resolution': 10.0,          # 更粗的分辨率
        'target_coverage': 0.90,     # 更低的目标
    }
)
```

## 8. 关键机制

### 覆盖地图 (CoverageMap)

```python
@dataclass
class CoverageMapConfig:
    bounds: Tuple[float, float, float, float]  # [x_min, x_max, y_min, y_max]
    resolution: float = 5.0
    sensor_radius: float = 10.0

class CoverageMap:
    def __init__(self, config: CoverageMapConfig):
        self.config = config
        x_min, x_max, y_min, y_max = config.bounds
        self.nx = int((x_max - x_min) / config.resolution)
        self.ny = int((y_max - y_min) / config.resolution)
        self.coverage = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.obstacle_mask = np.zeros((self.nx, self.ny), dtype=bool)
    
    def update(self, position: np.ndarray):
        """根据位置更新覆盖状态"""
        # 标记传感器范围内的网格为已覆盖
        ...
    
    def get_coverage_rate(self) -> float:
        """计算覆盖率"""
        free_cells = ~self.obstacle_mask
        covered_free = np.sum(self.coverage[free_cells] > 0)
        total_free = np.sum(free_cells)
        return covered_free / total_free if total_free > 0 else 0.0
    
    def get_local_coverage_map(self, position, local_size=11) -> np.ndarray:
        """获取以当前位置为中心的局部覆盖地图"""
        ...
    
    def get_uncovered_direction(self, position) -> np.ndarray:
        """获取指向最近未覆盖区域的方向向量"""
        ...
```

**代码位置**：`gym_ocean/envs/area_coverage/coverage_map.py`

### 覆盖率计算

$$\text{coverage\_rate} = \frac{\sum_{i,j} \mathbf{1}[C_{ij} > 0 \land \neg O_{ij}]}{\sum_{i,j} \mathbf{1}[\neg O_{ij}]}$$

其中：
- $C_{ij}$ 为网格 $(i,j)$ 的覆盖状态
- $O_{ij}$ 为网格 $(i,j)$ 是否为障碍物

### 局部覆盖地图观测

以 AUV 当前位置为中心，提取 $n \times n$ 的局部覆盖地图：

```python
def get_local_coverage_map(self, position, local_size=11):
    # 计算中心网格索引
    cx = int((position[0] - x_min) / resolution)
    cy = int((position[1] - y_min) / resolution)
    
    # 提取局部区域
    half = local_size // 2
    local_map = np.zeros((local_size, local_size))
    
    for di in range(-half, half + 1):
        for dj in range(-half, half + 1):
            i, j = cx + di, cy + dj
            if 0 <= i < nx and 0 <= j < ny:
                local_map[di + half, dj + half] = coverage[i, j]
    
    return local_map
```

### 未覆盖方向计算

提供指向最近未覆盖区域的方向向量，帮助智能体决策：

```python
def get_uncovered_direction(self, position):
    # 找到所有未覆盖的网格
    uncovered = np.where((self.coverage == 0) & (~self.obstacle_mask))
    
    if len(uncovered[0]) == 0:
        return np.zeros(2)
    
    # 计算未覆盖网格的中心
    uncovered_positions = np.array([
        [x_min + (i + 0.5) * resolution, y_min + (j + 0.5) * resolution]
        for i, j in zip(uncovered[0], uncovered[1])
    ])
    
    # 找最近的未覆盖位置
    distances = np.linalg.norm(uncovered_positions - position[:2], axis=1)
    nearest_idx = np.argmin(distances)
    
    # 返回归一化方向
    direction = uncovered_positions[nearest_idx] - position[:2]
    return direction / (np.linalg.norm(direction) + 1e-8)
```

### 边界违规检测

```python
def _check_bounds_violation(self, position):
    x, y = position[0], position[1]
    x_min, x_max, y_min, y_max = self._bounds
    
    # 计算到边界的距离
    dx = max(x_min - x, 0, x - x_max)
    dy = max(y_min - y, 0, y - y_max)
    
    violation_distance = np.sqrt(dx**2 + dy**2)
    return violation_distance > self._max_bounds_violation
```

**代码位置**：

```196:201:gym_ocean/envs/area_coverage/env.py
    def _check_bounds_violation(self, position: np.ndarray) -> bool:
        x, y = position[0], position[1]
        x_min, x_max, y_min, y_max = self._bounds
        dx = max(x_min - x, 0, x - x_max)
        dy = max(y_min - y, 0, y - y_max)
        return np.sqrt(dx ** 2 + dy ** 2) > self._max_bounds_violation
```

## 9. 终止与截断判定

### 判定流程

```
每个 step 结束后
       ↓
更新覆盖地图，计算当前覆盖率
       ↓
┌──────────────────────────────────────┐
│  _is_terminated(state_dict)          │
│  检查覆盖率是否达到目标                 │
└──────────────────────────────────────┘
       ↓
┌──────────────────────────────────────┐
│  _is_truncated(state_dict)           │
│  检查是否碰撞或越界                    │
└──────────────────────────────────────┘
       ↓
返回 (obs, reward, terminated, truncated, info)
```

### 终止条件 (Terminated)

**定义**：任务成功完成，达到目标覆盖率。

| 条件 | 判定公式 | 说明 |
|-----|---------|------|
| 覆盖完成 | $c_{current} \geq c_{target}$ | 当前覆盖率达到目标 |

**覆盖率计算**：

$$c_{current} = \frac{\sum_{i,j} \mathbf{1}[C_{ij} > 0 \land \neg O_{ij}]}{\sum_{i,j} \mathbf{1}[\neg O_{ij}]}$$

其中：
- $C_{ij}$：网格 $(i,j)$ 的覆盖状态（0 或 1）
- $O_{ij}$：网格 $(i,j)$ 是否为障碍物
- $c_{target}$：`target_coverage`（默认 0.95 = 95%）

**成功判定**：

$$\text{coverage\_complete} = c_{current} \geq c_{target}$$

### 截断条件 (Truncated)

**定义**：任务异常中断，覆盖失败。

| 条件 | 判定公式 | 说明 |
|-----|---------|------|
| 障碍物碰撞 | `collided == True` | 与障碍物发生碰撞 |
| 海底碰撞 | `seafloor_collision == True` | 与海底地形碰撞 |
| 边界违规 | $d_{bounds} > d_{max}$ | 离开任务区域过远 |
| 步数超限 | `step_count >= max_steps` | 超过最大步数（基类） |
| 奖励过低 | `cumulative_reward < min_reward` | 累积奖励低于阈值（基类） |

**边界违规检测**：

$$d_{bounds} = \sqrt{d_x^2 + d_y^2}$$

其中：
- $d_x = \max(x_{min} - x, 0, x - x_{max})$
- $d_y = \max(y_{min} - y, 0, y - y_{max})$

$$\text{bounds\_violation} = d_{bounds} > d_{max}$$

其中 $d_{max}$ 为 `max_bounds_violation`（默认 20.0m）。

### 边界违规检测代码

```python
def _check_bounds_violation(self, position):
    x, y = position[0], position[1]
    x_min, x_max, y_min, y_max = self._bounds
    
    # 计算到边界的距离
    dx = max(x_min - x, 0, x - x_max)
    dy = max(y_min - y, 0, y - y_max)
    
    violation_distance = np.sqrt(dx**2 + dy**2)
    return violation_distance > self._max_bounds_violation
```

### 代码位置

```203:211:gym_ocean/envs/area_coverage/env.py
    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        return self.coverage_map.get_coverage_rate() >= self._target_coverage

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            return True
        if self._check_bounds_violation(self.vehicle.position):
            return True
        return self._check_base_truncation()
```

### 返回值说明

| 情况 | terminated | truncated | 含义 |
|-----|-----------|-----------|------|
| 覆盖完成 | True | False | 任务成功 |
| 碰撞 | False | True | 任务失败（碰撞） |
| 边界违规 | False | True | 任务失败（越界） |
| 步数超限 | False | True | 任务超时 |
| 进行中 | False | False | 任务继续 |

### 覆盖策略

常见的覆盖路径规划策略：

| 策略 | 描述 | 适用场景 |
|-----|------|---------|
| Lawn Mower | 来回扫描 | 规则区域 |
| Spiral | 螺旋形 | 圆形/方形区域 |
| Random Walk | 随机行走 | 探索性任务 |
| Frontier-based | 边界探索 | 未知环境 |

RL 智能体可以学习适应性的覆盖策略，根据局部观测和未覆盖方向动态调整。
