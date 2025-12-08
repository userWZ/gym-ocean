# DataCollectionEnv - 数据采集环境

## 1. 任务定义

**目标**：控制 AUV 前往分布在海底的传感器节点，收集数据。

**成功条件**：完成指定次数的数据收集。

**失败条件**：
- 与障碍物碰撞
- 与海底碰撞
- 离开任务边界

**特点**：
- 传感器节点持续产生数据（泊松过程）
- 节点有缓冲区容量限制，可能溢出
- 基于优先级选择目标节点

**代码位置**：`gym_ocean/envs/data_collection/env.py`

```python
class DataCollectionEnv(BaseAUVEnv):
    """
    数据采集任务环境（单 AUV）。

    Objective: Navigate to sensor nodes and collect data.
    Success: Collect data from target node.
    Failure: Collision, boundary violation, or timeout.
    """
    task_name = 'data_collection'
```

## 2. 任务初始化

### 初始化流程

1. 调用基类 `BaseAUVEnv.__init__()`
2. 从 `self.config` 读取环境边界和传感器参数
3. 加载奖励权重
4. 初始化运行时状态

### 任务参数

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `border_x` | 200.0 | X 方向边界（米） |
| `border_y` | 200.0 | Y 方向边界（米） |
| `border_z` | 100.0 | Z 方向边界（米） |
| `safe_dist` | 10.0 | 安全距离（米） |
| `n_nodes` | 10 | 传感器节点数量 |
| `lambda_options` | [4, 6, 9, 12] | 数据到达率选项（泊松参数） |
| `buffer_capacity` | 5000.0 | 节点缓冲区容量 |
| `collection_radius` | 15.0 | 数据收集半径（米） |
| `max_collections` | 5 | 目标收集次数 |

### 代码位置

```151:187:gym_ocean/envs/data_collection/env.py
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # 环境边界
        self._border_x = self.config.get('border_x', 200.0)
        self._border_y = self.config.get('border_y', 200.0)
        self._border_z = self.config.get('border_z', 100.0)
        self._border = np.array([self._border_x, self._border_y, self._border_z])

        # 安全距离
        self._safe_dist = self.config.get('safe_dist', 10.0)

        # 传感器节点配置
        self._n_nodes = self.config.get('n_nodes', 10)
        self._lambda_options = self.config.get('lambda_options', [4, 6, 9, 12])
        self._buffer_capacity = self.config.get('buffer_capacity', 5000.0)
        self._collection_radius = self.config.get('collection_radius', 15.0)

        # 通信参数
        self._freq_khz = self.config.get('frequency_khz', 20.0)
        self._bandwidth = self.config.get('bandwidth', 1.0)
        self._transmit_power = self.config.get('transmit_power', 9e-2)

        # 任务参数
        self._max_collections = self.config.get('max_collections', 5)
        self._target_selection_lambda = self.config.get('target_selection_lambda', 0.05)

        # 奖励权重
        self._reward_weights = self._load_reward_weights()

        # 运行时状态
        self._sensor_nodes: List[SensorNode] = []
        self._target_node_idx: int = 0
        self._collection_count: int = 0
        self._overflow_count: int = 0
        self._current_velocity_h: np.ndarray = np.zeros(2)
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

数据采集任务包含丰富的任务特定观测：

| 组件 | 维度 | 说明 |
|-----|------|------|
| 基础观测 | ~17 | 位置、速度、姿态、跟踪误差 |
| **目标相对位置** | 3 | 到目标节点的归一化相对位置 |
| **AUV 位置** | 3 | 归一化 AUV 位置 |
| **海流速度** | 2 | 水平海流速度 |
| **地形距离** | 1 | 到海底的归一化距离 |
| **航向角** | 1 | 归一化航向角 |
| **任务进度** | 2 | 收集进度 + 溢出比例 |

任务特定观测维度 = 12

### 任务观测生成

```python
def _get_task_observation(self) -> np.ndarray:
    obs = []
    
    # 1. 到目标节点的相对位置（归一化）
    rel_pos = (target_position - position) / border
    obs.extend(rel_pos.tolist())  # 3
    
    # 2. AUV 位置（归一化）
    norm_pos = position / border
    obs.extend(norm_pos.tolist())  # 3
    
    # 3. 海流速度
    obs.extend(current_velocity_h.tolist())  # 2
    
    # 4. 地形距离（归一化）
    terrain_dist = (position[2] - terrain_z) / border_z
    obs.append(terrain_dist)  # 1
    
    # 5. 航向角（归一化）
    obs.append(yaw / np.pi)  # 1
    
    # 6. 任务进度
    collection_progress = collection_count / max_collections
    overflow_ratio = overflow_count / n_nodes
    obs.extend([collection_progress, overflow_ratio])  # 2
    
    return np.array(obs, dtype=np.float32)
```

### 代码位置

```374:410:gym_ocean/envs/data_collection/env.py
    def _get_task_observation(self) -> Optional[np.ndarray]:
        """获取任务特定观测。"""
        position = self.vehicle.position
        target_node = self._sensor_nodes[self._target_node_idx]
        target_position = target_node.position

        obs = []

        # 1. 到目标节点的相对位置（归一化）: 3
        rel_pos = (target_position - position) / self._border
        obs.extend(rel_pos.tolist())

        # 2. AUV 位置（归一化）: 3
        norm_pos = position / self._border
        obs.extend(norm_pos.tolist())

        # 3. 海流速度: 2
        obs.extend(self._current_velocity_h.tolist())

        # 4. 地形距离（归一化）: 1
        if self.terrain is not None:
            terrain_z = self.terrain.get_seafloor_z(position[0], position[1])
            terrain_dist = (position[2] - terrain_z) / self._border_z
        else:
            terrain_dist = 1.0
        obs.append(terrain_dist)

        # 5. 航向角（归一化）: 1
        yaw = self.vehicle.attitude[2]
        obs.append(yaw / np.pi)

        # 6. 任务进度: 2
        collection_progress = self._collection_count / self._max_collections
        overflow_ratio = self._overflow_count / self._n_nodes
        obs.extend([collection_progress, overflow_ratio])

        return np.array(obs, dtype=np.float32)
```

## 5. Step 执行逻辑

### 任务步进 (_task_step)

```python
def _task_step(self, state_dict):
    # 1. 更新所有传感器节点的数据缓冲
    overflow_this_step = 0
    for node in sensor_nodes:
        node.update()  # 泊松到达
        if node.overflowed:
            overflow_this_step += 1
    
    # 2. 获取目标节点信息
    target_node = sensor_nodes[target_node_idx]
    distance_to_target = ||position - target_position||
    
    # 3. 检查是否到达目标节点
    if distance_to_target < collection_radius:
        data_collected = target_node.collect_data()
        data_rate = calc_data_rate(distance_to_target)
        collection_count += 1
        
        # 选择新目标
        target_node_idx = select_target_node(exclude_idx=target_node_idx)
    
    # 4. 计算进度
    progress = collection_count / max_collections
    
    return progress, {
        'target_node': target_node_idx,
        'distance_to_target': distance_to_target,
        'collected': collected,
        'collection_count': collection_count,
        'overflow_count': overflow_count,
    }
```

### 传感器节点模型

```python
class SensorNode:
    def __init__(self, position, lambda_rate, buffer_capacity):
        self.position = position
        self.lambda_rate = lambda_rate
        self.buffer_capacity = buffer_capacity
        self.buffer_size = random.uniform(0, capacity * 0.2)
        self.overflowed = False
    
    def update(self):
        """泊松数据到达"""
        new_data = np.random.poisson(self.lambda_rate)
        self.buffer_size += new_data
        
        if self.buffer_size >= self.buffer_capacity:
            self.buffer_size = self.buffer_capacity
            self.overflowed = True
    
    def collect_data(self):
        """收集数据（清空缓冲区）"""
        collected = self.buffer_size
        self.buffer_size = 0
        self.overflowed = False
        return collected
    
    @property
    def priority(self):
        """节点优先级"""
        return self.lambda_rate * self.buffer_ratio
```

### 目标节点选择

基于优先级和距离的加权选择：

$$\text{score}_i = \lambda_i \cdot \frac{B_i}{B_{max}} - \alpha \cdot d_i$$

其中：
- $\lambda_i$：节点 $i$ 的数据到达率
- $B_i$：当前缓冲区数据量
- $d_i$：到节点 $i$ 的距离
- $\alpha$：距离权重

选择得分最高的节点作为目标。

### 代码位置

```275:296:gym_ocean/envs/data_collection/env.py
    def _select_target_node(self, exclude_idx: Optional[int] = None) -> int:
        """
        选择目标传感器节点。

        基于优先级（数据量 * 到达率）和距离加权选择。
        """
        position = self.vehicle.position
        scores = []

        for i, node in enumerate(self._sensor_nodes):
            if exclude_idx is not None and i == exclude_idx:
                scores.append(-np.inf)
                continue

            # 距离
            dist = np.linalg.norm(node.position - position)

            # 优先级分数：数据量 * 到达率 - 距离权重
            score = node.priority - self._target_selection_lambda * dist
            scores.append(score)

        return int(np.argmax(scores))
```

## 6. 奖励公式

### 奖励组件

| 组件 | 公式 | 权重（默认） | 类型 |
|-----|------|-------------|------|
| 距离惩罚 | $r_{dist} = -w_d \cdot \frac{d}{\|\mathbf{border}\|}$ | 40.0 | 惩罚 |
| 数据收集 | $r_{collect} = w_c$ | 40.0 | 奖励 |
| 碰撞惩罚 | $r_{collision} = -w_{col}$ | 10.0 | 惩罚 |
| 边界惩罚 | $r_{boundary} = -w_b \cdot p_{boundary}$ | 6.0 | 惩罚 |
| 地形惩罚 | $r_{terrain} = -w_t \cdot p_{terrain}$ | 12.0 | 惩罚 |
| 能耗惩罚 | $r_{energy} = -w_e \cdot E_{step}$ | 0.1 | 惩罚 |
| 溢出惩罚 | $r_{overflow} = -w_o \cdot \frac{n_{overflow}}{n_{nodes}}$ | 5.0 | 惩罚 |

### 总奖励

$$r_{total} = r_{dist} + r_{collect} + r_{collision} + r_{boundary} + r_{terrain} + r_{energy} + r_{overflow}$$

### 边界惩罚计算

```python
def _calc_boundary_penalty(self, position):
    penalty = 0.0
    threshold = 1.5 * safe_dist
    
    # X 边界
    x_dist = min(position[0], border_x - position[0])
    if x_dist < threshold:
        penalty += (threshold - x_dist) / threshold
    
    # Y 边界
    y_dist = min(position[1], border_y - position[1])
    if y_dist < threshold:
        penalty += (threshold - y_dist) / threshold
    
    return penalty
```

### 地形惩罚计算

```python
def _calc_terrain_penalty(self, position):
    if terrain is None:
        return 0.0
    
    terrain_z = terrain.get_seafloor_z(position[0], position[1])
    terrain_dist = position[2] - terrain_z
    
    if terrain_dist < safe_dist:
        return max(0, (safe_dist - terrain_dist) / safe_dist)
    return 0.0
```

### 代码位置

```412:467:gym_ocean/envs/data_collection/env.py
    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """计算数据采集奖励。"""
        reward = 0.0
        info = {}

        # 1. 到目标距离惩罚（归一化）
        distance = state_dict.get('distance_to_target', 0.0)
        norm_distance = distance / np.linalg.norm(self._border)
        r_distance = self._w_distance * norm_distance
        reward += r_distance
        info['r_distance'] = r_distance

        # 2. 数据收集奖励
        if state_dict.get('collected', False):
            reward += self._w_collection
            info['r_collection'] = self._w_collection

        # 3. 碰撞惩罚
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward += self._w_collision
            info['r_collision'] = self._w_collision

        # 4. 边界惩罚
        position = state_dict.get('position', np.zeros(3))
        boundary_penalty = self._calc_boundary_penalty(position)
        if boundary_penalty > 0:
            r_boundary = self._w_boundary * boundary_penalty
            reward += r_boundary
            info['r_boundary'] = r_boundary

        # 5. 地形距离惩罚
        terrain_penalty = self._calc_terrain_penalty(position)
        if terrain_penalty > 0:
            r_terrain = self._w_terrain * terrain_penalty
            reward += r_terrain
            info['r_terrain'] = r_terrain

        # 6. 能耗惩罚
        energy = state_dict.get('energy_step', 0.0)
        r_energy = self._w_energy * energy
        reward += r_energy
        info['r_energy'] = r_energy

        # 7. 数据溢出惩罚
        overflow_count = state_dict.get('overflow_count', 0)
        if overflow_count > 0:
            r_overflow = self._w_overflow * (overflow_count / self._n_nodes)
            reward += r_overflow
            info['r_overflow'] = r_overflow

        info['total'] = reward
        return reward, info
```

## 7. 配置项

### 完整配置示例

```yaml
# config/data_collection/default.yaml
task: data_collection

# 环境边界
border_x: 200.0
border_y: 200.0
border_z: 100.0
safe_dist: 10.0

# 传感器节点配置
n_nodes: 10
lambda_options: [4, 6, 9, 12]
buffer_capacity: 5000.0
collection_radius: 15.0

# 通信参数
frequency_khz: 20.0
bandwidth: 1.0
transmit_power: 0.09

# 任务参数
max_collections: 5
target_selection_lambda: 0.05

# 奖励权重
reward_weights:
  distance: 40.0
  collection: 40.0
  collision: 10.0
  boundary: 6.0
  terrain: 12.0
  energy: 0.1
  overflow: 5.0

# 世界配置
world:
  obstacles: none
  ocean: calm
```

### 使用方式

```python
from gym_ocean.envs import DataCollectionEnv

# 默认配置
env = DataCollectionEnv()

# 自定义配置
env = DataCollectionEnv(config={
    'n_nodes': 20,              # 更多节点
    'max_collections': 10,      # 更多收集目标
    'collection_radius': 10.0,  # 更小的收集半径
})
```

## 8. 关键机制

### 传感器节点类

```python
class SensorNode:
    """传感器节点，模拟数据缓冲和收集。"""

    def __init__(self, position, lambda_rate, buffer_capacity):
        self.position = np.asarray(position, dtype=np.float64)
        self.lambda_rate = lambda_rate
        self.buffer_capacity = buffer_capacity
        self.buffer_size = np.random.uniform(0, buffer_capacity * 0.2)
        self.overflowed = False

    def update(self) -> float:
        """更新数据缓冲（泊松到达）。"""
        new_data = np.random.poisson(self.lambda_rate)
        self.buffer_size += new_data
        if self.buffer_size >= self.buffer_capacity:
            self.buffer_size = self.buffer_capacity
            self.overflowed = True
        return new_data

    def collect_data(self) -> float:
        """收集数据（清空缓冲区）。"""
        collected = self.buffer_size
        self.buffer_size = 0.0
        self.overflowed = False
        return collected

    @property
    def buffer_ratio(self) -> float:
        return self.buffer_size / self.buffer_capacity

    @property
    def priority(self) -> float:
        return self.lambda_rate * self.buffer_ratio
```

**代码位置**：

```44:109:gym_ocean/envs/data_collection/env.py
class SensorNode:
    """传感器节点，模拟数据缓冲和收集。"""

    def __init__(
        self,
        position: np.ndarray,
        lambda_rate: float,
        buffer_capacity: float = 5000.0,
    ):
        self.position = np.asarray(position, dtype=np.float64)
        self.lambda_rate = lambda_rate
        self.buffer_capacity = buffer_capacity
        self.buffer_size = np.random.uniform(0, buffer_capacity * 0.2)
        self.overflowed = False

    def update(self) -> float:
        new_data = np.random.poisson(self.lambda_rate)
        self.buffer_size += new_data
        if self.buffer_size >= self.buffer_capacity:
            self.buffer_size = self.buffer_capacity
            self.overflowed = True
        return new_data

    def collect_data(self) -> float:
        collected = self.buffer_size
        self.buffer_size = 0.0
        self.overflowed = False
        return collected

    @property
    def buffer_ratio(self) -> float:
        return self.buffer_size / self.buffer_capacity

    @property
    def priority(self) -> float:
        return self.lambda_rate * self.buffer_ratio
```

### 声学通信数据速率

基于声学通信模型计算数据传输速率：

```python
def _calc_data_rate(self, distance: float) -> float:
    f = self._freq_khz
    b = self._bandwidth
    d = max(distance, 0.1)

    # 噪声级计算
    f1 = f - b / 2
    lg_nt = 17 - 30 * log10(f1)
    lg_ns = 40 + 26 * log10(f1) - 60 * log10(f + 0.03)
    lg_nw = 50 + 20 * log10(f1) - 40 * log10(f + 0.4)
    lg_nth = -15 + 20 * log10(f1)

    nl = 10 * log10(1000 * b * (10^(lg_nt/10) + 10^(lg_ns/10) + 10^(lg_nw/10) + 10^(lg_nth/10)))

    # 传输损耗
    alpha = (0.11 * f1^2 / (1 + f1^2) + 44 * f1^2 / (4100 + f1^2) + 2.75e-4 * f1^2 + 0.003)
    tl = 15 * log10(d) + alpha * 0.001 * d

    # 信号级
    sl = 10 * log10(transmit_power) + 170.77

    # 数据速率
    rate = 0.001 * b * log2(1 + 10^((sl - tl - nl) / 10))
    return max(rate, 0.0)
```

**代码位置**：

```501:534:gym_ocean/envs/data_collection/env.py
    def _calc_data_rate(self, distance: float) -> float:
        """
        计算数据传输速率。

        基于声学通信模型。
        """
        f = self._freq_khz
        b = self._bandwidth
        d = max(distance, 0.1)

        f1 = f - b / 2
        lg_nt = 17 - 30 * math.log10(f1)
        lg_ns = 40 + 26 * math.log10(f1) - 60 * math.log10(f + 0.03)
        lg_nw = 50 + 20 * math.log10(f1) - 40 * math.log10(f + 0.4)
        lg_nth = -15 + 20 * math.log10(f1)

        nl = 10 * math.log10(
            1000 * b * (10 ** (lg_nt / 10) + 10 ** (lg_ns / 10) +
                        10 ** (lg_nw / 10) + 10 ** (lg_nth / 10))
        )

        alpha = (0.11 * (f1 ** 2) / (1 + f1 ** 2) +
                 44 * (f1 ** 2) / (4100 + f1 ** 2) +
                 2.75e-4 * (f1 ** 2) + 0.003)
        tl = 15 * math.log10(d) + alpha * 0.001 * d

        sl = 10 * math.log10(self._transmit_power) + 170.77

        rate = 0.001 * b * math.log(1 + 10 ** ((sl - tl - nl) / 10), 2)
        return max(rate, 0.0)
```

### AUV 初始位置重置

```python
def _reset_vehicle_position(self):
    # 随机位置（避开边界）
    x = np.random.uniform(safe_dist * 2, border_x - safe_dist * 2)
    y = np.random.uniform(safe_dist * 2, border_y - safe_dist * 2)

    # z 坐标：基于地形
    if terrain is not None:
        terrain_z = terrain.get_seafloor_z(x, y)
        z = terrain_z + np.random.uniform(10, 30)
    else:
        z = -np.random.uniform(15, border_z * 0.5)

    # 设置初始状态
    initial_state = np.zeros(12)
    initial_state[0:3] = [x, y, z]
    self.vehicle.reset(initial_state)
```

## 9. 终止与截断判定

### 判定流程

```
每个 step 结束后
       ↓
更新传感器节点，检查数据收集
       ↓
┌──────────────────────────────────────┐
│  _is_terminated(state_dict)          │
│  检查收集次数是否达到目标               │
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

**定义**：任务成功完成，完成指定次数的数据收集。

| 条件 | 判定公式 | 说明 |
|-----|---------|------|
| 收集完成 | $n_{collect} \geq n_{max}$ | 收集次数达到目标 |

**成功判定**：

$$\text{collection\_complete} = n_{collect} \geq n_{max}$$

其中：
- $n_{collect}$：`collection_count`，当前收集次数
- $n_{max}$：`max_collections`（默认 5 次）

**数据收集触发条件**：

$$\text{collect} = \|\mathbf{p}_{auv} - \mathbf{p}_{node}\| < r_{collect}$$

其中 $r_{collect}$ 为 `collection_radius`（默认 15.0m）。

### 截断条件 (Truncated)

**定义**：任务异常中断，收集失败。

| 条件 | 判定公式 | 说明 |
|-----|---------|------|
| 障碍物碰撞 | `collided == True` | 与障碍物发生碰撞 |
| 海底碰撞 | `seafloor_collision == True` | 与海底地形碰撞 |
| X 越界 | $x < 0$ 或 $x > border_x$ | X 方向出界 |
| Y 越界 | $y < 0$ 或 $y > border_y$ | Y 方向出界 |
| 步数超限 | `step_count >= max_steps` | 超过最大步数（基类） |
| 奖励过低 | `cumulative_reward < min_reward` | 累积奖励低于阈值（基类） |

**越界检测**：

$$\text{out\_of\_bounds} = (x < 0) \lor (x > border_x) \lor (y < 0) \lor (y > border_y)$$

```python
def _is_out_of_bounds(self, position):
    if position[0] < 0 or position[0] > self._border_x:
        return True
    if position[1] < 0 or position[1] > self._border_y:
        return True
    return False
```

**注意**：与 AreaCoverage 不同，DataCollection 使用硬边界，任何越界立即截断。

### 代码位置

```536:562:gym_ocean/envs/data_collection/env.py
    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """成功终止：完成所有数据收集。"""
        return self._collection_count >= self._max_collections

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """截断：碰撞、越界或超时。"""
        if state_dict.get('collided', False):
            return True
        if state_dict.get('seafloor_collision', False):
            return True

        position = state_dict.get('position', np.zeros(3))
        if self._is_out_of_bounds(position):
            return True

        return self._check_base_truncation()

    def _is_out_of_bounds(self, position: np.ndarray) -> bool:
        """检查是否越界。"""
        if position[0] < 0 or position[0] > self._border_x:
            return True
        if position[1] < 0 or position[1] > self._border_y:
            return True
        return False
```

### 返回值说明

| 情况 | terminated | truncated | 含义 |
|-----|-----------|-----------|------|
| 收集完成 | True | False | 任务成功 |
| 碰撞 | False | True | 任务失败（碰撞） |
| 越界 | False | True | 任务失败（越界） |
| 步数超限 | False | True | 任务超时 |
| 进行中 | False | False | 任务继续 |

### 隐含的失败情况

除了显式的截断条件，还有一些隐含的失败情况：

| 情况 | 影响 | 说明 |
|-----|------|------|
| 节点数据溢出 | 奖励惩罚 | 未及时收集导致数据丢失 |
| 多节点同时溢出 | 累积惩罚 | 任务效率低下 |
| 长时间未收集 | 步数耗尽 | 可能导致超时截断 |

这些情况不会直接导致截断，但会通过奖励惩罚引导智能体学习更优策略。

### 辅助查询方法

```python
def get_sensor_nodes_info(self) -> List[Dict[str, Any]]:
    """获取所有传感器节点信息（用于可视化）。"""
    return [
        {
            'position': node.position.tolist(),
            'buffer_ratio': node.buffer_ratio,
            'lambda_rate': node.lambda_rate,
            'overflowed': node.overflowed,
        }
        for node in self._sensor_nodes
    ]

def get_target_node_info(self) -> Dict[str, Any]:
    """获取当前目标节点信息。"""
    node = self._sensor_nodes[self._target_node_idx]
    return {
        'index': self._target_node_idx,
        'position': node.position.tolist(),
        'buffer_ratio': node.buffer_ratio,
        'lambda_rate': node.lambda_rate,
    }
```

**代码位置**：

```564:584:gym_ocean/envs/data_collection/env.py
    def get_sensor_nodes_info(self) -> List[Dict[str, Any]]:
        """获取所有传感器节点信息（用于可视化）。"""
        return [
            {
                'position': node.position.tolist(),
                'buffer_ratio': node.buffer_ratio,
                'lambda_rate': node.lambda_rate,
                'overflowed': node.overflowed,
            }
            for node in self._sensor_nodes
        ]

    def get_target_node_info(self) -> Dict[str, Any]:
        """获取当前目标节点信息。"""
        node = self._sensor_nodes[self._target_node_idx]
        return {
            'index': self._target_node_idx,
            'position': node.position.tolist(),
            'buffer_ratio': node.buffer_ratio,
            'lambda_rate': node.lambda_rate,
        }
```
