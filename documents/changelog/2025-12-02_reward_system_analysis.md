# 奖励系统架构分析

生成时间：2025-12-02

## 一、当前奖励系统架构

### 1.1 核心组件

当前奖励系统采用**组合式设计模式**，包含以下核心组件：

```
RewardComponent (抽象基类)
    ├── compute(state, action, next_state) -> float
    ├── reset() -> None
    └── get_info(next_state) -> Dict

RewardComposer (组合器)
    ├── add_component(component, weight)
    ├── compute(state, action, next_state) -> (reward, info)
    └── set_weight(name, weight)
```

### 1.2 奖励构建流程

#### 步骤1：初始化阶段（`AUVEnv.__init__`）

```python
# auv_env.py, line 183-202
def _initialize_rewards(self) -> None:
    # 1. 确定使用哪些奖励组件
    if self._rewards_spec is not None:
        reward_names = self._rewards_spec  # 用户指定
    else:
        # 使用任务类型的默认奖励
        reward_names = DEFAULT_REWARDS.get(self.task_name, ['tracking'])
    
    # 2. 合并权重（用户权重覆盖默认权重）
    weights = {**DEFAULT_REWARD_WEIGHTS, **self._reward_weights}
    
    # 3. 创建RewardComposer
    self.reward_composer = create_reward_composer(
        components=reward_names,
        weights=weights,
        configs=self._reward_configs
    )
```

#### 步骤2：创建组合器（`create_reward_composer`）

```python
# rewards/__init__.py, line 157-190
def create_reward_composer(components, weights, configs):
    composer = RewardComposer()
    
    for name in components:
        # 1. 从注册表获取组件类
        component = get_reward_component(name, config)
        
        # 2. 确定权重（优先级：用户指定 > 组件默认）
        weight = weights.get(name, component.default_weight)
        
        # 3. 添加到composer
        composer.add_component(component, weight)
    
    return composer
```

#### 步骤3：每步计算奖励（`AUVEnv.step`）

```python
# auv_env.py, line 434
# 1. 构建状态字典
state_dict = self._build_state_dict(progress, waypoint_info, collision_info)

# 2. 计算奖励
reward, reward_info = self.reward_composer.compute({}, action, state_dict)
```

#### 步骤4：组合器计算（`RewardComposer.compute`）

```python
# core/reward_component.py, line 218-271
def compute(self, state, action, next_state):
    total_reward = 0.0
    
    for component, weight in self.components:
        # 1. 计算原始奖励
        raw_reward = component.compute(state, action, next_state)
        
        # 2. 应用权重
        weighted_reward = weight * raw_reward
        
        # 3. 累加
        total_reward += weighted_reward
    
    return total_reward, info
```

---

## 二、可用奖励组件

### 2.1 跟踪奖励 (Tracking)

| 组件名 | 类名 | 默认权重 | 用途 |
|--------|------|----------|------|
| `tracking` | `TrackingReward` | 1.0 | 路径跟踪精度 |
| `position_tracking` | `PositionTrackingReward` | 1.0 | 位置保持（悬停） |
| `trajectory_tracking` | `TrajectoryTrackingReward` | 1.0 | 轨迹跟踪 |

### 2.2 避障奖励

| 组件名 | 类名 | 默认权重 | 用途 |
|--------|------|----------|------|
| `obstacle_avoidance` | `ObstacleAvoidanceReward` | 0.5 | 障碍物避让 |
| `seafloor_avoidance` | `SeafloorAvoidanceReward` | 0.3 | 海底地形避让 |

### 2.3 能量奖励

| 组件名 | 类名 | 默认权重 | 用途 |
|--------|------|----------|------|
| `energy` | `EnergyReward` | 0.1 | 能量消耗惩罚 |
| `energy_efficiency` | `EnergyEfficiencyReward` | 0.5 | 进度/能量比 |

### 2.4 平滑性奖励

| 组件名 | 类名 | 默认权重 | 用途 |
|--------|------|----------|------|
| `smoothness` | `SmoothnessReward` | 0.1 | 控制平滑性 |
| `action_penalty` | `ActionPenaltyReward` | 0.1 | 控制量惩罚 |
| `angular_velocity` | `AngularVelocityReward` | 0.1 | 角速度稳定性 |

### 2.5 安全奖励

| 组件名 | 类名 | 默认权重 | 用途 |
|--------|------|----------|------|
| `safety` | `SafetyReward` | 0.2 | 操作限制 |

---

## 三、默认配置

### 3.1 任务默认奖励

```python
# auv_env.py, line 37-42
DEFAULT_REWARDS = {
    'path_following': ['tracking', 'obstacle_avoidance', 'energy'],
    'hover': ['position_tracking', 'obstacle_avoidance', 'smoothness'],
    'trajectory_tracking': ['trajectory_tracking', 'obstacle_avoidance', 'energy'],
    'docking': ['position_tracking', 'obstacle_avoidance', 'smoothness'],
}
```

### 3.2 默认权重

```python
# auv_env.py, line 44-52
DEFAULT_REWARD_WEIGHTS = {
    'tracking': 1.0,
    'position_tracking': 1.0,
    'trajectory_tracking': 1.0,
    'obstacle_avoidance': 0.5,
    'energy': 0.1,
    'smoothness': 0.1,
    'safety': 0.2,
}
```

---

## 四、存在的问题

### 🔴 问题1：状态字典构建混乱

**位置**: `AUVEnv._build_state_dict` (line 549-596)

**问题描述**：
- 状态字典包含太多字段（15+个），不同任务需要不同字段
- 逻辑分散，难以维护
- 字段命名不统一（`cross_track_error` vs `position_error`）

**示例**：
```python
def _build_state_dict(self, progress, waypoint_info, collision_info):
    # 通用字段
    state_dict = {
        'position': ...,
        'velocity': ...,
        'collided': ...,
        # ... 10+ more fields
    }
    
    # 任务特定字段（分支逻辑）
    if self.task_name in ['path_following', ...]:
        state_dict.update({'progress': ..., 'cross_track_error': ...})
    elif self.task_name == 'hover':
        state_dict['target_position'] = ...
    elif self.task_name == 'trajectory_tracking':
        state_dict.update({'position_error': ..., 'velocity_error': ...})
    
    return state_dict
```

**影响**：
- 奖励组件不知道需要哪些字段
- 添加新任务需要修改核心代码
- 容易出现KeyError

---

### 🔴 问题2：权重管理混乱

**位置**: 
- `AUVEnv._initialize_rewards` (line 183-202)
- `DEFAULT_REWARD_WEIGHTS` (line 44-52)

**问题描述**：
1. **三层权重系统**：
   ```
   组件默认权重 (component.default_weight)
        ↓
   全局默认权重 (DEFAULT_REWARD_WEIGHTS)
        ↓
   用户指定权重 (reward_weights)
   ```
   优先级不清晰，容易产生意外

2. **权重冲突**：
   ```python
   # TrackingReward内部还有子权重
   class TrackingReward:
       def _setup(self):
           self.cross_track_weight = 1.0  # 内部权重1
           self.heading_weight = 0.5      # 内部权重2
           self.pitch_weight = 0.3        # 内部权重3
   ```
   最终奖励 = `外部权重 * (内部权重1 * error1 + 内部权重2 * error2 + ...)`

3. **默认权重不完整**：
   ```python
   DEFAULT_REWARD_WEIGHTS = {
       'tracking': 1.0,
       # 缺少 'action_penalty', 'angular_velocity' 等
   }
   ```

**影响**：
- 难以理解最终奖励的实际权重
- 调参困难
- 无法预测修改权重的效果

---

### 🔴 问题3：奖励组件间的耦合

**问题描述**：

1. **状态依赖不明确**：
   ```python
   # TrackingReward需要这些字段
   def compute(self, state, action, next_state):
       cross_track_error = next_state.get('cross_track_error', 0.0)
       heading_error = next_state.get('heading_error', 0.0)
       progress = next_state.get('progress', 0.0)
   ```
   没有接口或文档说明需要哪些字段

2. **隐式状态更新**：
   ```python
   # EnergyReward内部维护累积能量
   class EnergyReward:
       def compute(self, ...):
           self.cumulative_energy += energy_step
   ```
   多个组件可能跟踪相同的状态

3. **任务耦合**：
   ```python
   # auv_env.py, line 569
   if self.task_name in ['path_following', 'obstacle_avoidance', ...]:
       tracking = self.path_follower.get_normalized_errors()
   ```
   奖励构建依赖特定任务

---

### 🔴 问题4：默认配置不合理

**问题描述**：

1. **任务奖励组合不当**：
   ```python
   DEFAULT_REWARDS = {
       'path_following': ['tracking', 'obstacle_avoidance', 'energy'],
       # 问题：
       # - 缺少 'smoothness'（控制平滑性）
       # - 'energy' 权重太小（0.1），几乎无影响
   }
   ```

2. **权重比例失衡**：
   ```python
   DEFAULT_REWARD_WEIGHTS = {
       'tracking': 1.0,           # 主要奖励
       'obstacle_avoidance': 0.5, # 避障重要性只有50%？
       'energy': 0.1,             # 能量几乎被忽略
   }
   ```

3. **缺少归一化**：
   - 不同组件的奖励范围不同
   - `tracking`: [-2, +0.5]
   - `obstacle_avoidance`: [-10, 0]
   - `energy`: [-1, 0]
   - 相同权重下，实际贡献差异巨大

---

### 🟡 问题5：状态构建效率低

**位置**: `AUVEnv.step` → `_build_state_dict`

**问题描述**：
- 每步都计算所有可能的状态字段
- 即使某些字段不被使用
- 包含昂贵的计算（如 `path_follower.get_normalized_errors()`）

**示例**：
```python
def _build_state_dict(self, ...):
    # 总是计算，即使不使用
    if self.task_name in ['path_following', ...]:
        tracking = self.path_follower.get_normalized_errors()  # 昂贵
        state_dict.update({
            'cross_track_error': ...,
            'heading_error': ...,
            'pitch_error': ...,
        })
```

---

### 🟡 问题6：可扩展性差

**问题描述**：

1. **添加新奖励组件需要多处修改**：
   ```python
   # 1. 实现组件类
   class NewReward(RewardComponent): ...
   
   # 2. 注册到REWARD_COMPONENTS
   REWARD_COMPONENTS['new_reward'] = NewReward
   
   # 3. 添加默认权重
   DEFAULT_REWARD_WEIGHTS['new_reward'] = 0.5
   
   # 4. 可能需要修改_build_state_dict
   ```

2. **任务和奖励强耦合**：
   - 无法动态组合任意任务+奖励
   - 添加新任务需要修改DEFAULT_REWARDS

---

## 五、具体混乱点示例

### 示例1：权重叠加混乱

假设用户配置：
```python
env = AUVEnv(
    task='path_following',
    rewards=['tracking', 'obstacle_avoidance'],
    reward_weights={'tracking': 2.0}
)
```

实际计算：
```python
# Step 1: TrackingReward.compute()
reward = 0.0
reward -= 1.0 * (cte_norm ** 2)     # cross_track_weight=1.0
reward -= 0.5 * (he_norm ** 2)      # heading_weight=0.5
reward -= 0.3 * (pe_norm ** 2)      # pitch_weight=0.3
reward += 0.5 * progress_delta      # progress_weight=0.5
# raw_reward 范围：[-1.8, +inf]

# Step 2: RewardComposer应用外部权重
weighted_reward = 2.0 * raw_reward  # 外部权重=2.0
# 最终范围：[-3.6, +inf]
```

**问题**：
- 用户设置 `tracking: 2.0`，但不知道内部还有4个子权重
- 调整子权重需要深入组件配置
- 难以平衡不同误差项的重要性

---

### 示例2：状态字段不一致

不同奖励组件对"位置误差"的命名：

| 组件 | 字段名 | 含义 |
|------|--------|------|
| `TrackingReward` | `cross_track_error` | 横向偏差 |
| `PositionTrackingReward` | 直接计算 `position - target` | 3D距离 |
| `TrajectoryTrackingReward` | `position_error` | 3D距离 |

**问题**：
- 命名不统一
- 语义不同（横向 vs 总距离）
- 添加新组件时不知道用哪个字段

---

### 示例3：奖励范围不统一

| 组件 | 典型范围 | 是否有界 |
|------|----------|----------|
| `TrackingReward` | `[-1.8, +∞]` | 否（progress无上界） |
| `ObstacleAvoidanceReward` | `[-10, 0]` | 是 |
| `EnergyReward` | `[-1, 0]` | 是 |
| `SmoothnessReward` | `[-1, 0]` | 是 |

**影响**：
```python
# 相同权重，贡献差异巨大
total = 1.0 * tracking           # 可能 = -0.5
      + 0.5 * obstacle_avoidance # 可能 = -5.0  (主导!)
      + 0.1 * energy             # 可能 = -0.05
```

---

## 六、建议的改进方向

### 6.1 短期改进

1. **统一奖励范围**：
   - 所有组件输出标准化到 `[-1, 0]` 或 `[-1, +1]`
   - 添加 `normalize=True` 选项

2. **明确状态依赖**：
   - 每个组件文档说明需要的状态字段
   - 添加 `required_fields` 类属性
   - 运行时检查字段存在性

3. **简化权重系统**：
   - 移除组件内部权重，或作为固定比例
   - 只保留外部权重
   - 提供权重可视化工具

4. **重构默认配置**：
   - 重新设计任务奖励组合
   - 平衡权重比例
   - 添加更多预设配置

### 6.2 中期重构

1. **解耦状态构建**：
   ```python
   class StateBuilder:
       def build_common(self) -> Dict
       def build_tracking(self) -> Dict
       def build_hover(self) -> Dict
   ```

2. **奖励配置化**：
   ```yaml
   reward_config:
     components:
       - name: tracking
         weight: 1.0
         params:
           max_cross_track_error: 20.0
       - name: obstacle_avoidance
         weight: 0.5
   ```

3. **添加奖励预设**：
   ```python
   from gym_ocean.rewards import RewardPresets
   
   composer = RewardPresets.get('path_following_aggressive')
   composer = RewardPresets.get('energy_efficient')
   ```

### 6.3 长期架构

1. **基于任务的奖励自动组合**：
   ```python
   class Task:
       def get_required_rewards(self) -> List[str]
       def get_default_weights(self) -> Dict[str, float]
       def build_state_dict(self, env_state) -> Dict
   ```

2. **奖励组件接口标准化**：
   ```python
   class RewardComponent:
       required_state: List[str]  # 声明依赖
       output_range: Tuple[float, float]  # 声明范围
       
       def validate_state(self, state: Dict) -> None
       def normalize_output(self, raw_reward: float) -> float
   ```

3. **可视化和调试工具**：
   - 奖励分解图表
   - 权重影响分析
   - 超参数敏感度分析

---

## 七、总结

### 当前系统的优点
✅ 组合式设计，易于添加新组件  
✅ 支持动态权重调整  
✅ 清晰的抽象层次  

### 主要问题
❌ 状态字典构建混乱（15+字段，分支逻辑）  
❌ 三层权重系统，优先级不清晰  
❌ 奖励组件间隐式耦合  
❌ 默认配置不合理（权重失衡）  
❌ 奖励范围不统一，难以调参  
❌ 扩展性差，添加新组件需多处修改  

### 影响
- 🚫 用户难以理解和调整奖励
- 🚫 调试困难，不知道哪个组件贡献了什么
- 🚫 超参数调优耗时
- 🚫 训练结果不稳定

### 优先处理
1. **最高优先级**：统一奖励范围，添加归一化
2. **高优先级**：简化权重系统，移除多层嵌套
3. **中优先级**：重构状态字典构建
4. **低优先级**：添加可视化工具

---

## 附录：完整的奖励计算流程图

```
用户配置
    ├── task='path_following'
    ├── rewards=['tracking', 'obstacle_avoidance', 'energy']
    └── reward_weights={'tracking': 2.0}
         ↓
_initialize_rewards()
    ├── 确定组件列表：['tracking', 'obstacle_avoidance', 'energy']
    ├── 合并权重：{'tracking': 2.0, 'obstacle_avoidance': 0.5, 'energy': 0.1}
    └── create_reward_composer()
         ↓
每步step()
    ├── vehicle.step(action)
    ├── 更新导航、传感器、碰撞检测
    ├── _build_state_dict() → state_dict (15+ fields)
    └── reward_composer.compute(state, action, state_dict)
         ↓
RewardComposer.compute()
    ├── TrackingReward.compute()
    │    ├── 内部权重：cte=1.0, heading=0.5, pitch=0.3, progress=0.5
    │    ├── raw_reward = -cte² - 0.5*he² - 0.3*pe² + 0.5*Δprogress
    │    └── weighted = 2.0 * raw_reward
    │
    ├── ObstacleAvoidanceReward.compute()
    │    ├── raw_reward = -exp(-d/σ) * 10
    │    └── weighted = 0.5 * raw_reward
    │
    └── EnergyReward.compute()
         ├── raw_reward = -(energy/max_energy)²
         └── weighted = 0.1 * raw_reward
              ↓
total_reward = sum(weighted_rewards)
```


