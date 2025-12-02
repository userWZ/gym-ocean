# 奖励函数公式设计：业界最佳实践与当前实现对比

生成时间：2025-12-02

## 目录
1. [业界最佳实践原则](#一业界最佳实践原则)
2. [常见奖励公式模式](#二常见奖励公式模式)
3. [当前实现的具体问题](#三当前实现的具体问题)
4. [具体改进建议](#四具体改进建议)
5. [参考实现对比](#五参考实现对比)

---

## 一、业界最佳实践原则

### 1.1 核心原则（总结自学术界和工业界）

#### ✅ 1. **奖励归一化** (Reward Normalization)
- **原则**：所有奖励组件应输出到相同的范围（通常 `[-1, 0]` 或 `[-1, 1]`）
- **原因**：避免某些组件主导学习过程
- **实现**：
  ```python
  # 好的实现
  normalized_error = min(error / max_error, 1.0)
  reward = -normalized_error ** 2  # 范围: [-1, 0]
  
  # 不好的实现
  reward = -error ** 2  # 范围: [-inf, 0]，无界
  ```

#### ✅ 2. **清晰的奖励信号** (Clear Reward Signal)
- **原则**：奖励应明确反映目标，避免歧义
- **反模式**：奖励 = f(太多变量)
- **最佳实践**：
  ```python
  # 每个组件只关注一个目标
  class TrackingReward:
      # 目标：最小化路径偏差
      reward = -cross_track_error
  
  class EnergyReward:
      # 目标：最小化能量消耗
      reward = -energy_consumed
  ```

#### ✅ 3. **稀疏 vs 密集奖励的平衡** (Sparse vs Dense Rewards)
- **稀疏奖励**：只在目标达成时给奖励（如到达目标点 +1）
  - 优点：清晰，不易误导
  - 缺点：难以学习（探索困难）
  
- **密集奖励**：每步都给反馈（如距离越近奖励越高）
  - 优点：学习快
  - 缺点：容易引入偏差、对噪声敏感
  
- **最佳实践**：**Dense2Sparse** 策略
  ```python
  # 初期：密集奖励（引导学习）
  reward = -distance_to_goal
  
  # 后期：稀疏奖励（鲁棒性）
  reward = 1.0 if reached_goal else -0.01
  ```

#### ✅ 4. **奖励塑形** (Reward Shaping)
- **定义**：添加额外的引导信号，不改变最优策略
- **理论基础**：势能奖励 (Potential-Based Reward Shaping)
  ```python
  # 原始奖励
  R(s, a, s') = R_task(s')
  
  # 塑形奖励
  R_shaped(s, a, s') = R_task(s') + γ*Φ(s') - Φ(s)
  # 其中 Φ(s) 是势能函数（如距离目标的距离）
  ```
- **关键**：保证 γ*Φ(s') - Φ(s) 不改变最优策略

#### ✅ 5. **避免奖励黑客** (Avoid Reward Hacking)
- **定义**：智能体找到获取高奖励但不符合真实目标的方法
- **案例**：
  ```python
  # 不好：只奖励速度
  reward = velocity  # → 智能体可能原地打转获得速度
  
  # 更好：奖励朝向目标的速度
  reward = velocity_towards_goal
  ```

#### ✅ 6. **尺度一致性** (Scale Consistency)
- **原则**：确保不同误差项在相同尺度上
- **实现**：
  ```python
  # 不好：不同误差项量级差异大
  reward = -position_error - 0.01 * angle_error
  #         ^^^^ 10米            ^^^^ 3.14弧度
  
  # 更好：归一化到相同尺度
  reward = -(position_error / max_pos) - (angle_error / π)
  ```

---

## 二、常见奖励公式模式

### 2.1 路径跟踪 (Path Following)

#### 📚 学术界常用公式

**公式 A：加权误差组合**
```python
# 来源: "Deep RL for AUV Path Following" (多篇论文)
r_tracking = -w1 * (e_cross / L)^2 - w2 * (e_head / π)^2 - w3 * (e_pitch / π)^2 + w4 * progress

# 参数解释:
# e_cross: 横向偏差 (cross-track error)
# e_head: 航向误差 (heading error)  
# e_pitch: 俯仰误差 (pitch error)
# progress: 路径进度增量
# L: 特征长度（路径总长或参考距离）
```

**公式 B：指数衰减**
```python
# 来源: Robotics领域常用
r_tracking = exp(-α * e_cross^2) - 1  # 范围: [-1, 0]
# α: 衰减系数，控制误差敏感度
```

**公式 C：分段线性**
```python
# 来源: 实际应用中常用
if e_cross < e_good:
    r = 0  # 误差可接受，不惩罚
elif e_cross < e_bad:
    r = -(e_cross - e_good) / (e_bad - e_good)  # 线性惩罚
else:
    r = -1  # 最大惩罚
```

#### 🏭 工业界实践

**OpenAI / DeepMind 风格**：
```python
# 特点：简单、鲁棒、易于调试
r_tracking = progress_reward + alignment_reward + proximity_reward

progress_reward = Δs / dt  # 单位时间进度
alignment_reward = -|heading_error| / π  # [-1, 0]
proximity_reward = -min(cross_track_error / max_cte, 1.0)
```

**特斯拉 Autopilot 风格**（推测）：
```python
# 强调安全和舒适
r = r_progress - λ_safety * r_deviation - λ_comfort * r_jerk

r_progress = velocity * cos(heading_error)  # 有效前进速度
r_deviation = max(0, cross_track_error - tolerance)^2
r_jerk = ||action - prev_action||^2
```

---

### 2.2 避障 (Obstacle Avoidance)

#### 📚 常见公式

**公式 A：反平方定律** (类似物理排斥力)
```python
# 来源: Artificial Potential Field (APF)
r_obstacle = -K / (distance + ε)^2  # ε防止除零

# 优点: 平滑，远离时惩罚快速衰减
# 缺点: 无上界，可能主导其他奖励
```

**公式 B：指数衰减** ⭐ 推荐
```python
r_obstacle = -A * exp(-distance / σ)

# 参数:
# A: 最大惩罚 (distance=0时)
# σ: 衰减长度（安全距离）
# 范围: [-A, 0]
```

**公式 C：分段函数** ⭐ 推荐（实用）
```python
if distance < d_collision:
    r = -100  # 碰撞，大惩罚
elif distance < d_critical:
    r = -10 * (1 - distance / d_critical)  # 临界区
elif distance < d_safe:
    r = -1 * (1 - distance / d_safe)  # 安全区
else:
    r = 0  # 远离，不惩罚
```

#### 🔥 当前实现问题

```python
# gym_ocean/rewards/obstacle_avoidance.py, line 73-74
ratio = (self.critical_distance - distance) / (...)
penalty = self.max_penalty * (0.5 + 0.5 * ratio)
```

**问题**：
1. 公式复杂，难以理解 `0.5 + 0.5 * ratio` 的物理意义
2. `max_penalty=10.0` 太大，可能主导其他奖励
3. 三段分段逻辑可读性差

---

### 2.3 能量效率 (Energy Efficiency)

#### 📚 常见方法

**方法 A：直接惩罚能耗**
```python
r_energy = -power_consumption / max_power  # [-1, 0]
```

**方法 B：效率奖励** ⭐ 推荐
```python
# 奖励进度/能耗比
efficiency = progress_made / (energy_used + ε)
r_efficiency = tanh(efficiency / ref_efficiency)  # [-1, 1]
```

**方法 C：能量约束** (Safe RL)
```python
# 作为成本而非奖励
cost_energy = max(0, cumulative_energy - budget) / budget
```

#### 🔥 当前实现问题

```python
# gym_ocean/rewards/energy.py, line 74-81
if self.mode == 'power':
    normalized_power = min(energy_step / (self.max_power * 0.1), 1.0)
    return -normalized_power ** 2
```

**问题**：
1. `self.max_power * 0.1` 这个 0.1 是什么？不清楚
2. `mode` 参数切换逻辑，但用户不知道该选哪个
3. 累积能量模式下 `normalized_energy ** 2` 可能过早饱和

---

### 2.4 控制平滑性 (Smoothness)

#### 📚 常见公式

**方法 A：动作变化率**
```python
r_smooth = -||a_t - a_{t-1}||^2 / max_change^2  # [-1, 0]
```

**方法 B：Jerk（加加速度）**
```python
jerk = (a_t - 2*a_{t-1} + a_{t-2}) / dt^2
r_smooth = -||jerk||^2 / max_jerk^2
```

**方法 C：混合** ⭐ 实用
```python
r_smooth = -α * ||a||^2 - β * ||Δa||^2
# α: 惩罚大控制量
# β: 惩罚快速变化
```

#### 🔥 当前实现问题

```python
# gym_ocean/rewards/smoothness.py, line 58-65
action_norm = np.linalg.norm(action) / (len(action) * self.action_scale)
reward -= self.action_magnitude_weight * (action_norm ** 2)

action_change = np.linalg.norm(action - self.previous_action)
normalized_change = action_change / (2 * self.action_scale * len(action))
reward -= self.action_change_weight * (normalized_change ** 2)
```

**问题**：
1. 归一化公式 `/ (len(action) * self.action_scale)` 不直观
2. `action_magnitude_weight=0.3` 和 `action_change_weight=0.7` 的比例缺乏理论依据
3. 没有考虑不同动作维度的尺度差异（推力 vs 舵角）

---

## 三、当前实现的具体问题

### 问题 1：奖励范围不一致

| 组件 | 当前范围 | 问题 |
|------|----------|------|
| `TrackingReward` | `[-1.8, +∞]` | 无上界（progress无限） |
| `ObstacleAvoidanceReward` | `[-100, 0]` | 量级过大 |
| `EnergyReward` | `[-1, 0]` | 合理 |
| `SmoothnessReward` | `[-∞, 0]` | 无界（action_change可能很大） |

**影响**：
```python
# 相同权重下，实际贡献差异巨大
total_reward = 1.0 * (-0.5)    # tracking
             + 0.5 * (-50.0)   # obstacle (主导!)
             + 0.1 * (-0.3)    # energy (几乎无影响)
             = -25.53
```

**解决方案**：所有组件输出归一化到 `[-1, 0]` 或 `[-1, 1]`

---

### 问题 2：公式复杂且缺乏物理意义

#### 案例 A：障碍避让的三段函数

```python
# 当前实现 (obstacle_avoidance.py, line 67-84)
if distance <= self.collision_distance:
    penalty = self.max_penalty
elif distance <= self.critical_distance:
    ratio = (self.critical_distance - distance) / (...)
    penalty = self.max_penalty * (0.5 + 0.5 * ratio)  # 为什么是 0.5 + 0.5*ratio?
else:
    ratio = (self.safety_distance - distance) / (...)
    if self.penalty_profile == 'linear':
        penalty = self.max_penalty * 0.5 * ratio
    elif self.penalty_profile == 'quadratic':
        penalty = self.max_penalty * 0.5 * (ratio ** 2)
    else:  # exponential
        penalty = self.max_penalty * 0.5 * (np.exp(ratio) - 1) / (np.e - 1)
```

**问题**：
- 魔法数字 `0.5` 出现多次，没有解释
- 三种 `penalty_profile` 在不同区间混合，难以预测行为
- 没有可视化工具查看惩罚曲线

**改进建议**：
```python
# 更简洁的实现
def compute_obstacle_penalty(distance, d_safe, d_crit, d_coll):
    if distance >= d_safe:
        return 0.0
    elif distance <= d_coll:
        return -1.0  # 归一化后的最大惩罚
    else:
        # 指数衰减（平滑且易于理解）
        normalized_dist = (distance - d_coll) / (d_safe - d_coll)
        return -exp(-3 * normalized_dist)  # 范围: [-1, -0.05]
```

#### 案例 B：跟踪奖励的权重嵌套

```python
# tracking.py, line 31-42
self.cross_track_weight = 1.0     # 内部权重1
self.heading_weight = 0.5          # 内部权重2
self.pitch_weight = 0.3            # 内部权重3
self.progress_weight = 0.5         # 内部权重4

# line 62-87
reward = 0.0
reward -= self.cross_track_weight * (normalized_cte ** 2)
reward -= self.heading_weight * (normalized_he ** 2)
reward -= self.pitch_weight * (normalized_pe ** 2)
reward += self.progress_weight * progress_delta

# 然后在 RewardComposer 中再乘以外部权重
weighted_reward = external_weight * reward
```

**问题**：
1. 用户设置 `tracking: 2.0`，但不知道内部还有4个子权重
2. 最终奖励 = `2.0 * (1.0*cte + 0.5*he + 0.3*pe + 0.5*prog)`，调参困难
3. 没有文档说明为什么 `heading_weight=0.5` 而 `pitch_weight=0.3`

**改进建议**：
```python
# 方案1：移除内部权重，让用户完全控制
reward = -(cte_norm^2 + he_norm^2 + pe_norm^2) / 3 + progress_norm

# 方案2：固定合理的内部比例，清晰文档说明
# 横向偏差:航向误差:俯仰误差 = 2:1:0.5（基于控制理论）
reward = -(2*cte_norm^2 + 1*he_norm^2 + 0.5*pe_norm^2) / 3.5
```

---

### 问题 3：缺少归一化和裁剪

**当前问题**：
```python
# tracking.py, line 64-67
cross_track_error = next_state.get('cross_track_error', 0.0)
normalized_cte = min(abs(cross_track_error) / self.max_cross_track_error, 1.0)
reward -= self.cross_track_weight * (normalized_cte ** 2)
```

看起来有归一化，但：
1. `max_cross_track_error=20.0` 是硬编码的，不同任务可能不适用
2. 只做了上界裁剪 `min(..., 1.0)`，但如果 `cross_track_error > 20m`，就没有额外惩罚了
3. 没有处理异常值（如传感器噪声导致的极大误差）

**改进建议**：
```python
# 动态归一化
def normalize_error(error, recent_errors, percentile=95):
    """基于最近误差分布的自适应归一化"""
    max_error = np.percentile(recent_errors, percentile)
    return np.clip(error / max_error, -1.0, 1.0)
```

---

### 问题 4：进度奖励无上界

```python
# tracking.py, line 79-85
if self.progress_weight > 0:
    progress = next_state.get('progress', 0.0)
    progress_delta = progress - self.previous_progress
    if progress_delta > 0:
        reward += self.progress_weight * progress_delta
    self.previous_progress = progress
```

**问题**：
1. `progress_delta` 没有归一化，范围取决于路径长度和速度
2. 如果路径很长或速度很快，`progress_delta` 可能很大
3. 可能导致智能体只追求速度，忽略路径精度

**改进建议**：
```python
# 归一化进度奖励
progress_rate = progress_delta / (expected_progress_per_step + ε)
progress_reward = np.tanh(progress_rate)  # 范围: [-1, 1]
```

---

### 问题 5：能量奖励的模式切换

```python
# energy.py, line 74-81
if self.mode == 'power':
    normalized_power = min(energy_step / (self.max_power * 0.1), 1.0)
    return -normalized_power ** 2
else:
    normalized_energy = min(self.cumulative_energy / self.energy_budget, 1.0)
    return -normalized_energy ** 2
```

**问题**：
1. `self.max_power * 0.1` 这个 0.1 是什么？应该是 `dt=0.1s`，但不清楚
2. 用户不知道该选择哪种模式
3. 累积模式下，一旦 `cumulative_energy >= energy_budget`，奖励就饱和在 -1

**改进建议**：
```python
# 统一公式，自适应权衡瞬时和累积
def compute_energy_reward(power, cumulative, max_power, budget):
    instant_penalty = (power / max_power) ** 2
    cumulative_penalty = (cumulative / budget) ** 2
    
    # 早期关注瞬时，后期关注累积
    alpha = min(cumulative / budget, 0.5)
    return -(alpha * cumulative_penalty + (1-alpha) * instant_penalty)
```

---

## 四、具体改进建议

### 4.1 统一奖励范围

**目标**：所有组件输出 `[-1, 0]`（纯惩罚）或 `[-1, 1]`（有奖励）

**实现**：
```python
class RewardComponent(ABC):
    # 添加类属性
    output_range: Tuple[float, float] = (-1.0, 0.0)  # 声明输出范围
    
    def compute_normalized(self, state, action, next_state) -> float:
        """确保输出在声明的范围内"""
        raw_reward = self.compute(state, action, next_state)
        return np.clip(raw_reward, self.output_range[0], self.output_range[1])
```

**迁移策略**：
```python
# Step 1: 添加 normalize 选项（兼容旧代码）
class RewardComposer:
    def __init__(self, components, normalize_outputs=False):
        self.normalize_outputs = normalize_outputs

# Step 2: 逐步迁移组件
class TrackingReward:
    output_range = (-2.0, 1.0)  # 先声明当前范围
    
    def compute(self, ...):
        # 原有代码
        pass
    
    def compute_normalized(self, ...):
        raw = self.compute(...)
        # 映射到 [-1, 0]
        return (raw - self.output_range[1]) / (self.output_range[1] - self.output_range[0])
```

---

### 4.2 简化奖励公式

#### 简化 ObstacleAvoidanceReward

**当前**：68-86行，三段逻辑，三种profile
**建议**：
```python
class ObstacleAvoidanceReward(RewardComponent):
    output_range = (-1.0, 0.0)
    
    def _setup(self):
        self.safe_distance = self.config.get('safe_distance', 5.0)
        self.collision_distance = self.config.get('collision_distance', 1.0)
        self.decay_rate = self.config.get('decay_rate', 3.0)  # 清晰的参数名
    
    def compute(self, state, action, next_state) -> float:
        if next_state.get('collided', False):
            return -1.0  # 归一化后的最大惩罚
        
        distance = next_state.get('closest_obstacle_distance', float('inf'))
        if distance >= self.safe_distance:
            return 0.0
        
        # 简单的指数衰减
        normalized_dist = (distance - self.collision_distance) / \
                         (self.safe_distance - self.collision_distance)
        normalized_dist = np.clip(normalized_dist, 0.0, 1.0)
        
        # 指数函数: 近距离惩罚重，远距离衰减快
        return -np.exp(-self.decay_rate * normalized_dist)
        # decay_rate=3: 范围 [-1, -0.05]
```

**优点**：
- 代码行数减半
- 只有3个清晰的参数
- 行为可预测（单调递减）

---

#### 简化 TrackingReward

**建议**：分离成多个更专注的组件
```python
# 方案1：分离成独立组件
class CrossTrackErrorReward(RewardComponent):
    """只关注横向偏差"""
    output_range = (-1.0, 0.0)
    
    def compute(self, state, action, next_state):
        error = next_state.get('cross_track_error', 0.0)
        max_error = self.config.get('max_error', 10.0)
        normalized = np.clip(abs(error) / max_error, 0.0, 1.0)
        return -(normalized ** 2)

class HeadingErrorReward(RewardComponent):
    """只关注航向偏差"""
    output_range = (-1.0, 0.0)
    
    def compute(self, state, action, next_state):
        error = next_state.get('heading_error', 0.0)
        normalized = np.clip(abs(error) / np.pi, 0.0, 1.0)
        return -(normalized ** 2)

class ProgressReward(RewardComponent):
    """只关注进度"""
    output_range = (0.0, 1.0)
    
    def compute(self, state, action, next_state):
        progress = next_state.get('progress', 0.0)
        prev_progress = state.get('progress', 0.0)
        delta = progress - prev_progress
        
        # 归一化：假设期望速度为1.5 m/s，dt=0.1s
        expected_delta = 1.5 * 0.1  # 0.15 m
        normalized_delta = np.clip(delta / expected_delta, -1.0, 1.0)
        return normalized_delta

# 用户可以灵活组合
env = AUVEnv(
    rewards=['cross_track_error', 'heading_error', 'progress', 'obstacle_avoidance'],
    reward_weights={
        'cross_track_error': 2.0,  # 最重要
        'heading_error': 1.0,
        'progress': 0.5,
        'obstacle_avoidance': 1.5
    }
)
```

**优点**：
- 每个组件职责单一
- 用户完全控制权重
- 易于理解和调试

---

### 4.3 添加奖励可视化工具

```python
# 新增工具类
class RewardVisualizer:
    """可视化奖励函数行为"""
    
    @staticmethod
    def plot_reward_curve(component: RewardComponent, 
                         param_name: str,
                         param_range: tuple):
        """绘制奖励曲线"""
        import matplotlib.pyplot as plt
        
        values = np.linspace(param_range[0], param_range[1], 100)
        rewards = []
        
        for val in values:
            next_state = {param_name: val}
            r = component.compute({}, np.zeros(3), next_state)
            rewards.append(r)
        
        plt.plot(values, rewards)
        plt.xlabel(param_name)
        plt.ylabel('Reward')
        plt.title(f'{component.name} Reward Curve')
        plt.grid(True)
        plt.show()
    
    @staticmethod
    def compare_components(composer: RewardComposer, state_dict: dict):
        """对比不同组件的贡献"""
        import matplotlib.pyplot as plt
        
        names = []
        contributions = []
        
        for component, weight in composer.components:
            raw = component.compute({}, np.zeros(3), state_dict)
            weighted = weight * raw
            names.append(component.name)
            contributions.append(weighted)
        
        plt.barh(names, contributions)
        plt.xlabel('Reward Contribution')
        plt.title('Reward Component Breakdown')
        plt.show()

# 使用示例
visualizer = RewardVisualizer()

# 查看避障奖励曲线
obstacle_reward = ObstacleAvoidanceReward()
visualizer.plot_reward_curve(
    obstacle_reward, 
    'closest_obstacle_distance',
    (0, 10)  # 距离 0-10米
)

# 对比当前状态下各组件贡献
visualizer.compare_components(env.reward_composer, {
    'cross_track_error': 2.0,
    'heading_error': 0.1,
    'closest_obstacle_distance': 3.0,
    'energy_step': 50.0,
})
```

---

### 4.4 重新设计默认权重

**当前问题**：
```python
DEFAULT_REWARD_WEIGHTS = {
    'tracking': 1.0,
    'obstacle_avoidance': 0.5,  # 太小！
    'energy': 0.1,              # 几乎无影响
}
```

**改进建议**：基于归一化后的权重
```python
# 假设所有组件输出 [-1, 0]
DEFAULT_REWARD_WEIGHTS = {
    # 路径跟踪任务
    'cross_track_error': 2.0,    # 最重要
    'heading_error': 1.0,         # 次要
    'progress': 1.0,              # 鼓励前进
    'obstacle_avoidance': 2.0,    # 同样重要！安全第一
    'energy': 0.3,                # 效率考虑
    'smoothness': 0.5,            # 控制质量
}

# 悬停任务
DEFAULT_REWARD_WEIGHTS_HOVER = {
    'position_error': 3.0,        # 最重要
    'velocity_penalty': 2.0,      # 要静止
    'obstacle_avoidance': 2.0,
    'smoothness': 1.0,
}
```

**理论依据**：
- 安全相关（避障、碰撞）：高权重 (1.5-2.0)
- 任务核心（跟踪误差）：高权重 (2.0-3.0)
- 效率优化（能量、平滑）：中低权重 (0.3-0.5)

---

## 五、参考实现对比

### 5.1 OpenAI Gym - Pendulum-v1

```python
# 经典倒立摆环境的奖励函数
# 来源: gymnasium/envs/classic_control/pendulum.py

def compute_reward(theta, theta_dot, action):
    """
    目标: 保持杆直立，最小化控制量
    """
    # 归一化角度成本 [-π^2, 0]
    angle_cost = -(theta ** 2)
    
    # 归一化角速度成本 [-8^2, 0]  
    velocity_cost = -0.1 * (theta_dot ** 2)
    
    # 控制成本 [-2^2, 0]
    control_cost = -0.001 * (action ** 2)
    
    reward = angle_cost + velocity_cost + control_cost
    # 总范围: 约 [-16, 0]
    
    return reward
```

**特点**：
- ✅ 所有项都是负值（惩罚）
- ✅ 清晰的权重比例（1.0 : 0.1 : 0.001）
- ✅ 简单平方项，易于优化
- ❌ 总范围不是严格归一化的

---

### 5.2 MuJoCo Environments (DeepMind)

```python
# Ant-v4 (蚂蚁机器人) 奖励函数
# 来源: gymnasium/envs/mujoco/ant_v4.py

def compute_reward(x_velocity, control, contact_forces, healthy):
    """
    目标: 快速前进，健康状态，最小化控制
    """
    # 前向速度奖励（密集奖励）
    forward_reward = x_velocity
    
    # 健康奖励（稀疏）
    healthy_reward = 1.0 if healthy else 0.0
    
    # 控制成本
    control_cost = -0.5 * np.sum(np.square(control))
    
    # 接触成本（避免过度接触）
    contact_cost = -0.0005 * np.sum(np.square(contact_forces))
    
    reward = forward_reward + healthy_reward + control_cost + contact_cost
    
    return reward
```

**特点**：
- ✅ 密集奖励（速度）+ 稀疏奖励（健康）结合
- ✅ 控制成本权重很小（0.5, 0.0005）
- ✅ 奖励可以是正值（鼓励前进）
- ⚠️ 速度无上界，可能主导学习

---

### 5.3 ROS Navigation Stack

```python
# 移动机器人导航的代价函数（类似奖励）
# 来源: ROS move_base (C++)

def compute_trajectory_cost(traj, goal, obstacles, map):
    """
    目标: 到达目标，避障，遵守地图约束
    """
    # 目标距离成本（归一化）
    goal_dist = distance(traj.end, goal)
    goal_cost = goal_dist / max_goal_dist
    
    # 路径长度成本
    path_cost = traj.length / max_path_length
    
    # 障碍物接近成本（指数）
    obstacle_cost = 0
    for obs in obstacles:
        dist = distance(traj, obs)
        if dist < safe_dist:
            obstacle_cost += exp(-dist / scale)
    obstacle_cost = min(obstacle_cost, 1.0)  # 裁剪
    
    # 地图成本（占据栅格）
    map_cost = map.get_cost(traj) / 255.0  # [0, 1]
    
    # 加权组合
    total_cost = (w_goal * goal_cost + 
                  w_path * path_cost + 
                  w_obs * obstacle_cost + 
                  w_map * map_cost)
    
    return total_cost  # 越小越好
```

**特点**：
- ✅ 所有成本归一化到 [0, 1]
- ✅ 清晰的可调权重
- ✅ 指数函数处理障碍物，裁剪防止爆炸
- ✅ 工业级鲁棒性

---

### 5.4 论文案例：AUV Path Following with DRL

**来源**: "Deep Reinforcement Learning for Autonomous Underwater Vehicle Path Following" (各种变体)

**公式**：
```python
def compute_auv_reward(state, action, next_state):
    """
    常见的AUV路径跟踪奖励设计
    """
    # 1. 跟踪误差（主要）
    e_cross = next_state['cross_track_error']
    e_heading = next_state['heading_error']
    
    r_tracking = -0.1 * (e_cross / L_ref)**2 - 0.05 * (e_heading / np.pi)**2
    # L_ref: 参考长度（如路径宽度）
    
    # 2. 进度奖励（密集）
    progress = next_state['progress'] - state['progress']
    r_progress = progress / cruise_speed  # 归一化到期望速度
    
    # 3. 碰撞惩罚（稀疏）
    r_collision = -10.0 if next_state['collided'] else 0.0
    
    # 4. 终止奖励（稀疏）
    r_goal = 10.0 if next_state['reached_goal'] else 0.0
    
    # 总奖励
    reward = r_tracking + r_progress + r_collision + r_goal
    
    return reward
```

**特点**：
- ✅ 密集（跟踪、进度）+ 稀疏（碰撞、目标）结合
- ✅ 误差项归一化
- ⚠️ 碰撞和目标奖励量级大，可能主导
- ⚠️ 没有能量和平滑性考虑（实际应用需要）

---

## 六、总结与行动计划

### 6.1 关键发现

#### ✅ 业界共识
1. **奖励归一化是必需的**，防止尺度失衡
2. **密集+稀疏结合**，平衡学习效率和鲁棒性
3. **简单的公式**（平方、指数）优于复杂分段
4. **清晰的权重**，避免多层嵌套

#### ❌ 当前主要问题
1. **奖励范围不一致**：`[-100, 0]` vs `[-1, 0]` vs `[-inf, +inf]`
2. **公式过于复杂**：三段分段、多层权重
3. **缺少工具**：无法可视化奖励曲线
4. **默认权重不合理**：避障权重过小

---

### 6.2 优先改进路线

#### 🔴 Phase 1: 紧急修复（1-2天）
1. **统一奖励范围**：
   - 添加 `output_range` 类属性
   - 实现 `compute_normalized()` 方法
   - 修改 `ObstacleAvoidanceReward` 的 `max_penalty=10` → `1.0`

2. **修复进度奖励无界问题**：
   - 在 `TrackingReward.compute()` 中归一化 `progress_delta`

3. **更新默认权重**：
   ```python
   DEFAULT_REWARD_WEIGHTS = {
       'tracking': 1.0,
       'obstacle_avoidance': 1.5,  # 从 0.5 增加
       'energy': 0.3,               # 从 0.1 增加
       'smoothness': 0.5,           # 从 0.1 增加
   }
   ```

#### 🟡 Phase 2: 架构优化（3-5天）
1. **简化组件公式**：
   - 重写 `ObstacleAvoidanceReward`（指数衰减）
   - 分离 `TrackingReward` 为独立组件

2. **添加可视化工具**：
   - `RewardVisualizer.plot_reward_curve()`
   - `RewardVisualizer.compare_components()`

3. **改进文档**：
   - 每个组件说明输出范围
   - 提供权重选择指南

#### 🟢 Phase 3: 高级功能（1周）
1. **自适应奖励塑形**：
   - 实现 Dense2Sparse 策略
   - 基于训练进度调整奖励权重

2. **奖励预设库**：
   ```python
   RewardPresets.get('path_following_fast')     # 快速但不精确
   RewardPresets.get('path_following_precise')  # 精确但慢
   RewardPresets.get('energy_efficient')        # 节能
   ```

3. **验证和测试**：
   - 单元测试所有组件的输出范围
   - 集成测试不同权重组合

---

### 6.3 快速实验建议

在大规模重构前，可以先做小实验验证改进效果：

```python
# 实验1: 归一化 ObstacleAvoidanceReward
env1 = AUVEnv(
    rewards=['tracking', 'obstacle_avoidance_normalized'],  # 新版本
    reward_weights={'tracking': 1.0, 'obstacle_avoidance_normalized': 1.0}
)

# 实验2: 调整权重
env2 = AUVEnv(
    rewards=['tracking', 'obstacle_avoidance', 'energy'],
    reward_weights={
        'tracking': 1.0,
        'obstacle_avoidance': 1.5,  # 增加
        'energy': 0.3,               # 增加
    }
)

# 对比训练性能
# - 收敛速度
# - 最终性能
# - 碰撞率
# - 能量消耗
```

---

## 附录

### A. 奖励设计检查清单

在添加新奖励组件或修改现有组件时，检查以下项：

- [ ] 输出范围是否有界且已声明？
- [ ] 公式是否简单易懂（避免复杂分段）？
- [ ] 参数是否有清晰的物理意义？
- [ ] 是否有单元测试覆盖边界情况？
- [ ] 是否有可视化工具查看奖励曲线？
- [ ] 文档是否说明了期望行为？
- [ ] 权重是否与其他组件协调？

### B. 常用奖励函数

**平方误差**（最常用）：
```python
r = -(error / max_error) ** 2  # [-1, 0]
```

**指数衰减**（平滑，远距离衰减快）：
```python
r = -exp(-distance / sigma)  # [-1, 0]
```

**Huber损失**（对异常值鲁棒）：
```python
def huber(error, delta):
    if abs(error) <= delta:
        return -0.5 * error^2
    else:
        return -delta * (abs(error) - 0.5 * delta)
```

**Tanh归一化**（S型，对称）：
```python
r = tanh(value / scale)  # [-1, 1]
```

**分段线性**（简单、可解释）：
```python
r = max(-1, min(0, (threshold - value) / threshold))
```

---

**END OF DOCUMENT**


