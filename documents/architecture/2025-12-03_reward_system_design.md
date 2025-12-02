# Reward System Design (gym_auv Compatible)

本文档详细描述 gym_ocean 的奖励系统设计，完全匹配 gym_auv 的奖励计算方式。

## 1. 总体奖励结构

### gym_auv 原始公式 (pathcolav3d.py:325-326)

```python
step_reward = λ × reward_path_following + (1-λ) × reward_collision_avoidance
            + reward_roll + reward_control + reward_energy
```

### gym_ocean 实现

```python
total_reward = Σ (weight_i × component_i)
```

其中各组件权重配置：

| 组件 | 权重 | 对应 gym_auv |
|------|------|--------------|
| `tracking` | 0.6 | λ × reward_path_following |
| `obstacle_avoidance` | 0.4 | (1-λ) × reward_collision_avoidance |
| `roll_stability` | 1.0 | reward_roll |
| `rudder_usage` | 0.1 | reward_use_rudder 部分 |
| `elevator_usage` | 0.1 | reward_use_elevator 部分 |
| `energy` | 1.0 | reward_energy |

---

## 2. 各奖励组件详细设计

### 2.1 TrackingReward (路径跟踪奖励)

**文件**: `gym_ocean/rewards/tracking.py`

#### gym_auv 公式

```
reward_path_following = χ_error² × reward_heading_error + υ_error² × reward_pitch_error
```

其中：
- `χ_error` (chi_error): 航向误差，归一化到 [-1, 1]
- `υ_error` (upsilon_error): 俯仰误差，归一化到 [-1, 1]
- `reward_heading_error = -1`
- `reward_pitch_error = -1`

#### gym_ocean 实现

```python
def compute(state, action, next_state):
    χ_error = next_state['chi_error']      # 已归一化到 [-1, 1]
    υ_error = next_state['upsilon_error']  # 已归一化到 [-1, 1]

    # heading_weight = 1.0, pitch_weight = 1.0
    reward = -heading_weight × χ_error² - pitch_weight × υ_error²

    return reward  # 负值（惩罚）
```

#### 最终效果

```
tracking_reward = weight × component
                = 0.6 × (-(χ_error² + υ_error²))
                = -0.6 × (χ_error² + υ_error²)
```

**与 gym_auv 对比**: `λ × (χ² × (-1) + υ² × (-1)) = -0.6 × (χ² + υ²)` ✅ 一致

---

### 2.2 ObstacleAvoidanceReward (避障奖励)

**文件**: `gym_ocean/rewards/obstacle_avoidance.py`

#### gym_auv 公式 (penalize_obstacle_closeness)

```python
reward_colav = 0
for each sensor (i, j):
    horizontal_factor = 1 - |θ_h| / θ_h_max
    vertical_factor = 1 - |θ_v| / θ_v_max
    β = horizontal_factor × vertical_factor + ε

    closeness = sensor_readings[j, i]  # 0-1, 1=最近
    reward_colav += (β × (1 / (γ_c × max(1-closeness, ε_c)²)))²

return -reward_colav / sensor_suite_correction
```

其中：
- `γ_c = sonar_range / 2 = 12.5`
- `ε = 0.05`
- `ε_c = 0.05`

#### gym_ocean 实现 (sensor mode)

完全复制 gym_auv 的计算逻辑：

```python
def _compute_sensor_based(next_state):
    sensor_readings = next_state['sensor_readings']
    γ_c = sonar_range / 2
    ε = 0.05
    ε_c = 0.05

    reward_colav = 0
    sensor_suite_correction = 0

    for i, θ_h in enumerate(horizontal_angles):
        horizontal_factor = 1 - |θ_h| / θ_h_max
        for j, θ_v in enumerate(vertical_angles):
            vertical_factor = 1 - |θ_v| / θ_v_max
            β = vertical_factor × horizontal_factor + ε
            sensor_suite_correction += β

            closeness = sensor_readings[j, i]
            reward_colav += (β × (1 / (γ_c × max(1-closeness, ε_c)²)))²

    return -reward_colav / sensor_suite_correction  # 负值（惩罚）
```

#### 最终效果

```
obstacle_reward = weight × component
               = 0.4 × (-reward_colav / correction)
```

**与 gym_auv 对比**: `(1-λ) × penalize_obstacle_closeness()` ✅ 一致

---

### 2.3 RollStabilityReward (横滚稳定性奖励)

**文件**: `gym_ocean/rewards/smoothness.py`

#### gym_auv 公式

```
reward_roll = φ² × reward_roll + p² × reward_rollrate
```

其中：
- `φ` (phi): 横滚角 (rad)
- `p`: 横滚角速度 (rad/s)
- `reward_roll = -1`
- `reward_rollrate = -1`

#### gym_ocean 实现

```python
def compute(state, action, next_state):
    φ = next_state['roll']           # 横滚角 (rad)
    p = next_state['roll_rate']      # 横滚角速度 (rad/s)

    # roll_weight = -1.0, rollrate_weight = -1.0
    reward = φ² × roll_weight + p² × rollrate_weight
           = φ² × (-1) + p² × (-1)
           = -(φ² + p²)

    return reward  # 负值（惩罚）
```

#### 最终效果

```
roll_reward = weight × component
            = 1.0 × (-(φ² + p²))
            = -(φ² + p²)
```

**与 gym_auv 对比**: `φ² × (-1) + p² × (-1) = -(φ² + p²)` ✅ 一致

---

### 2.4 RudderUsageReward (方向舵使用奖励)

**文件**: `gym_ocean/rewards/smoothness.py`

#### gym_auv 公式

```
reward_rudder_part = δ_r² × reward_use_rudder
```

其中：
- `δ_r`: 方向舵角度 (归一化 [-1, 1])
- `reward_use_rudder = -0.1`

#### gym_ocean 实现

```python
def compute(state, action, next_state):
    δ_r = action[0]  # 2D action: [rudder, elevator]

    return -(δ_r²)  # 负值（惩罚）
```

#### 最终效果

```
rudder_reward = weight × component
              = 0.1 × (-(δ_r²))
              = -0.1 × δ_r²
```

**与 gym_auv 对比**: `δ_r² × (-0.1) = -0.1 × δ_r²` ✅ 一致

---

### 2.5 ElevatorUsageReward (升降舵使用奖励)

**文件**: `gym_ocean/rewards/smoothness.py`

#### gym_auv 公式

```
reward_elevator_part = δ_e² × reward_use_elevator
```

其中：
- `δ_e`: 升降舵角度 (归一化 [-1, 1])
- `reward_use_elevator = -0.1`

#### gym_ocean 实现

```python
def compute(state, action, next_state):
    δ_e = action[1]  # 2D action: [rudder, elevator]

    return -(δ_e²)  # 负值（惩罚）
```

#### 最终效果

```
elevator_reward = weight × component
                = 0.1 × (-(δ_e²))
                = -0.1 × δ_e²
```

**与 gym_auv 对比**: `δ_e² × (-0.1) = -0.1 × δ_e²` ✅ 一致

---

### 2.6 EnergyReward (能量奖励)

**文件**: `gym_ocean/rewards/energy.py`

#### gym_auv 公式 (calculate_energy_reward)

```python
# 功率惩罚
power_penalty = (P / 100)² × energy_penalty_coeff

# 能量效率
progress_ratio = s / L                           # s=进度, L=路径长度
energy_efficiency = progress_ratio / (E / 1000)  # E=总能量消耗

# 效率奖励
efficiency_reward = energy_efficiency × efficiency_reward_coeff

# 总能量奖励
energy_reward = efficiency_reward - power_penalty
```

其中：
- `P`: 当前功率 (W)
- `energy_penalty_coeff = 0.1`
- `efficiency_reward_coeff = 0.2` (gym_auv原值)

#### gym_ocean 实现 (量级平衡版)

```python
def compute(state, action, next_state):
    P = next_state['power']           # 当前功率 (W)
    s = next_state['progress']        # 路径进度 (m)
    L = next_state['path_length']     # 路径总长度 (m)

    # 更新总能量
    E_step = next_state.get('energy_step', P × dt)
    total_energy += E_step

    # 功率惩罚: (P / 100)² × 0.1
    power_penalty = (P / power_norm)² × penalty_coeff

    # 效率奖励 (带上限裁剪)
    if total_energy > 0 and L > 0:
        progress_ratio = s / L
        energy_efficiency = progress_ratio / (total_energy / energy_norm)
        efficiency_reward = energy_efficiency × efficiency_coeff
        efficiency_reward = min(efficiency_reward, max_efficiency_reward)  # 裁剪
    else:
        efficiency_reward = 0

    return efficiency_reward - power_penalty  # 可正可负
```

#### 默认参数 (量级平衡调整)

```yaml
penalty_coefficient: 0.1       # gym_auv: energy_penalty_coeff
efficiency_coefficient: 0.05   # 从 0.2 降低到 0.05 以平衡量级
max_efficiency_reward: 0.05    # 防止 episode 早期出现过大值
power_normalization: 100.0     # 功率归一化因子
energy_normalization: 1000.0   # 能量归一化因子
```

#### 最终效果

```
energy_reward = weight × component
              = 1.0 × (efficiency_reward - power_penalty)
              = min((s/L) / (E/1000) × 0.05, 0.05) - (P/100)² × 0.1
```

**与 gym_auv 对比**: 公式结构一致，但 `efficiency_coefficient` 从 0.2 降低到 0.05 以平衡量级 ⚠️

#### 量级分析

| 场景 | 功率惩罚 | 效率奖励 | 总奖励 |
|------|----------|----------|--------|
| 早期 (E小) | ~-0.01 | max 0.05 | ~+0.04 |
| 中期 (E适中) | ~-0.01 | ~0.03 | ~+0.02 |
| 后期 (E大) | ~-0.01 | ~0.01 | ~0.00 |

---

## 3. 总奖励公式

综合所有组件，总奖励为：

```
R_total = 0.6 × R_tracking + 0.4 × R_obstacle + 1.0 × R_roll
        + 0.1 × R_rudder + 0.1 × R_elevator + 1.0 × R_energy
```

展开后：

```
R_total = -0.6 × (χ² + υ²)                                      # 路径跟踪惩罚
        - 0.4 × (reward_colav / correction)                     # 避障惩罚
        - (φ² + p²)                                              # 横滚惩罚
        - 0.1 × δ_r²                                             # 方向舵惩罚
        - 0.1 × δ_e²                                             # 升降舵惩罚
        + min[(s/L)/(E/1000)] × 0.05, 0.05) - (P/100)² × 0.1    # 能量奖励
```

---

## 4. 各组件量级对比

### 典型工况假设
- 航向误差 χ ≈ 0.2, 俯仰误差 υ ≈ 0.1
- 横滚角 φ ≈ 0.05 rad, 横滚角速度 p ≈ 0.1 rad/s
- 舵角 δ_r, δ_e ≈ 0.3
- 功率 P ≈ 30W

### 量级表

| 组件 | 公式 | 组件值 | 权重 | 加权后 |
|------|------|--------|------|--------|
| Tracking | $-(0.2^2 + 0.1^2)$ | -0.05 | 0.6 | **-0.030** |
| Roll | $-(0.05^2 + 0.1^2)$ | -0.0125 | 1.0 | **-0.0125** |
| Rudder | $-0.3^2$ | -0.09 | 0.1 | **-0.009** |
| Elevator | $-0.3^2$ | -0.09 | 0.1 | **-0.009** |
| Energy | ~0.03 - 0.01 | ~0.02 | 1.0 | **+0.020** |

所有组件量级现在都在 **0.01 ~ 0.03** 范围内 ✅

---

## 5. 配置文件示例

### defaults.yaml

```yaml
rewards:
  - tracking
  - obstacle_avoidance
  - roll_stability
  - rudder_usage
  - elevator_usage
  - energy

reward_weights:
  tracking: 0.6            # λ
  obstacle_avoidance: 0.4  # 1-λ
  roll_stability: 1.0
  rudder_usage: 0.1
  elevator_usage: 0.1
  energy: 1.0

reward_configs:
  tracking:
    use_normalized_errors: true
    heading_weight: 1.0
    pitch_weight: 1.0

  roll_stability:
    roll_weight: -1.0
    rollrate_weight: -1.0

  energy:
    penalty_coefficient: 0.1
    efficiency_coefficient: 0.05   # 降低以平衡量级
    max_efficiency_reward: 0.05    # 防止早期过大值
    power_normalization: 100.0
    energy_normalization: 1000.0
```

### Curriculum 配置

| 级别 | tracking | obstacle | roll | rudder | elevator | energy |
|------|----------|----------|------|--------|----------|--------|
| beginner | 1.0 | - | - | - | - | - |
| intermediate | 0.6 | 0.4 | 1.0 | 0.1 | 0.1 | - |
| proficient | 0.6 | 0.4 | 1.0 | 0.1 | 0.1 | 1.0 |
| advanced | 0.6 | 0.4 | 1.0 | 0.1 | 0.1 | 1.0 |
| expert | 0.6 | 0.4 | 1.0 | **0.15** | **0.15** | 1.0 |

---

## 5. 符号说明

| 符号 | 含义 | 单位 |
|------|------|------|
| χ (chi) | 航向误差 | [-1, 1] |
| υ (upsilon) | 俯仰误差 | [-1, 1] |
| φ (phi) | 横滚角 | rad |
| p | 横滚角速度 | rad/s |
| δ_r | 方向舵角度 | [-1, 1] |
| δ_e | 升降舵角度 | [-1, 1] |
| P | 功率消耗 | W |
| E | 总能量消耗 | J |
| s | 路径进度 | m |
| L | 路径总长度 | m |
| λ | 跟踪权重 | 0.6 |

---

## 6. 与 gym_auv 对应关系

| gym_auv 参数 | 默认值 | gym_ocean 对应 | 备注 |
|--------------|--------|----------------|------|
| `lambda_reward` | 0.6 | `tracking: 0.6` | ✅ |
| `reward_heading_error` | -1 | `heading_weight: 1.0` | ✅ |
| `reward_pitch_error` | -1 | `pitch_weight: 1.0` | ✅ |
| `reward_roll` | -1 | `roll_weight: -1.0` | ✅ |
| `reward_rollrate` | -1 | `rollrate_weight: -1.0` | ✅ |
| `reward_use_rudder` | -0.1 | `rudder_usage: 0.1` | ✅ |
| `reward_use_elevator` | -0.1 | `elevator_usage: 0.1` | ✅ |
| `energy_penalty_coeff` | 0.1 | `penalty_coefficient: 0.1` | ✅ |
| `efficiency_reward_coeff` | 0.2 | `efficiency_coefficient: 0.05` | ⚠️ 降低以平衡量级 |

---

## 7. 实现文件索引

| 组件 | 文件 | 行号 |
|------|------|------|
| TrackingReward | `rewards/tracking.py` | 13-124 |
| ObstacleAvoidanceReward | `rewards/obstacle_avoidance.py` | 13-190 |
| RollStabilityReward | `rewards/smoothness.py` | 169-253 |
| RudderUsageReward | `rewards/smoothness.py` | 256-306 |
| ElevatorUsageReward | `rewards/smoothness.py` | 309-359 |
| EnergyReward | `rewards/energy.py` | 13-117 |
| 状态字典构建 | `envs/auv_env.py` | 617-687 |
| 默认配置 | `config/defaults.yaml` | 84-138 |
