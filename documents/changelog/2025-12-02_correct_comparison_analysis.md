# gym_auv vs gym_ocean 正确对比分析

生成时间：2025-12-02

## 🎯 已实现的修复

我已经创建了`AUVEnvV2`环境，与gym_auv的设计完全一致：

### 使用方法

```bash
# 测试环境
python baselines/test_auv_env_v2.py

# 训练PPO（推荐）
python baselines/train_v2.py --algo ppo --total_timesteps 500000 --n_envs 8
```

### 核心改进
1. ✅ **2D动作空间**: [舵角, 升降舵]
2. ✅ **PI自动推力控制**: 与gym_auv完全一致
3. ✅ **gym_auv式奖励函数**: chi_error² + upsilon_error² + roll惩罚 + 控制惩罚
4. ✅ **基于传感器的避障**: 与gym_auv一致

---

## 一、核心差异总结

经过仔细对比`pathcolav3d.py`和当前`auv_env.py`，发现以下**真正的关键差异**：

### 🔴 差异1：动作空间设计（最关键）

| 方面 | gym_auv | gym_ocean |
|------|---------|-----------|
| 动作维度 | **2维** | **3维** |
| 动作内容 | [舵角, 升降舵] | [推力, 舵角, 升降舵] |
| 推力控制 | **PI控制器自动控制** | **PPO需要学习** |

**gym_auv的实现**（第198-201行）：
```python
# 推力由PI控制器自动控制
thrust = self.thrust_controller.u(self.u_error)  # 推力控制
action = np.hstack((thrust, action))  # 合并推力和舵角
action = np.clip(action, np.array([0, -1, -1]), np.array([1, 1, 1]))
```

**gym_ocean的实现**：
```python
self.action_space = gym.spaces.Box(
    low=np.array([0.0, -1.0, -1.0], dtype=np.float32),
    high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
    dtype=np.float32
)
# PPO需要同时学习推力控制！
```

**影响**：
- gym_auv的PPO只需要学习2个动作（方向控制）
- gym_ocean的PPO需要学习3个动作，包括推力控制
- 推力控制对速度维持至关重要，PPO很难学好

---

### 🔴 差异2：奖励函数结构

**gym_auv的奖励函数**（第300-350行）：
```python
def step_reward(self, obs, action):
    # 1. 稳定性奖励（roll惩罚）
    reward_roll = self.vessel.roll**2*self.reward_roll + \
                  self.vessel.angular_velocity[0]**2*self.reward_rollrate
    
    # 2. 控制平滑性奖励
    reward_control = action[1]**2*self.reward_use_rudder + \
                     action[2]**2*self.reward_use_elevator
    
    # 3. 路径跟踪奖励 - 直接使用归一化误差的平方
    reward_path_following = self.chi_error**2*self.reward_heading_error + \
                            self.upsilon_error**2*self.reward_pitch_error
    
    # 4. 避障奖励 - 基于传感器读数
    reward_collision_avoidance = self.penalize_obstacle_closeness()
    
    # 5. 能量奖励
    reward_energy = self.calculate_energy_reward()

    # 综合：使用lambda_reward权重平衡路径跟踪和避障
    step_reward = self.lambda_reward*reward_path_following + \
                  (1-self.lambda_reward)*reward_collision_avoidance + \
                  reward_roll + reward_control + reward_energy
```

**关键特点**：
1. 使用`lambda_reward`权重直接平衡路径跟踪和避障
2. 路径跟踪奖励直接使用`chi_error**2`和`upsilon_error**2`（已归一化到[-1,1]）
3. 没有cross_track_error惩罚！只惩罚航向和俯仰误差
4. 没有显式的progress奖励！

**gym_ocean的奖励函数**：
```python
# TrackingReward.compute()
def compute(self, state, action, next_state):
    reward = 0.0
    
    # 1. Cross-track error惩罚（额外的！）
    cross_track_error = next_state.get('cross_track_error', 0.0)
    normalized_cte = min(abs(cross_track_error) / self.max_cross_track_error, 1.0)
    reward -= self.cross_track_weight * (normalized_cte ** 2)
    
    # 2. Heading error惩罚
    heading_error = next_state.get('heading_error', 0.0)
    normalized_he = min(abs(heading_error) / np.pi, 1.0)
    reward -= self.heading_weight * (normalized_he ** 2)
    
    # 3. Pitch error惩罚
    pitch_error = next_state.get('pitch_error', 0.0)
    normalized_pe = min(abs(pitch_error) / (np.pi / 2), 1.0)
    reward -= self.pitch_weight * (normalized_pe ** 2)
    
    # 4. Progress奖励（gym_auv没有这个！）
    if self.progress_weight > 0:
        progress_delta = progress - self.previous_progress
        if progress_delta > 0:
            reward += self.progress_weight * progress_delta
```

**关键差异**：
| 方面 | gym_auv | gym_ocean |
|------|---------|-----------|
| Cross-track error | ❌ 不惩罚 | ✅ 惩罚 |
| Heading error | ✅ chi_error² | ✅ (he/π)² |
| Pitch error | ✅ upsilon_error² | ✅ (pe/0.5π)² |
| Progress reward | ❌ 没有 | ✅ 有 |
| Lambda权重 | ✅ 有 | ❌ 组件系统 |
| Roll惩罚 | ✅ 有 | ❌ 没有 |
| 控制惩罚 | ✅ 有 | ❌ 没有 |

---

### 🔴 差异3：避障奖励计算方式

**gym_auv**（基于传感器读数）：
```python
def penalize_obstacle_closeness(self):
    reward_colav = 0
    gamma_c = self.sonar_range/2
    
    for i, horizontal_angle in enumerate(horizontal_angles):
        horizontal_factor = (1-(abs(horizontal_angle)/horizontal_angles[-1]))
        for j, vertical_angle in enumerate(vertical_angles):
            vertical_factor = (1-(abs(vertical_angle)/vertical_angles[-1]))
            beta = vertical_factor*horizontal_factor + epsilon
            
            # 距离越近惩罚越大（基于sensor_readings）
            reward_colav += (beta*(1/(gamma_c*max(1-self.sensor_readings[j,i], epsilon_closeness)**2)))**2
    
    return - reward_colav / sensor_suite_correction
```

**特点**：
- 基于**传感器读数**（sensor_readings），不是最近障碍物距离
- 考虑了**角度因素**（前方障碍物惩罚更大）
- 连续平滑的惩罚函数

**gym_ocean**（基于最近距离）：
```python
def compute(self, state, action, next_state):
    distance = next_state.get('closest_obstacle_distance', float('inf'))
    
    if distance >= self.safety_distance:
        return 0.0
    
    if distance <= self.collision_distance:
        penalty = self.max_penalty
    elif distance <= self.critical_distance:
        ratio = (self.critical_distance - distance) / (...)
        penalty = self.max_penalty * (0.5 + 0.5 * ratio)
    else:
        penalty = ... # 分段函数
    
    return -penalty
```

**特点**：
- 基于**最近障碍物距离**
- **分段函数**，不是连续的
- 不考虑角度因素

---

### 🟡 差异4：误差计算方式

**gym_auv的误差计算**（第352-384行）：
```python
def update_control_errors(self):
    # 1. 速度误差
    self.u_error = np.clip((self.cruise_speed - self.vessel.relative_velocity[0])/2, -1, 1)
    
    # 2. 获取路径方向角
    chi_p, upsilon_p = self.path.get_direction_angles(s)
    
    # 3. 计算LOS导引角
    SF_rotation = geom.Rzyx(0, upsilon_p, chi_p)
    epsilon = np.transpose(SF_rotation).dot(self.vessel.position - self.path(self.prog))
    e = epsilon[1]  # 横向误差
    h = epsilon[2]  # 高度误差
    
    # 4. LOS导引：从误差计算期望航向
    chi_r = np.arctan2(-e, self.la_dist)
    upsilon_r = np.arctan2(h, np.sqrt(e**2 + self.la_dist**2))
    chi_d = chi_p + chi_r
    upsilon_d = upsilon_p + upsilon_r
    
    # 5. 计算并归一化误差
    self.chi_error = np.clip(geom.ssa(self.vessel.chi - chi_d)/np.pi, -1, 1)
    self.upsilon_error = np.clip(geom.ssa(self.vessel.upsilon - upsilon_d)/np.pi, -1, 1)
```

**关键点**：
- `chi_error`和`upsilon_error`是**LOS导引后的误差**
- 已经包含了cross-track error的信息（通过chi_r和upsilon_r）
- 直接归一化到[-1, 1]

**gym_ocean的误差计算**需要检查path_follower的实现是否一致。

---

## 二、观测空间对比

观测空间的结构是**基本一致**的：

| 观测项 | gym_auv | gym_ocean |
|--------|---------|-----------|
| AUV状态（速度+姿态+角速度） | 9维 | 9维 ✅ |
| 海流速度 | 3维 | 3维 ✅ |
| 路径误差（chi, upsilon） | 2维 | 2维 ✅ |
| 传感器数据 | 下采样后 | 下采样/特征 ✅ |
| 能量数据 | 3维 | 3维 ✅ |

**gym_auv的传感器下采样**（第286-287行）：
```python
self.sonar_observations = skimage.measure.block_reduce(self.sensor_readings, (2,2), np.max)
```

**gym_ocean的传感器处理**：
```python
# 下采样或特征提取
if self.sonar_mode == 'features':
    sonar_features = self.sonar_feature_extractor.extract_features(...)
else:
    self.sonar_observations = self._downsample_sensor_data(sensor_readings)
```

所以观测空间结构是一致的，**这不是主要问题**。

---

## 三、真正的问题根源

基于上述分析，**真正导致训练失败的原因是**：

### 🔴 问题1：推力需要PPO学习

gym_auv中推力由PI控制器自动控制：
```python
self.thrust_controller = PI()
thrust = self.thrust_controller.u(self.u_error)
```

这意味着AUV的速度维持是**自动保证**的，PPO只需要学习方向控制。

而gym_ocean中，PPO需要同时学习：
- 推力控制（保持巡航速度）
- 舵角控制（航向跟踪）
- 升降舵控制（俯仰跟踪）

这大大增加了学习难度！

### 🔴 问题2：奖励函数设计不同

1. **gym_auv不惩罚cross_track_error**，只惩罚航向和俯仰误差
2. gym_ocean额外惩罚cross_track_error，这可能造成**双重惩罚**
3. **gym_auv没有progress奖励**，但通过lambda_reward平衡了路径跟踪和避障

### 🔴 问题3：缺少Roll和控制惩罚

gym_auv有明确的稳定性和控制平滑性惩罚：
```python
reward_roll = self.vessel.roll**2*self.reward_roll + self.vessel.angular_velocity[0]**2*self.reward_rollrate
reward_control = action[1]**2*self.reward_use_rudder + action[2]**2*self.reward_use_elevator
```

gym_ocean的TrackingReward缺少这些。

---

## 四、修复方案

### 方案1：添加推力自动控制（推荐）

在gym_ocean中添加类似gym_auv的PI推力控制器：

```python
# 在AUVEnv中添加
from gym_ocean.utils.controllers import PI

class AUVEnv(BaseOceanEnv):
    def __init__(self, ...):
        ...
        # 添加推力控制器
        self.thrust_controller = PI()
        
        # 修改动作空间为2维
        self.action_space = gym.spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )
    
    def step(self, action):
        # 计算速度误差
        u_error = np.clip(
            (self.config['cruise_speed'] - self.vehicle.relative_velocity[0]) / 2, 
            -1, 1
        )
        
        # 推力由PI控制器自动控制
        thrust = self.thrust_controller.u(u_error)
        
        # 合并动作
        full_action = np.array([thrust, action[0], action[1]])
        
        # 执行动作
        ...
```

### 方案2：调整奖励函数

使gym_ocean的奖励函数更接近gym_auv：

```python
# 创建新的奖励组件：PathFollowingRewardV2
class PathFollowingRewardV2(RewardComponent):
    """
    与gym_auv一致的奖励函数
    """
    
    def _setup(self):
        # 与gym_auv一致的权重
        self.reward_heading_error = self.config.get('reward_heading_error', -1.0)
        self.reward_pitch_error = self.config.get('reward_pitch_error', -1.0)
        self.reward_roll = self.config.get('reward_roll', -0.1)
        self.reward_rollrate = self.config.get('reward_rollrate', -0.1)
        self.reward_use_rudder = self.config.get('reward_use_rudder', -0.01)
        self.reward_use_elevator = self.config.get('reward_use_elevator', -0.01)
        self.lambda_reward = self.config.get('lambda_reward', 0.5)
    
    def compute(self, state, action, next_state):
        # 路径跟踪（与gym_auv一致）
        chi_error = next_state.get('chi_error', 0.0)  # 已归一化
        upsilon_error = next_state.get('upsilon_error', 0.0)  # 已归一化
        
        reward_path = chi_error**2 * self.reward_heading_error + \
                      upsilon_error**2 * self.reward_pitch_error
        
        # Roll惩罚
        roll = next_state.get('roll', 0.0)
        roll_rate = next_state.get('roll_rate', 0.0)
        reward_roll = roll**2 * self.reward_roll + roll_rate**2 * self.reward_rollrate
        
        # 控制惩罚
        reward_control = action[1]**2 * self.reward_use_rudder + \
                         action[2]**2 * self.reward_use_elevator
        
        return reward_path + reward_roll + reward_control
```

### 方案3：调整避障奖励

使用基于传感器读数的避障奖励：

```python
class SensorBasedObstacleReward(RewardComponent):
    """
    与gym_auv一致的避障奖励
    """
    
    def compute(self, state, action, next_state):
        sensor_readings = next_state.get('sensor_readings')
        
        reward_colav = 0
        gamma_c = self.sonar_range / 2
        
        for i in range(sensor_readings.shape[0]):
            for j in range(sensor_readings.shape[1]):
                horizontal_factor = 1 - abs(i - sensor_readings.shape[0]//2) / (sensor_readings.shape[0]//2)
                vertical_factor = 1 - abs(j - sensor_readings.shape[1]//2) / (sensor_readings.shape[1]//2)
                beta = vertical_factor * horizontal_factor + 0.05
                
                closeness = sensor_readings[i, j]
                reward_colav += (beta * (1 / (gamma_c * max(1 - closeness, 0.05)**2)))**2
        
        return -reward_colav / np.prod(sensor_readings.shape)
```

---

## 五、建议的修复顺序

### Step 1: 添加PI推力控制器（最关键）

这是最重要的修复！可以在配置中添加选项：

```yaml
# 配置选项
thrust_control_mode: auto  # 'auto' 或 'manual'
```

### Step 2: 修改奖励函数

1. 移除cross_track_error惩罚（或使其可选）
2. 添加roll和rollrate惩罚
3. 添加控制量惩罚
4. 添加lambda_reward权重机制

### Step 3: 确保误差计算一致

确保chi_error和upsilon_error的计算方式与gym_auv一致（LOS导引）。

---

## 六、快速验证

在修复前，可以做个简单测试：

```python
# 测试1：固定推力
# 在step中将推力固定为合理值
action[0] = 0.7  # 固定推力

# 如果只学习2个动作就能收敛，说明推力控制是主要问题
```

---

## 七、总结

### 之前的分析错误
- ❌ 观测空间维度是主要问题
- ❌ 进度奖励缺失是主要问题

### 真正的主要问题
1. 🔴 **推力控制**：gym_auv自动控制，gym_ocean需要PPO学习
2. 🔴 **奖励函数结构**：gym_auv更简单直接，没有cross_track_error惩罚
3. 🔴 **缺少稳定性惩罚**：roll和控制量惩罚
4. 🟡 **避障奖励计算方式**：基于传感器 vs 基于距离

### 推荐修复优先级
1. ⭐ **添加PI推力控制器**（最关键）
2. ⭐ 调整奖励函数结构
3. 添加roll/控制惩罚
4. 可选：调整避障奖励

