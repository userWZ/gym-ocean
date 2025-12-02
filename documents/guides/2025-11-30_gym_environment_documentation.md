# AUV PathColav3d Gym环境完整解析文档

## 📖 目录
1. [环境概述](#环境概述)
2. [奖励函数详解](#奖励函数详解)
3. [观测空间](#观测空间)
4. [动作空间](#动作空间)
5. [环境动力学](#环境动力学)
6. [场景配置](#场景配置)
7. [使用示例](#使用示例)
8. [API参考](#api参考)

---

## 🎯 环境概述

**PathColav3d-v0** 是一个用于训练自主水下航行器(AUV)进行3D路径跟踪和避障的强化学习环境。该环境基于OpenAI Gym接口，提供了完整的6自由度AUV仿真，包含海流扰动、障碍物避障和能耗优化等功能。

### 核心特性
- **6自由度AUV动力学模型**: 完整的位置、姿态和速度仿真
- **3D路径跟踪**: 支持复杂3D路径的跟踪任务
- **动态障碍物避障**: 基于声纳传感器的实时避障
- **海流建模**: 模拟真实海洋环境中的海流扰动
- **能耗优化**: 集成功率消耗模型和能效评估
- **多场景训练**: 5个渐进难度级别的训练场景

### 环境注册
```python
import gymnasium as gym
import gym_auv

# 创建环境实例
env = gym.make('PathColav3d-v0')
```

---

## 🎁 奖励函数详解

### 奖励函数组成

环境的奖励函数由五个主要组件构成，旨在平衡多个控制目标：

```python
def step_reward(self, obs, action):
    """
    综合奖励函数：
    R_total = λ·R_path + (1-λ)·R_colav + R_roll + R_control + R_energy
    """
    # 1. 路径跟踪奖励
    reward_path_following = self.chi_error**2 * self.reward_heading_error + \
                           self.upsilon_error**2 * self.reward_pitch_error

    # 2. 避障奖励
    reward_collision_avoidance = self.penalize_obstacle_closeness()

    # 3. 稳定性奖励
    reward_roll = self.vessel.roll**2 * self.reward_roll + \
                  self.vessel.angular_velocity[0]**2 * self.reward_rollrate

    # 4. 控制输入惩罚
    reward_control = action[0]**2 * self.reward_use_thrust + \
                    action[1]**2 * self.reward_use_rudder + \
                    action[2]**2 * self.reward_use_elevator

    # 5. 能量效率奖励
    reward_energy = self.calculate_energy_reward()

    # 综合奖励
    step_reward = self.lambda_reward * reward_path_following + \
                  (1 - self.lambda_reward) * reward_collision_avoidance + \
                  reward_roll + reward_control + reward_energy
```

### 1. 路径跟踪奖励 (Path Following Reward)

**目标**: 激励AUV紧密跟踪预定路径

**计算公式**:
```python
R_path = χ_error² × k_heading + υ_error² × k_pitch
```

**参数说明**:
- `χ_error`: 航向误差，归一化到[-1,1]
- `υ_error`: 俯仰角误差，归一化到[-1,1]
- `k_heading`: 航向误差惩罚系数 (默认: -2.0)
- `k_pitch`: 俯仰角误差惩罚系数 (默认: -2.0)

**特点**:
- 使用平方误差，对大误差给予更重惩罚
- 同时考虑水平和垂直方向的跟踪精度
- 误差越小，惩罚越轻，奖励越高

### 2. 避障奖励 (Collision Avoidance Reward)

**目标**: 避免与障碍物碰撞，维持安全距离

**计算公式**:
```python
def penalize_obstacle_closeness(self):
    reward_colav = 0
    γ_c = self.sonar_range / 2  # 参考距离
    ε = 0.05  # 避免除零

    for each sensor direction (i, j):
        β = direction_weight(i, j)  # 方向权重
        distance = self.sensor_readings[j, i]  # 传感器读数

        # 距离越近惩罚越大
        reward_colav += (β * (1 / (γ_c * max(1 - distance, ε)²)))²
```

**特点**:
- 基于声纳传感器阵列实时计算
- 不同方向的障碍物有不同权重（前方权重更高）
- 非线性惩罚：距离减半，惩罚增加4倍
- 考虑了传感器的有限范围和精度

### 3. 稳定性奖励 (Stability Reward)

**目标**: 保持AUV姿态稳定，避免过度横摇

**计算公式**:
```python
R_roll = φ² × k_roll + p² × k_rollrate
```

**参数说明**:
- `φ`: 横滚角 (roll angle)
- `p`: 横滚角速度 (roll rate)
- `k_roll`: 横滚角惩罚系数 (默认: -0.1)
- `k_rollrate`: 横滚角速度惩罚系数 (默认: -0.01)

**原理**:
- 水下航行器通常需要保持相对稳定的姿态
- 过度横摇会影响传感器精度和乘员舒适度
- 同时惩罚角度和角速度，确保平滑控制

### 4. 控制输入惩罚 (Control Effort Penalty)

**目标**: 鼓励节能和平滑的控制策略

**计算公式**:
```python
R_control = T² × k_thrust + δ_r² × k_rudder + δ_e² × k_elevator
```

**参数说明**:
- `T`: 推力输入 [0,1]
- `δ_r`: 方向舵角 [-1,1]
- `δ_e`: 升降舵角 [-1,1]
- `k_thrust`: 推力使用惩罚 (默认: -0.1)
- `k_rudder`: 舵角使用惩罚 (默认: -0.1)
- `k_elevator`: 升降舵使用惩罚 (默认: -0.1)

**作用**:
- 防止控制器过度使用执行器
- 鼓励能效优化
- 促进控制策略的平滑性

### 5. 能量效率奖励 (Energy Efficiency Reward)

**目标**: 优化能耗，延长续航时间

**计算公式**:
```python
def calculate_energy_reward(self):
    # 功率消耗惩罚
    power_penalty = (P_current / 100.0)² × k_energy

    # 能效奖励：路径进度 / 能耗
    efficiency_reward = (path_progress / total_energy) × k_efficiency

    return efficiency_reward - power_penalty
```

**参数说明**:
- `P_current`: 当前功率消耗 (W)
- `k_energy`: 能耗惩罚系数 (默认: 0.1)
- `k_efficiency`: 能效奖励系数 (默认: 0.2)
- `path_progress`: 路径完成进度 [0,1]
- `total_energy`: 累积能量消耗 (J)

**创新点**:
- 首次在AUV路径跟踪中集成能效优化
- 平衡即时功率和累积能耗
- 考虑任务进度与能耗的权衡

### 奖励权重配置

```python
# 默认奖励权重配置
REWARD_CONFIG = {
    # 主要目标权重
    'lambda_reward': 0.8,  # 路径跟踪 vs 避障的权重比例

    # 路径跟踪惩罚系数
    'reward_heading_error': -2.0,
    'reward_pitch_error': -2.0,

    # 稳定性惩罚系数
    'reward_roll': -0.1,
    'reward_rollrate': -0.01,

    # 控制输入惩罚系数
    'reward_use_thrust': -0.1,
    'reward_use_rudder': -0.1,
    'reward_use_elevator': -0.1,

    # 能量相关系数
    'energy_penalty_coeff': 0.1,
    'efficiency_reward_coeff': 0.2,

    # 终止条件
    'min_reward': -50.0,  # 最小奖励阈值
    'max_t_steps': 2000,  # 最大时间步数
}
```

---

## 👁️ 观测空间

环境提供252维的观测向量，包含AUV状态、环境信息和传感器数据：

### 观测空间结构

```python
observation_space = gym.spaces.Box(
    low=-1.0, high=1.0,
    shape=(252,),
    dtype=np.float32
)
```

### 观测向量组成

#### 1. AUV运动状态 (12维: obs[0:12])

| 索引 | 变量 | 描述 | 归一化范围 | 原始单位 |
|------|------|------|------------|-----------|
| 0 | u | 前向速度 | [-1, 1] | ±2 m/s |
| 1 | v | 横向速度 | [-1, 1] | ±0.3 m/s |
| 2 | w | 垂直速度 | [-1, 1] | ±0.3 m/s |
| 3 | φ | 横滚角 | [-1, 1] | ±π rad |
| 4 | θ | 俯仰角 | [-1, 1] | ±π rad |
| 5 | ψ | 航向角 | [-1, 1] | ±π rad |
| 6 | p | 横滚角速度 | [-1, 1] | ±1.2 rad/s |
| 7 | q | 俯仰角速度 | [-1, 1] | ±0.4 rad/s |
| 8 | r | 偏航角速度 | [-1, 1] | ±0.4 rad/s |
| 9 | ν_c_north | 海流北向分量 | [-1, 1] | ±1 m/s |
| 10 | ν_c_east | 海流东向分量 | [-1, 1] | ±1 m/s |
| 11 | ν_c_down | 海流垂向分量 | [-1, 1] | ±1 m/s |

#### 2. 路径跟踪误差 (2维: obs[12:14])

| 索引 | 变量 | 描述 | 范围 |
|------|------|------|------|
| 12 | χ_error | 航向误差 | [-1, 1] |
| 13 | υ_error | 俯仰角误差 | [-1, 1] |

#### 3. 声纳传感器数据 (237维: obs[14:251])

- **传感器配置**: 15×15 = 225个传感器 + 12个填充
- **扫描范围**:
  - 水平: ±60° (120°总视角)
  - 垂直: ±20° (40°总视角)
- **检测距离**: 0-15米
- **数据格式**: 归一化距离值 [0, 1]
  - 0: 障碍物在传感器前端 (距离=0)
  - 1: 无障碍物检测 (距离≥最大范围)

```python
# 传感器数据重构
sensor_data = obs[14:251].reshape(15, 15)
# sensor_data[i, j] 表示方向(i, j)的归一化距离
```

#### 4. 能量状态 (3维: obs[251:254])

| 索引 | 变量 | 描述 | 归一化方法 |
|------|------|------|-----------|
| 251 | P_current | 当前功率消耗 | P/100.0 |
| 252 | E_total | 累积能耗 | E/10000.0 |
| 253 | η_energy | 能量效率 | 进度/能耗比 |

### 观测数据获取示例

```python
obs, info = env.reset()

# 解析不同类型的观测数据
auv_state = obs[0:12]          # AUV运动状态
current_state = obs[9:12]      # 海流状态
path_errors = obs[12:14]       # 路径跟踪误差
sensor_data = obs[14:251]      # 声纳数据
energy_state = obs[251:254]    # 能量状态

# 声纳数据可视化
import matplotlib.pyplot as plt
sonar_image = sensor_data.reshape(15, 15)
plt.imshow(sonar_image, cmap='hot', origin='lower')
plt.title('Sonar Sensor Readings')
plt.xlabel('Horizontal Angle')
plt.ylabel('Vertical Angle')
plt.colorbar(label='Normalized Distance')
plt.show()
```

---

## 🎮 动作空间

环境接受3维连续动作向量，直接控制AUV的推进系统：

### 动作空间定义

```python
action_space = gym.spaces.Box(
    low=np.array([0, -1, -1], dtype=np.float32),
    high=np.array([1, 1, 1], dtype=np.float32),
    dtype=np.float32
)
```

### 动作向量组成

| 索引 | 控制量 | 描述 | 范围 | 物理意义 |
|------|---------|------|------|----------|
| 0 | T | 主推力 | [0, 1] | 推进器推力比例 |
| 1 | δ_r | 方向舵角 | [-1, 1] | 水平转向控制 |
| 2 | δ_e | 升降舵角 | [-1, 1] | 垂直转向控制 |

### 控制映射关系

```python
def apply_action(self, action):
    """将归一化动作映射到物理控制量"""

    # 推力映射 [0,1] -> [0, T_max]
    thrust = action[0] * self.max_thrust  # T_max = 100N

    # 舵角映射 [-1,1] -> [±δ_max]
    rudder_angle = action[1] * self.max_rudder_angle    # δ_max = 30°
    elevator_angle = action[2] * self.max_elevator_angle # δ_max = 15°

    # 应用控制输入到AUV动力学
    self.vessel.apply_control(thrust, rudder_angle, elevator_angle)
```

### 动作约束和安全限制

```python
# 动作裁剪确保安全范围
action = np.clip(action,
                 low=np.array([0, -1, -1]),
                 high=np.array([1, 1, 1]))

# 动作平滑性检查
if len(self.past_actions) > 0:
    action_derivative = (action - self.past_actions[-1]) / self.step_size
    # 可添加动作变化率限制
```

### 动作策略示例

```python
# 示例1: 直线前进
action_straight = np.array([0.5, 0.0, 0.0])  # 50%推力，无转向

# 示例2: 右转上升
action_turn_up = np.array([0.7, 0.3, -0.2])  # 70%推力，右转，上升

# 示例3: 紧急制动
action_brake = np.array([0.0, 0.0, 0.0])     # 无推力，等待阻力减速

# 示例4: 最大机动
action_max_maneuver = np.array([1.0, 1.0, 1.0])  # 最大推力和舵角
```

---

## ⚙️ 环境动力学

### AUV动力学模型

环境使用完整的6自由度刚体动力学模型：

```python
# 状态向量: η = [x, y, z, φ, θ, ψ]^T (位置和姿态)
#          ν = [u, v, w, p, q, r]^T (线速度和角速度)

# 运动学方程
η̇ = J(η) * ν

# 动力学方程
M * ν̇ + C(ν) * ν + D(ν) * ν + g(η) = τ + τ_current

where:
- M: 惯性矩阵 (包括附加质量)
- C(ν): 科里奥利-向心力矩阵
- D(ν): 阻尼矩阵
- g(η): 重力和浮力矢量
- τ: 控制输入力/力矩
- τ_current: 海流扰动力/力矩
```

### 推进系统模型

```python
class PropulsionSystem:
    def __init__(self):
        self.max_thrust = 100.0  # N
        self.max_rudder_angle = 30.0 * np.pi/180  # rad
        self.max_elevator_angle = 15.0 * np.pi/180  # rad

    def compute_forces_moments(self, action):
        """计算推进系统产生的力和力矩"""
        thrust = action[0] * self.max_thrust
        rudder = action[1] * self.max_rudder_angle
        elevator = action[2] * self.max_elevator_angle

        # 计算推力和舵产生的力/力矩
        forces = self.thrust_model(thrust, rudder, elevator)
        moments = self.moment_model(thrust, rudder, elevator)

        return forces, moments
```

### 海流模型

```python
class CurrentModel:
    """3D海流场模型"""

    def __init__(self, current_type='constant'):
        self.current_type = current_type

    def get_current_velocity(self, position, time):
        """获取指定位置和时间的海流速度"""
        if self.current_type == 'constant':
            return np.array([0.2, 0.1, 0.0])  # 恒定流
        elif self.current_type == 'variable':
            # 时变海流模型
            return self.time_varying_current(position, time)
        elif self.current_type == 'turbulent':
            # 湍流模型
            return self.turbulent_current(position, time)
```

### 传感器模型

```python
class SonarSensorArray:
    """声纳传感器阵列模型"""

    def __init__(self, horizontal_beams=15, vertical_beams=15):
        self.horizontal_beams = horizontal_beams
        self.vertical_beams = vertical_beams
        self.max_range = 15.0  # meters
        self.beam_width = 5.0  # degrees

    def update_readings(self, auv_position, auv_attitude, obstacles):
        """更新传感器读数"""
        readings = np.ones((self.vertical_beams, self.horizontal_beams))

        for i, h_angle in enumerate(self.horizontal_angles):
            for j, v_angle in enumerate(self.vertical_angles):
                # 计算射线方向
                ray_direction = self.compute_ray_direction(h_angle, v_angle, auv_attitude)

                # 检测最近障碍物
                distance = self.ray_cast(auv_position, ray_direction, obstacles)

                # 归一化距离
                readings[j, i] = min(distance / self.max_range, 1.0)

        return readings
```

### 能耗模型

```python
class EnergyConsumptionModel:
    """AUV能耗模型"""

    def __init__(self):
        self.base_power = 50.0  # W (基础系统功耗)
        self.propulsion_efficiency = 0.7
        self.control_power_coeff = 10.0  # W per unit control effort

    def compute_power_consumption(self, thrust, control_effort):
        """计算瞬时功率消耗"""

        # 推进功率: P = T * v / η
        propulsion_power = thrust**2 / self.propulsion_efficiency

        # 控制系统功率
        control_power = np.sum(control_effort**2) * self.control_power_coeff

        # 总功率
        total_power = self.base_power + propulsion_power + control_power

        return total_power

    def update_energy_consumption(self, power, dt):
        """更新累积能耗"""
        energy_increment = power * dt  # J
        self.total_energy += energy_increment
        return self.total_energy
```

---

## 🏗️ 场景配置

环境支持5个渐进难度的训练场景，从简单到复杂：

### 场景层次结构

```python
SCENARIOS = {
    'beginner': {
        'obstacles': 0,
        'current_strength': 0.0,
        'path_complexity': 'straight_line',
        'path_length': 50.0,
        'success_threshold': 0.8
    },
    'intermediate': {
        'obstacles': 2,
        'current_strength': 0.1,
        'path_complexity': 'simple_curves',
        'path_length': 75.0,
        'success_threshold': 0.85
    },
    'proficient': {
        'obstacles': 4,
        'current_strength': 0.2,
        'path_complexity': 'complex_3d',
        'path_length': 100.0,
        'success_threshold': 0.9
    },
    'advanced': {
        'obstacles': 6,
        'current_strength': 0.3,
        'path_complexity': 'very_complex',
        'path_length': 125.0,
        'success_threshold': 0.9
    },
    'expert': {
        'obstacles': 10,
        'current_strength': 0.4,
        'path_complexity': 'extreme',
        'path_length': 150.0,
        'success_threshold': 0.95
    }
}
```

### 场景详细配置

#### 1. Beginner (初学者)
- **目标**: 学习基本的路径跟踪
- **环境**: 静水中的直线路径
- **挑战**: 无障碍物，无海流
- **成功标准**: 80%的episodes成功到达终点

#### 2. Intermediate (中级)
- **目标**: 引入简单避障
- **环境**: 弱海流中的简单曲线路径
- **挑战**: 2个静态障碍物
- **成功标准**: 85%的episodes成功

#### 3. Proficient (熟练)
- **目标**: 复杂3D路径跟踪
- **环境**: 中等海流，复杂路径几何
- **挑战**: 4个障碍物，3D机动要求
- **成功标准**: 90%的episodes成功

#### 4. Advanced (高级)
- **目标**: 高密度障碍物场景
- **环境**: 强海流，非常复杂的路径
- **挑战**: 6个障碍物，时变海流
- **成功标准**: 90%的episodes成功

#### 5. Expert (专家)
- **目标**: 极限条件下的导航
- **环境**: 极强海流，极端复杂路径
- **挑战**: 10+个障碍物，湍流条件
- **成功标准**: 95%的episodes成功

### 场景生成器

```python
class ScenarioGenerator:
    """动态场景生成器"""

    def __init__(self, config):
        self.config = config

    def generate_scenario(self, scenario_name):
        """生成指定场景"""
        scenario_config = SCENARIOS[scenario_name]

        # 生成路径
        path = self.generate_path(scenario_config['path_complexity'])

        # 生成障碍物
        obstacles = self.generate_obstacles(
            count=scenario_config['obstacles'],
            path=path
        )

        # 生成海流
        current = self.generate_current(scenario_config['current_strength'])

        # 生成初始状态
        initial_state = self.generate_initial_state(path)

        return ScenarioConfig(
            path=path,
            obstacles=obstacles,
            current=current,
            initial_state=initial_state
        )
```

---

## 💻 使用示例

### 基本使用

```python
import gymnasium as gym
import gym_auv
import numpy as np

# 创建环境
env = gym.make('PathColav3d-v0')

# 重置环境
obs, info = env.reset()
print(f"观测空间维度: {obs.shape}")
print(f"动作空间: {env.action_space}")

# 运行一个episode
total_reward = 0
for step in range(1000):
    # 随机动作策略
    action = env.action_space.sample()

    # 执行动作
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward

    if terminated or truncated:
        print(f"Episode结束，总奖励: {total_reward:.2f}")
        break

env.close()
```

### 训练智能体示例

```python
import stable_baselines3 as sb3
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

# 创建向量化环境
env = make_vec_env('PathColav3d-v0', n_envs=4)

# 创建PPO智能体
model = PPO(
    'MlpPolicy',
    env,
    verbose=1,
    learning_rate=3e-4,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5
)

# 训练模型
model.learn(total_timesteps=1000000)

# 保存模型
model.save("auv_ppo_model")

# 测试训练好的模型
env = gym.make('PathColav3d-v0')
obs, _ = env.reset()

for _ in range(1000):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        obs, _ = env.reset()
```

### 自定义配置示例

```python
from config import get_default_config

# 获取默认配置
config = get_default_config()

# 修改奖励权重
config['reward_heading_error'] = -3.0  # 增加航向误差惩罚
config['lambda_reward'] = 0.9         # 更注重路径跟踪
config['energy_penalty_coeff'] = 0.2  # 增加能耗惩罚

# 修改环境参数
config['max_t_steps'] = 3000          # 延长最大时间步
config['sensor_suite'] = [20, 20]     # 增加传感器分辨率
config['sonar_range'] = 20.0          # 增大传感器范围

# 创建自定义环境
from gym_auv.envs import PathColav3d
custom_env = PathColav3d(env_config=config, scenario='proficient')
```

### 数据分析示例

```python
import matplotlib.pyplot as plt
import pandas as pd

class EnvironmentAnalyzer:
    """环境数据分析器"""

    def __init__(self, env):
        self.env = env
        self.episode_data = []

    def run_analysis_episode(self, policy=None):
        """运行分析episode"""
        obs, _ = self.env.reset()
        episode_info = {
            'observations': [obs.copy()],
            'actions': [],
            'rewards': [],
            'positions': [],
            'energy': [],
            'sensor_readings': []
        }

        total_reward = 0
        for step in range(2000):
            if policy is None:
                action = self.env.action_space.sample()
            else:
                action, _ = policy.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = self.env.step(action)

            # 记录数据
            episode_info['observations'].append(obs.copy())
            episode_info['actions'].append(action.copy())
            episode_info['rewards'].append(reward)
            episode_info['positions'].append(self.env.vessel.position.copy())
            episode_info['energy'].append(self.env.total_energy_consumed)
            episode_info['sensor_readings'].append(self.env.sensor_readings.copy())

            total_reward += reward

            if terminated or truncated:
                break

        episode_info['total_reward'] = total_reward
        episode_info['success'] = self.env.success
        self.episode_data.append(episode_info)

        return episode_info

    def plot_trajectory(self, episode_idx=-1):
        """绘制轨迹图"""
        episode = self.episode_data[episode_idx]
        positions = np.array(episode['positions'])

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')

        # 绘制AUV轨迹
        ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
                'b-', linewidth=2, label='AUV Trajectory')

        # 绘制路径
        if self.env.path:
            path_points = [self.env.path(s) for s in np.linspace(0, self.env.path.length, 100)]
            path_points = np.array(path_points)
            ax.plot(path_points[:, 0], path_points[:, 1], path_points[:, 2],
                    'r--', linewidth=2, label='Reference Path')

        # 绘制障碍物
        for obstacle in self.env.obstacles:
            u = np.linspace(0, 2 * np.pi, 50)
            v = np.linspace(0, np.pi, 50)
            x = obstacle.radius * np.outer(np.cos(u), np.sin(v)) + obstacle.position[0]
            y = obstacle.radius * np.outer(np.sin(u), np.sin(v)) + obstacle.position[1]
            z = obstacle.radius * np.outer(np.ones(np.size(u)), np.cos(v)) + obstacle.position[2]
            ax.plot_surface(x, y, z, alpha=0.3, color='red')

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.legend()
        ax.set_title(f'AUV Trajectory - Reward: {episode["total_reward"]:.1f}')
        plt.show()

    def plot_reward_components(self, episode_idx=-1):
        """绘制奖励组成分析"""
        episode = self.episode_data[episode_idx]
        rewards = episode['rewards']

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 总奖励
        axes[0, 0].plot(rewards)
        axes[0, 0].set_title('Total Reward')
        axes[0, 0].set_ylabel('Reward')

        # 能量消耗
        energy = episode['energy']
        axes[0, 1].plot(energy)
        axes[0, 1].set_title('Energy Consumption')
        axes[0, 1].set_ylabel('Energy (J)')

        # 控制输入
        actions = np.array(episode['actions'])
        axes[1, 0].plot(actions[:, 0], label='Thrust')
        axes[1, 0].plot(actions[:, 1], label='Rudder')
        axes[1, 0].plot(actions[:, 2], label='Elevator')
        axes[1, 0].set_title('Control Inputs')
        axes[1, 0].set_ylabel('Action Value')
        axes[1, 0].legend()

        # 传感器数据统计
        sensor_data = np.array(episode['sensor_readings'])
        min_distances = np.min(sensor_data.reshape(len(sensor_data), -1), axis=1)
        axes[1, 1].plot(min_distances)
        axes[1, 1].set_title('Minimum Obstacle Distance')
        axes[1, 1].set_ylabel('Normalized Distance')

        plt.tight_layout()
        plt.show()

# 使用示例
analyzer = EnvironmentAnalyzer(env)
episode_data = analyzer.run_analysis_episode()
analyzer.plot_trajectory()
analyzer.plot_reward_components()
```

---

## 📚 API参考

### 环境类 - PathColav3d

```python
class PathColav3d(gym.Env):
    """3D路径跟踪与避障环境"""

    def __init__(self, env_config: dict, scenario: str = "beginner"):
        """
        初始化环境

        Args:
            env_config: 环境配置字典
            scenario: 场景名称 {'beginner', 'intermediate', 'proficient', 'advanced', 'expert'}
        """

    def reset(self, seed: int = None, options: dict = None) -> Tuple[np.ndarray, dict]:
        """
        重置环境到初始状态

        Args:
            seed: 随机种子
            options: 额外选项

        Returns:
            observation: 初始观测向量 (252,)
            info: 信息字典
        """

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        执行一步环境仿真

        Args:
            action: 动作向量 [thrust, rudder, elevator] shape=(3,)

        Returns:
            observation: 下一步观测向量 (252,)
            reward: 即时奖励
            terminated: 是否因达成目标/失败而终止
            truncated: 是否因超时而截断
            info: 信息字典
        """

    def render(self, mode: str = 'human'):
        """
        渲染环境

        Args:
            mode: 渲染模式 {'human', 'rgb_array'}
        """

    def close(self):
        """关闭环境，释放资源"""
```

### 配置系统

```python
def get_default_config() -> dict:
    """
    获取默认环境配置

    Returns:
        config: 包含所有环境参数的配置字典
    """

def get_scenario_config(scenario: str) -> dict:
    """
    获取特定场景的配置

    Args:
        scenario: 场景名称

    Returns:
        scenario_config: 场景特定配置
    """
```

### 工具函数

```python
def analyze_episode_performance(env: PathColav3d,
                              episode_data: dict) -> dict:
    """
    分析episode性能

    Args:
        env: 环境实例
        episode_data: episode数据

    Returns:
        metrics: 性能指标字典
    """

def visualize_sensor_data(sensor_readings: np.ndarray,
                         save_path: str = None):
    """
    可视化传感器数据

    Args:
        sensor_readings: 传感器读数数组
        save_path: 保存路径（可选）
    """

def export_trajectory_data(env: PathColav3d,
                          filename: str = 'trajectory.csv'):
    """
    导出轨迹数据到CSV文件

    Args:
        env: 环境实例
        filename: 输出文件名
    """
```

### 环境信息

```python
# 环境版本信息
ENVIRONMENT_VERSION = "1.0.0"
SUPPORTED_GYM_VERSION = ">=0.21.0"

# 环境规格
OBSERVATION_SPACE_DIM = 252
ACTION_SPACE_DIM = 3
MAX_EPISODE_STEPS = 2000
PHYSICS_TIMESTEP = 0.1  # seconds

# 性能基准
BASELINE_SUCCESS_RATES = {
    'beginner': 0.95,
    'intermediate': 0.85,
    'proficient': 0.75,
    'advanced': 0.65,
    'expert': 0.55
}
```

---

## 🔍 常见问题解答

### Q1: 如何调整奖励函数的权重？

```python
# 修改配置文件中的奖励权重
config = get_default_config()
config['lambda_reward'] = 0.9  # 增加路径跟踪权重
config['reward_heading_error'] = -3.0  # 增加航向误差惩罚
config['energy_penalty_coeff'] = 0.2  # 增加能耗惩罚

env = PathColav3d(env_config=config)
```

### Q2: 如何添加自定义传感器？

```python
# 在配置中修改传感器参数
config['sensor_suite'] = [20, 20]  # 增加传感器分辨率
config['sensor_span'] = [180, 60]  # 扩大扫描角度
config['sonar_range'] = 25.0       # 增加检测距离
```

### Q3: 如何实现自定义场景？

```python
class CustomScenarioGenerator(ScenarioGenerator):
    def generate_custom_scenario(self):
        # 创建自定义路径
        custom_path = self.create_spiral_path(radius=20, height=30)

        # 添加动态障碍物
        dynamic_obstacles = self.create_moving_obstacles(count=5)

        # 定义复杂海流
        turbulent_current = self.create_turbulent_current()

        return ScenarioConfig(
            path=custom_path,
            obstacles=dynamic_obstacles,
            current=turbulent_current
        )
```

### Q4: 如何优化训练性能？

```python
# 使用向量化环境
from stable_baselines3.common.env_util import make_vec_env

# 并行训练多个环境实例
vec_env = make_vec_env('PathColav3d-v0', n_envs=8)

# 使用GPU加速（如果可用）
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = PPO('MlpPolicy', vec_env, device=device)
```

### Q5: 如何分析训练结果？

```python
# 使用TensorBoard记录训练过程
from stable_baselines3.common.callbacks import TensorboardCallback

callback = TensorboardCallback(log_dir='./logs/')
model.learn(total_timesteps=1000000, callback=callback)

# 查看训练曲线
# tensorboard --logdir ./logs/
```

---

## 📞 技术支持

如需技术支持或报告问题，请参考：

- **项目文档**: `/Users/wangzihao/Projects/auv/documents/`
- **配置文件**: `/Users/wangzihao/Projects/auv/config/`
- **示例代码**: `/Users/wangzihao/Projects/auv/examples/`
- **算法实现**: `/Users/wangzihao/Projects/auv/algorithms/`

## 📄 许可证

本项目采用MIT许可证，详情请参见LICENSE文件。

---

*文档最后更新：2024年9月*
*环境版本：PathColav3d-v1.0.0*