# PathFollowing 任务规范

**日期**: 2025-12-10  
**版本**: 1.0  
**状态**: 已实现

## 1. 任务概述

### 1.1 任务定义

PathFollowing（路径跟踪）是 AUV 最基础的导航任务。目标是让 AUV 沿着预定义的 3D 路径航行，同时避开障碍物，最终到达目标点。

### 1.2 任务目标

- **主目标**: 最小化路径跟踪误差（航向误差 + 俯仰误差）
- **次目标**: 避开障碍物
- **终止条件**: 到达最后一个航路点

### 1.3 成功/失败条件

| 条件 | 类型 | 描述 |
|------|------|------|
| 到达终点 | terminated=True | 所有航路点均已通过 |
| 碰撞 | truncated=True | 与障碍物或海底发生碰撞 |
| 路径偏离 | truncated=True | cross_track_error > max_cross_track_error |
| 超时 | truncated=True | total_steps >= max_steps |
| 奖励过低 | truncated=True | cumulative_reward < min_reward |

---

## 2. 文件结构

```
gym_ocean/envs/path_following/
├── __init__.py                    # 模块导出
├── env.py                         # PathFollowingEnv 环境类
├── rewards.py                     # PathFollowingReward 奖励计算
└── navigation/
    ├── __init__.py                # 导航模块导出
    ├── path3d.py                  # Path3D 路径插值（QPMI）
    ├── path_follower.py           # PathFollower 跟踪控制器
    ├── waypoint_generator.py      # 航点生成器
    └── waypoint_manager.py        # WaypointManager 航点管理
```

---

## 3. 核心组件

### 3.1 PathFollowingEnv

主环境类，继承自 `BaseAUVEnv`。

```python
class PathFollowingEnv(BaseAUVEnv):
    task_name = 'path_following'
```

#### 3.1.1 初始化参数

从 `EnvConfig` 读取：

| 参数 | 来源 | 默认值 | 说明 |
|------|------|--------|------|
| `max_cross_track_error` | task_config | 15.0 | 最大横向误差（米），超过则截断 |
| `goal_threshold` | task_config | 5.0 | 目标接受阈值（米） |
| `acceptance_radius` | navigation.waypoint_acceptance | 1.0 | 航点接受半径（米） |

#### 3.1.2 关键方法

| 方法 | 功能 |
|------|------|
| `_task_reset()` | 重置路径跟踪状态，初始化 WaypointManager |
| `_task_step()` | 更新路径进度，计算跟踪误差 |
| `_build_task_state()` | 构建任务状态字典 |
| `_compute_reward()` | 计算加权奖励 |
| `_is_terminated()` | 检查是否到达终点 |
| `_is_truncated()` | 检查是否碰撞或偏离 |

### 3.2 PathFollower

路径跟踪控制器，使用 Lookahead 制导律。

```python
class PathFollower:
    def __init__(self, lookahead_distance=10.0, cruise_speed=1.5):
        ...
```

#### 3.2.1 计算流程

```
1. 获取当前进度 u = path.get_closest_u(position)
2. 获取路径点 P(u) 和方向角 (χ_p, υ_p)
3. 计算 Serret-Frenet 坐标系下的位置误差
   - cross_track_error (e): 横向误差
   - altitude_error (h): 高度误差
4. 计算制导指令
   - χ_d = χ_p + arctan(-e / L_a)
   - υ_d = υ_p + arctan(h / sqrt(e² + L_a²))
5. 计算误差
   - heading_error = ssa(ψ - χ_d)
   - pitch_error = ssa(θ - υ_d)
```

#### 3.2.2 输出变量

| 变量 | 符号 | 范围 | 说明 |
|------|------|------|------|
| `cross_track_error` | e | (-∞, +∞) | 横向偏离（米） |
| `altitude_error` | h | (-∞, +∞) | 高度偏离（米） |
| `heading_error` | χ_err | [-π, π] | 航向误差（弧度） |
| `pitch_error` | υ_err | [-π, π] | 俯仰误差（弧度） |
| `speed_error` | u_err | [-1, 1] | 速度误差（归一化） |

### 3.3 WaypointManager

航点管理器，跟踪航点通过状态。

```python
class WaypointManager:
    def __init__(self, waypoints, acceptance_radius=5.0):
        ...
```

#### 3.3.1 功能

- 跟踪当前目标航点索引
- 检测航点通过（距离 < acceptance_radius）
- 计算到终点的距离
- 判断是否完成任务

---

## 4. 奖励系统

### 4.1 奖励结构

采用**两级权重**系统：

```
┌─────────────────────────────────────────────────────────────────┐
│                  PathFollowingReward.compute()                   │
│  返回 6 个原始组件:                                               │
│  - tracking          路径跟踪（cross_track + heading + pitch）    │
│  - completion        到达终点奖励（默认不启用）                    │
│  - smoothness        动作平滑度                                  │
│  - energy            能耗效率                                    │
│  - roll_stability    姿态稳定性                                  │
│  - obstacle_avoidance 避障惩罚                                   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                PathFollowingEnv._compute_reward()                │
│  total = Σ (reward_weights[name] × raw_component[name])          │
│  只计算 rewards 列表中启用的组件                                   │
└─────────────────────────────────────────────────────────────────┘
```

### 4.2 奖励公式

#### 4.2.1 tracking（路径跟踪）

```
r_tracking = -e² × k_cross_track 
           - χ_err² × k_heading 
           - υ_err² × k_pitch 
           + Δprog × k_progress
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| k_cross_track | 1.0 | 横向误差权重 |
| k_heading | 2.0 | 航向误差权重 |
| k_pitch | 2.0 | 俯仰误差权重 |
| k_progress | 5.0 | 进度奖励权重 |

#### 4.2.2 completion（完成奖励）

```
r_completion = completion_bonus  if reached_goal else 0
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| completion_bonus | 100.0 | 到达终点奖励 |

#### 4.2.3 smoothness（动作平滑度）

```
r_smoothness = -‖action - last_action‖ × k_smoothness 
             - ‖action‖² × k_control_efficiency
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| k_smoothness | 0.1 | 动作变化惩罚 |
| k_control_efficiency | 0.05 | 控制量惩罚 |

#### 4.2.4 energy（能耗效率）

```
r_energy = energy_monitor.calculate_energy_reward()
```

由 `EnergyMonitor` 组件计算，基于功率消耗和效率。

#### 4.2.5 roll_stability（姿态稳定性）

```
r_stability = -(roll² + pitch²) × k_attitude 
            - ω_yaw² × k_yaw_rate
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| k_attitude | 0.1 | 姿态惩罚 |
| k_yaw_rate | 0.05 | 偏航率惩罚 |

#### 4.2.6 obstacle_avoidance（避障惩罚）

```
r_obstacle = -Σ(β × (1/(γ_c × (1-closeness)²))²) / Σβ
```

基于声纳传感器读数，距离越近惩罚越大。前方权重高于侧方。

| 参数 | 默认值 | 说明 |
|------|--------|------|
| sonar_range | 25.0 | 声纳探测范围（米） |
| sensor_span | [140, 140] | 扫描角度（度） |
| sensor_suite | [15, 15] | 传感器阵列尺寸 |

### 4.3 总奖励计算

```python
total = Σ (reward_weights[name] × r_name)  for name in enabled
```

默认权重（`defaults.yaml`）：

```yaml
reward_weights:
  tracking: 0.6
  obstacle_avoidance: 0.4
  roll_stability: 1.0
  smoothness: 0.1
  energy: 1.0
  completion: 1.0
```

---

## 5. 状态空间

### 5.1 任务状态 (state_dict)

由 `_build_task_state()` 构建：

| 键 | 类型 | 说明 |
|----|------|------|
| `progress` | float | 路径进度 u (0 ~ path_length) |
| `path_length` | float | 路径总长度（米） |
| `cross_track_error` | float | 横向误差（米） |
| `heading_error` | float | 航向误差（弧度） |
| `pitch_error` | float | 俯仰误差（弧度） |
| `chi_error` | float | 归一化航向误差 [-1, 1] |
| `upsilon_error` | float | 归一化俯仰误差 [-1, 1] |
| `reached_goal` | bool | 是否到达终点 |
| `goal_distance` | float | 到终点距离（米） |

### 5.2 观测空间

默认使用基类观测（14维状态 + 64维声纳 = 78维），无额外任务观测。

---

## 6. 动作空间

取决于 `thrust_mode` 配置：

| 模式 | 维度 | 范围 | 说明 |
|------|------|------|------|
| auto | 2D | [-1,1]² | [舵角, 升降舵]，推力由 PI 控制器自动 |
| manual | 3D | [0,1]×[-1,1]² | [推力, 舵角, 升降舵] |

---

## 7. 配置

### 7.1 默认配置 (defaults.yaml)

```yaml
task: path_following

navigation:
  lookahead_distance: 3.0
  cruise_speed: 1.5
  waypoint_acceptance: 1.0

task_config:
  max_cross_track_error: 15.0
  goal_threshold: 5.0

rewards:
  - tracking
  - obstacle_avoidance
  - roll_stability
  - smoothness
  - energy

reward_weights:
  tracking: 0.6
  obstacle_avoidance: 0.4
  roll_stability: 1.0
  smoothness: 0.1
  energy: 1.0
  completion: 1.0

reward_configs:
  tracking:
    k_cross_track: 1.0
    k_heading: 2.0
    k_pitch: 2.0
    k_progress: 5.0
    k_smoothness: 0.1
    k_control_efficiency: 0.05
    k_attitude: 0.1
    k_yaw_rate: 0.05
    completion_bonus: 100.0

  obstacle_avoidance:
    sonar_range: 25
    sensor_span: [140, 140]
    sensor_suite: [15, 15]
```

### 7.2 任务预设 (path_following/default.yaml)

```yaml
task: path_following

task_config:
  max_cross_track_error: 15.0
  goal_threshold: 5.0

reward_configs:
  tracking:
    k_cross_track: 0.0001  # 较小的 cross_track 权重
    k_heading: 1.0
    k_pitch: 1.0
    k_progress: 0.0        # 不使用进度奖励

world:
  path:
    type: curved
    n_waypoints: 5
  obstacles: sparse
  ocean: calm
```

---

## 8. 使用示例

### 8.1 基本使用

```python
import gymnasium as gym
from gym_ocean.config import load_env_config

# 加载配置
config = load_env_config('path_following/default')

# 创建环境
env = gym.make('Ocean-PathFollowing-v0', env_config=config)

# 运行一个 episode
obs, info = env.reset()
done = False
while not done:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

env.close()
```

### 8.2 自定义奖励权重

```python
config = load_env_config(
    task='path_following',
    reward_weights={
        'tracking': 1.0,
        'obstacle_avoidance': 0.0,  # 禁用避障
        'smoothness': 0.0,
        'energy': 0.0,
    },
    reward_configs={
        'tracking': {
            'k_progress': 0.0,  # 禁用进度奖励
        }
    }
)
```

### 8.3 模拟原始 gym-auv 行为

```python
# 禁用扩展功能，接近原始 gym-auv 行为
config = load_env_config(
    task='path_following',
    reward_configs={
        'tracking': {
            'k_cross_track': 0.0,  # 原始版本无 cross_track
            'k_progress': 0.0,     # 原始版本无 progress
            'completion_bonus': 0.0,  # 原始版本无 completion
        }
    },
    reward_weights={
        'smoothness': 0.0,
        'energy': 0.0,
    }
)
```

---

## 9. 与原始 gym-auv 的差异

| 特性 | 原始 gym-auv | 当前 gym_ocean |
|------|-------------|---------------|
| cross_track_error | 无 | 有 (k_cross_track) |
| progress 奖励 | 无 | 有 (k_progress) |
| completion 奖励 | 无 | 有 (completion_bonus) |
| energy 奖励 | 无 | 有 |
| smoothness 奖励 | 无 | 有 |
| 权重结构 | lambda_reward | reward_weights |
| 组件控制 | 固定 | 可配置 (rewards 列表) |

通过适当配置，可以完全复现原始行为。

---

## 10. 扩展与调优建议

### 10.1 奖励调优

1. **纯路径跟踪**: 设置 `k_cross_track=0`, `k_progress=0`, 只保留 heading/pitch
2. **强调避障**: 增大 `obstacle_avoidance` 权重
3. **能效优先**: 增大 `energy` 权重，减小其他权重

### 10.2 难度调节

| 难度 | 配置建议 |
|------|---------|
| 初学者 | path: straight, obstacles: none, ocean: calm |
| 中级 | path: curved, obstacles: sparse, ocean: mild |
| 高级 | path: random, obstacles: dense, ocean: strong |
| 专家 | + 移动障碍物, + 涡流 |

### 10.3 训练提示

1. 先在简单场景训练，逐步增加难度
2. 监控 `raw_*` 和 `weighted_*` 奖励组件，分析行为
3. 使用 `info['waypoints']` 跟踪航点进度
