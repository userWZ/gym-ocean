<!-- DEPRECATED: Reflects legacy core/simulation/navigation layout; current code uses gym_ocean/envs + tasks + vehicles paths. Keep for historical reference only. -->
# Gym-Ocean 架构文档

**版本**: 0.2.0
**日期**: 2025-11-29

---

## 1. 目录结构

```
gym_ocean/
├── core/                    # 核心抽象层
│   ├── base_env.py         # BaseOceanEnv 抽象基类
│   ├── task.py             # Task 任务抽象
│   ├── vehicle.py          # Vehicle 载具接口
│   ├── physics_engine.py   # PhysicsEngine 物理引擎接口
│   ├── reward_component.py # RewardComponent 奖励组件系统
│   ├── primary_task.py     # PrimaryTask 主任务系统
│   ├── world_config.py     # WorldConfig 世界配置
│   ├── world_generator.py  # WorldGenerator 世界生成（内部）
│   └── protocols.py        # 类型协议
│
├── simulation/              # 物理仿真引擎
│   ├── physics_engine.py   # AnalyticalPhysicsEngine 实现
│   ├── integrators.py      # ODE 积分器 (Euler, RK4, RK45)
│   └── episode_manager.py  # Episode 生命周期管理
│
├── vehicles/auv/           # AUV 载具模型
│   ├── auv_base.py        # AUV 主类 (6-DOF)
│   ├── auv_config.py      # AUV 配置
│   ├── auv_dynamics.py    # 6-DOF 刚体动力学
│   ├── auv_kinematics.py  # 坐标变换
│   └── auv_actuators.py   # 推进器和舵面
│
├── navigation/             # 导航制导系统
│   ├── path_follower.py   # LOS 路径跟踪
│   ├── trajectory_tracker.py # 轨迹跟踪
│   └── waypoint_manager.py # 航点管理
│
├── environment/            # 海洋环境模型
│   ├── ocean/             # 海流模型
│   │   ├── ocean_environment.py  # 多尺度海洋模型
│   │   └── components/    # 海流组件
│   │       ├── mean_current.py   # 大尺度平均流
│   │       ├── eddy_field.py     # 中尺度涡旋
│   │       └── turbulence.py     # 小尺度湍流
│   └── terrain/           # 海底地形
│
├── envs/                   # Gymnasium 环境
│   ├── auv_env.py         # AUVEnv 主环境类
│   ├── components/        # 环境组件
│   │   ├── observation_manager.py  # 观测管理
│   │   ├── sensor_system.py        # 传感器模拟
│   │   ├── energy_monitor.py       # 能耗监控
│   │   └── constraint_evaluator.py # 约束评估
│   └── wrappers/          # 环境包装器
│       ├── safe_rl_wrapper.py      # Safe RL 包装器
│       └── safe_vec_env.py         # 向量化环境
│
├── rewards/                # 可组合奖励组件
│   ├── tracking.py        # 跟踪奖励
│   ├── obstacle_avoidance.py # 避障奖励
│   ├── energy.py          # 能耗奖励
│   └── smoothness.py      # 平滑奖励
│
├── presets/               # 预设配置
│   ├── curriculum/        # 课程学习
│   ├── benchmarks/        # 基准测试
│   └── safe_rl/           # Safe RL
│
├── objects/               # 领域对象
│   ├── QPMI.py           # 路径插值
│   └── obstacle3d.py     # 3D 障碍物
│
└── config.py              # 默认配置
```

---

## 2. 核心架构

### 2.1 分层设计

```
┌─────────────────────────────────────────────────────────┐
│                    用户接口层                            │
│  AUVEnv / gym.make() / Presets / SafeRLWrapper          │
├─────────────────────────────────────────────────────────┤
│                    任务与奖励层                          │
│  PrimaryTask / RewardComposer / CostComposer            │
├─────────────────────────────────────────────────────────┤
│                    仿真引擎层                            │
│  PhysicsEngine / EpisodeManager / Integrators           │
├─────────────────────────────────────────────────────────┤
│                    载具与环境层                          │
│  AUV / OceanEnvironment / Terrain / Obstacles           │
├─────────────────────────────────────────────────────────┤
│                    导航与传感层                          │
│  PathFollower / TrajectoryTracker / SensorSystem        │
└─────────────────────────────────────────────────────────┘
```

### 2.2 组件关系

```
AUVEnv (主环境)
  │
  ├── AUV (载具)
  │     ├── AUVDynamics (动力学)
  │     ├── AUVKinematics (运动学)
  │     └── AUVActuators (执行器)
  │
  ├── PhysicsEngine (物理引擎)
  │     └── RK45Integrator (积分器)
  │
  ├── PrimaryTask (主任务)
  │     ├── PathFollowingPrimaryTask
  │     ├── HoverPrimaryTask
  │     ├── TrajectoryTrackingPrimaryTask
  │     └── DockingPrimaryTask
  │
  ├── RewardComposer (奖励组合器)
  │     ├── TrackingReward
  │     ├── ObstacleAvoidanceReward
  │     ├── EnergyReward
  │     └── SmoothnessReward
  │
  ├── OceanEnvironment (海洋环境)
  │     ├── MeanCurrent (平均流)
  │     ├── EddyField (涡旋场)
  │     └── Turbulence (湍流)
  │
  ├── Navigation (导航)
  │     ├── PathFollower
  │     ├── TrajectoryTracker
  │     └── WaypointManager
  │
  └── Components (环境组件)
        ├── ObservationManager
        ├── SensorSystem
        ├── EnergyMonitor
        └── ConstraintEvaluator
```

---

## 3. 数据流

```
┌─────────────────────────────────────────────────────────────┐
│ 1. 动作输入 (Agent 输出)                                     │
│    action = [thrust, rudder, elevator] ∈ [0,1] × [-1,1]²    │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. 执行器控制 (AUVActuators)                                 │
│    - 动作饱和与缩放                                          │
│    - 计算力/力矩: τ = [X, Y, Z, K, M, N]                    │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│ 3. 动力学积分 (AUVDynamics)                                  │
│    ν̇ = M⁻¹(τ - Cν - Dν - g)                                 │
│    - M: 质量矩阵 (含附加质量)                                │
│    - C: 科氏力矩阵                                           │
│    - D: 阻尼矩阵                                             │
│    - g: 恢复力                                               │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│ 4. 环境作用 (OceanEnvironment)                              │
│    - 海流速度: V_ocean = f(position, time)                  │
│    - 相对速度: v_rel = v_auv - v_ocean                      │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│ 5. 状态更新                                                  │
│    state = [x, y, z, φ, θ, ψ, u, v, w, p, q, r]             │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│ 6. 任务评估 (PrimaryTask)                                    │
│    - 检查成功/失败条件                                       │
│    - 计算进度                                                │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│ 7. 奖励计算 (RewardComposer)                                 │
│    reward = Σ wᵢ × componentᵢ(state, action, next_state)    │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│ 8. 观测生成 (ObservationManager)                             │
│    obs = [状态, 误差, 输入, 传感器, 能耗, ...]               │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│ 9. 输出                                                      │
│    return (observation, reward, terminated, truncated, info) │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. 状态空间

### 4.1 AUV 状态向量 (12D)

| 索引 | 分量 | 单位 | 坐标系 | 描述 |
|-----|------|-----|-------|------|
| 0-2 | x, y, z | m | NED | 位置 (北-东-地) |
| 3-5 | φ, θ, ψ | rad | 固定 | 欧拉角 (横滚, 俯仰, 偏航) |
| 6-8 | u, v, w | m/s | 体 | 线速度 (纵荡, 横荡, 垂荡) |
| 9-11 | p, q, r | rad/s | 体 | 角速度 (滚转, 俯仰, 偏航) |

### 4.2 观测空间 (~242D)

| 组件 | 维度 | 描述 |
|-----|------|------|
| 状态观测 | 9D | 归一化速度和姿态 |
| 误差观测 | 2D | 跨航误差、高度误差 |
| 输入观测 | 3D | 上一动作 |
| 传感器观测 | 225D | 声纳栅格 (15×15) |
| 海流观测 | 3D | 海流速度 (可选) |

### 4.3 动作空间 (3D)

| 索引 | 分量 | 范围 | 物理量 |
|-----|------|-----|-------|
| 0 | thrust | [0, 1] | 推力 → [0, 100] N |
| 1 | rudder | [-1, 1] | 舵角 → [-30°, 30°] |
| 2 | elevator | [-1, 1] | 升降舵 → [-15°, 15°] |

---

## 5. 任务系统

### 5.1 可用任务

| 任务 | 类 | 描述 |
|-----|-----|------|
| path_following | PathFollowingPrimaryTask | 几何路径跟踪 |
| hover | HoverPrimaryTask | 悬停定点保持 |
| trajectory_tracking | TrajectoryTrackingPrimaryTask | 时间参数化轨迹跟踪 |
| docking | DockingPrimaryTask | 接近并对接目标 |

### 5.2 任务接口

```python
class PrimaryTask:
    def reset(**kwargs) -> Dict           # 初始化
    def step(state: Dict) -> TaskStatus   # 评估一步
    def is_success(state: Dict) -> bool   # 成功条件
    def is_failure(state: Dict) -> bool   # 失败条件
    def get_progress(state: Dict) -> float # 进度 [0, 1]
```

---

## 6. 奖励系统

### 6.1 可用奖励组件

| 组件 | 名称 | 默认权重 | 描述 |
|-----|------|---------|------|
| TrackingReward | tracking | 1.0 | 跨航误差最小化 |
| PositionTrackingReward | position_tracking | 1.0 | 位置跟踪 |
| TrajectoryTrackingReward | trajectory_tracking | 1.0 | 轨迹跟踪 |
| ObstacleAvoidanceReward | obstacle_avoidance | 0.5 | 避障惩罚 |
| SeafloorAvoidanceReward | seafloor_avoidance | - | 海底避障 |
| EnergyReward | energy | 0.1 | 能耗惩罚 |
| SmoothnessReward | smoothness | 0.1 | 控制平滑 |
| SafetyReward | safety | 0.2 | 安全约束 |

### 6.2 组合奖励

```python
env = AUVEnv(
    task='path_following',
    rewards=['tracking', 'obstacle_avoidance', 'energy'],
    reward_weights={'tracking': 1.0, 'obstacle_avoidance': 2.0}
)
```

---

## 7. Safe RL 支持

### 7.1 可用 Cost 组件

| 组件 | 名称 | 描述 |
|-----|------|------|
| CollisionCost | collision | 碰撞 = 1.0 |
| VelocityCost | velocity | 超速惩罚 |
| AttitudeCost | attitude | 姿态限制 |
| DepthCost | depth | 深度限制 |
| EnergyCost | energy | 能耗限制 |

### 7.2 使用方式

```python
from gym_ocean import AUVEnv
from gym_ocean.envs.wrappers import SafeRLWrapper

env = AUVEnv(task='path_following')
safe_env = SafeRLWrapper(
    env,
    costs=['collision', 'velocity', 'attitude'],
    cost_limit=25.0
)

obs, info = safe_env.reset()
obs, reward, terminated, truncated, info = safe_env.step(action)
print(info['cost'])         # 单步 cost
print(info['episode_cost']) # 累计 cost
```

---

## 8. 世界配置

### 8.1 WorldConfig 结构

```python
WorldConfig
  ├── PathConfig      # 路径配置
  │     ├── type: 'random_3d' | 'straight' | 'curved' | 'waypoints'
  │     ├── n_waypoints: int
  │     └── depth_range: tuple
  │
  ├── OceanConfig     # 海洋配置
  │     ├── preset: 'calm' | 'moderate' | 'rough' | 'dynamic'
  │     └── time_varying: bool
  │
  ├── ObstacleConfig  # 障碍物配置
  │     ├── preset: 'none' | 'sparse' | 'dense'
  │     └── moving: bool
  │
  └── TerrainConfig   # 地形配置
        └── preset: 'flat' | 'slope' | 'hills' | 'complex'
```

### 8.2 使用方式

```python
from gym_ocean import WorldConfig

# 简洁创建
config = WorldConfig.create(
    path='curved',
    ocean='moderate',
    obstacles='sparse',
    terrain='flat'
)

# 生成世界
world = config.generate()
```

---

## 9. 预设系统

### 9.1 可用预设

| 类别 | 预设 | 描述 |
|-----|------|------|
| curriculum | level_1 ~ level_5 | 课程学习 |
| benchmarks | path_accuracy | 路径精度基准 |
| benchmarks | hover_stability | 悬停稳定性基准 |
| benchmarks | obstacle_avoidance | 避障基准 |
| benchmarks | energy_efficiency | 能效基准 |
| safe_rl | constrained_navigation | 约束导航 |

### 9.2 使用方式

```python
from gym_ocean import create_env_from_preset, list_presets

# 列出预设
presets = list_presets()

# 从预设创建
env = create_env_from_preset('curriculum/level_3')

# 或使用 AUVEnv.from_preset
env = AUVEnv.from_preset('benchmarks/path_accuracy')
```

---

## 10. 设计模式

| 模式 | 应用 | 描述 |
|-----|------|------|
| Strategy | PrimaryTask | 任务算法可替换 |
| Composition | RewardComposer | 奖励组件组合 |
| Factory | get_primary_task() | 按名称创建对象 |
| Decorator | SafeRLWrapper | 添加 Safe RL 功能 |
| Protocol | Protocols | 结构化类型 |

---

## 11. 快速开始

```python
import gymnasium as gym
from gym_ocean import AUVEnv

# 方式1: gym.make
env = gym.make('Ocean-PathFollowing-v0')

# 方式2: 直接实例化
env = AUVEnv(task='path_following')

# 方式3: 自定义配置
env = AUVEnv(
    task='path_following',
    rewards=['tracking', 'obstacle_avoidance'],
    world=WorldConfig.create(ocean='moderate', obstacles='sparse')
)

# 方式4: 从预设
env = AUVEnv.from_preset('curriculum/level_3')

# 标准 RL 循环
obs, info = env.reset(seed=42)
for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
env.close()
```

---

## 12. 扩展接口

### 12.1 自定义任务

```python
from gym_ocean.core import PrimaryTask

class MyTask(PrimaryTask):
    name = 'my_task'

    def is_success(self, state): ...
    def is_failure(self, state): ...
    def get_progress(self, state): ...
```

### 12.2 自定义奖励

```python
from gym_ocean.core import RewardComponent

class MyReward(RewardComponent):
    name = 'my_reward'
    default_weight = 1.0

    def compute(self, state, action, next_state):
        return -next_state.get('error', 0.0) ** 2
```
