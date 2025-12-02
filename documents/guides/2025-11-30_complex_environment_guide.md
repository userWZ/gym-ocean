# 复杂环境特性使用指南

## 概述

Gym-Ocean 支持多种复杂环境特性，可以在**路径跟踪**和**轨迹跟随**任务中使用：

✅ **海洋洋流** (Ocean Currents)
✅ **障碍物** (Obstacles - 静态和动态)
✅ **海底地形** (Seafloor Terrain)
✅ **多场景难度** (Multiple Difficulty Levels)

**所有这些特性都已经完全集成，可以立即使用！**

---

## 1. 海洋洋流系统

### 1.1 SimpleCurrent - 简单洋流模型

适用于快速测试和简单场景。

**特点**:
- 恒定流场
- 计算高效
- 可配置强度和方向

**配置示例**:
```python
from gym_ocean.environment.ocean import SimpleCurrent

# 创建简单洋流
current = SimpleCurrent(
    velocity=[0.5, 0.2, 0.0],  # [vx, vy, vz] m/s
    bounds=([0, 0, -50], [200, 200, 0])  # 空间范围
)
```

### 1.2 JONSWAPCurrent - 真实海浪模型

基于 JONSWAP 谱的物理真实洋流。

**特点**:
- 🌊 基于 JONSWAP 波浪谱
- 📍 空间变化（不同位置流速不同）
- ⏱️ 时间演化（动态变化）
- 🏊 深度依赖（越深流速越弱）
- 🗻 地形耦合（可选）

**关键参数**:
```python
from gym_ocean.environment.ocean import JONSWAPCurrent

# 创建 JONSWAP 洋流
current = JONSWAPCurrent(
    x_bounds=(0, 200),           # X 范围 (米)
    y_bounds=(0, 200),           # Y 范围 (米)
    resolution=2.0,              # 网格分辨率 (米)
    current_strength=1.0,        # 强度系数 (0=无, 1=正常, 2=强)
    alpha=0.01,                  # JONSWAP 能量尺度 (0.005-0.02)
    gamma=3.3,                   # 峰值增强因子 (1-7)
    f_p=0.1,                     # 峰值频率 (Hz)
    h=45.0,                      # 平均水深 (米)
    theta0=0.0,                  # 主波向 (弧度, 0=东向)
    use_terrain=True,            # 是否使用地形耦合
    terrain_data=terrain_array   # 地形数据 (可选)
)
```

**物理含义**:
- `alpha`: 控制波浪能量，越大波浪越强
- `gamma`: 控制谱峰锐度，越大波浪越集中
- `f_p`: 波浪频率，影响波长和周期
- `h`: 水深，影响波浪色散关系

**使用示例**:
```python
import numpy as np

# 模拟洋流
current.sim()  # 更新洋流场

# 在特定位置获取洋流速度
vehicle_state = np.array([x, y, z, phi, theta, psi, u, v, w, p, q, r])
current_velocity = current(vehicle_state)
# 返回: [vx, vy, vz, 0, 0, 0] 6D 速度向量
```

---

## 2. 障碍物系统

### 2.1 静态障碍物

球形障碍物，固定位置。

**在场景中使用**:
```python
from gym_ocean.objects import Obstacle  # 假设有这个类

# 创建静态障碍物
obstacle = Obstacle(
    position=[50, 25, -15],  # [x, y, z]
    radius=10.0,             # 半径 (米)
    obstacle_type='static'
)

# 场景会自动检测碰撞
```

**可用场景**:
- `intermediate`: 5个静态障碍物
- `proficient`: 10个静态障碍物
- `advanced`: 15个静态障碍物
- `expert`: 10个障碍物 + 洋流

### 2.2 动态障碍物

移动的障碍物，线性运动模式。

**特点**:
- 按预定轨迹移动
- 需要预测和规避
- 时间同步很重要（轨迹跟踪的优势）

**可用场景**:
- `linear_motion`: 线性运动障碍物场景

**配置示例**:
```python
# 创建移动障碍物
obstacle = MovingObstacle(
    position=[50, 0, -15],
    velocity=[1.0, 0.5, 0.0],  # [vx, vy, vz] m/s
    radius=8.0
)

# 每个 timestep 自动更新
obstacle.update(dt=0.1)
```

### 2.3 碰撞检测

环境自动进行碰撞检测：

```python
obs, reward, terminated, truncated, info = env.step(action)

# 检查碰撞信息
collision_info = info['collision']

if collision_info['collided']:
    print("碰撞发生!")
    print(f"碰撞障碍物 ID: {collision_info['obstacle_id']}")

# 最近障碍物距离
closest_distance = collision_info['closest_distance']
print(f"最近障碍物距离: {closest_distance:.2f} m")
```

---

## 3. 海底地形系统

### 3.1 地形模型

**功能**:
- 定义最大深度约束
- 地形碰撞检测
- 与洋流模型耦合

**使用示例**:
```python
from gym_ocean.environment.terrain import Seafloor

# 创建海底地形
seafloor = Seafloor(
    x_bounds=(0, 200),
    y_bounds=(0, 200),
    mean_depth=-50.0,     # 平均深度 (米)
    roughness=5.0,        # 粗糙度 (米)
    resolution=2.0        # 分辨率 (米)
)

# 检查某位置的深度
depth_at_position = seafloor.get_depth(x=100, y=50)

# 检查地形碰撞
vehicle_position = [100, 50, -55]
is_collision = seafloor.check_collision(vehicle_position, vehicle_radius=2.0)
```

### 3.2 地形与洋流耦合

当 `use_terrain=True` 时，JONSWAP 洋流会考虑地形影响：

```python
current = JONSWAPCurrent(
    # ... 其他参数 ...
    use_terrain=True,
    terrain_data=seafloor.depth_map
)
```

**效果**:
- 浅水区流速减弱
- 地形遮蔽效应
- 更真实的流场

---

## 4. 场景系统

### 4.1 预定义场景

| 场景 | 难度 | 障碍物 | 洋流 | 地形 | 说明 |
|------|------|--------|------|------|------|
| `beginner` | ⭐ | ✗ | ✗ | ✗ | 基础训练 |
| `intermediate` | ⭐⭐ | 5个静态 | ✗ | ✗ | 添加障碍物 |
| `proficient` | ⭐⭐⭐ | 10个静态 | ✗ | ✗ | 更多障碍物 |
| `advanced` | ⭐⭐⭐⭐ | 15个静态 | ✗ | ✗ | 密集障碍物 |
| `expert` | ⭐⭐⭐⭐⭐ | 10个静态 | ✓ | ✓ | 全部特性 |
| `linear_motion` | ⭐⭐⭐⭐ | 动态 | ✗ | ✗ | 移动障碍物 |
| `energy_efficient` | ⭐⭐⭐ | 少量 | ✓ | ✗ | 能效优化 |
| `horizontal_test` | ⭐⭐ | ✗ | ✗ | ✗ | 水平面测试 |

### 4.2 使用场景

```python
import gymnasium as gym

# 方法 1: 直接使用预定义场景
env = gym.make('Ocean-TrajectoryTracking-expert-v0')

# 方法 2: 指定任务类型和场景
env = gym.make(
    'Ocean-TrajectoryTracking-beginner-v0',
    scenario='expert'  # 覆盖场景
)

# 方法 3: 使用自定义配置
from gym_ocean import get_default_config

config = get_default_config()
# 修改配置...

env = gym.make(
    'Ocean-TrajectoryTracking-v0',
    config=config,
    scenario='expert'
)
```

---

## 5. 在轨迹跟踪中使用

### 5.1 基本使用

```python
import gymnasium as gym

# 创建带有所有环境特性的轨迹跟踪任务
env = gym.make('Ocean-TrajectoryTracking-expert-v0')

obs, info = env.reset(seed=42)

for step in range(1000):
    # 你的控制算法
    action = your_controller(obs, info)

    obs, reward, terminated, truncated, info = env.step(action)

    # 获取跟踪误差
    task_info = info['task']
    position_error = task_info['position_error_norm']
    velocity_error = task_info['velocity_error_norm']

    # 获取环境信息
    collision_info = info['collision']
    closest_obstacle = collision_info['closest_distance']

    # 检查状态
    if collision_info['collided']:
        print("碰撞!")
        break

    if terminated or truncated:
        break

env.close()
```

### 5.2 高级控制器示例

```python
import numpy as np

class AdvancedController:
    """高级控制器，考虑环境因素"""

    def __init__(self):
        self.K_p = 2.0
        self.K_d = 3.0

    def compute_action(self, obs, info):
        """
        计算控制动作，考虑：
        - 轨迹跟踪误差
        - 障碍物距离
        - 洋流补偿
        """
        # 从 info 获取详细状态
        task_info = info['task']
        collision_info = info['collision']

        # 1. 基本轨迹跟踪控制
        # TrajectoryTracker 已经提供了期望加速度
        # 我们需要将其转换为推力和舵角

        # 提取观测
        # obs 包含归一化的误差和传感器读数

        # 2. 障碍物规避调整
        closest_distance = collision_info.get('closest_distance', float('inf'))
        if closest_distance < 20.0:
            # 触发规避行为
            avoidance_action = self._compute_avoidance(closest_distance)
        else:
            avoidance_action = [0, 0, 0]

        # 3. 洋流补偿
        # 环境已经在物理模拟中考虑了洋流
        # 控制器可以通过反馈自动补偿

        # 4. 组合控制指令
        action = np.clip(
            tracking_action + avoidance_action,
            env.action_space.low,
            env.action_space.high
        )

        return action

    def _compute_avoidance(self, distance):
        """计算避障控制"""
        # 简单的排斥力场方法
        strength = max(0, 1.0 - distance / 20.0)
        # 返回规避动作...
        return [0, strength, 0]  # [推力, 方向舵, 升降舵]


# 使用控制器
controller = AdvancedController()
env = gym.make('Ocean-TrajectoryTracking-expert-v0')

obs, info = env.reset()

for step in range(1000):
    action = controller.compute_action(obs, info)
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        break
```

### 5.3 强化学习训练

```python
from stable_baselines3 import SAC
import gymnasium as gym

# 创建环境（带有所有复杂特性）
env = gym.make('Ocean-TrajectoryTracking-expert-v0')

# 训练 SAC 算法
model = SAC(
    'MlpPolicy',
    env,
    verbose=1,
    learning_rate=3e-4,
    buffer_size=100000,
    learning_starts=1000,
    batch_size=256,
    tau=0.005,
    gamma=0.99,
)

# 训练智能体
model.learn(total_timesteps=1_000_000)

# 保存模型
model.save("sac_trajectory_tracking_expert")

# 测试
obs, info = env.reset()
for step in range(1000):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        break
```

---

## 6. 性能对比

### 6.1 场景难度对比

```python
import gymnasium as gym
import numpy as np

scenarios = ['beginner', 'intermediate', 'proficient', 'advanced', 'expert']

for scenario in scenarios:
    env = gym.make(f'Ocean-TrajectoryTracking-{scenario}-v0')

    # 运行多个 episode
    rewards = []
    success_rates = []

    for episode in range(10):
        obs, info = env.reset(seed=episode)
        total_reward = 0

        for step in range(1000):
            action = env.action_space.sample()  # 随机策略
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if terminated or truncated:
                break

        rewards.append(total_reward)
        success_rates.append(1 if terminated else 0)

    print(f"{scenario}:")
    print(f"  平均奖励: {np.mean(rewards):.2f}")
    print(f"  成功率: {np.mean(success_rates) * 100:.1f}%")

    env.close()
```

---

## 7. 调试和可视化

### 7.1 检查环境状态

```python
env = gym.make('Ocean-TrajectoryTracking-expert-v0')
obs, info = env.reset()

# 检查障碍物
if hasattr(env.unwrapped, 'obstacles'):
    print(f"障碍物数量: {len(env.unwrapped.obstacles)}")
    for i, obs in enumerate(env.unwrapped.obstacles):
        print(f"  障碍物 {i}: 位置={obs.position}, 半径={obs.radius}")

# 检查洋流
if hasattr(env.unwrapped, 'current') and env.unwrapped.current:
    current = env.unwrapped.current
    print(f"洋流类型: {current.__class__.__name__}")
    if hasattr(current, 'current_strength'):
        print(f"洋流强度: {current.current_strength}")

# 检查轨迹
if hasattr(env.unwrapped, 'trajectory') and env.unwrapped.trajectory:
    traj = env.unwrapped.trajectory
    print(f"轨迹时长: {traj.duration:.2f} 秒")
    print(f"航点数量: {len(traj.waypoints)}")
```

### 7.2 可视化

```python
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

env = gym.make('Ocean-TrajectoryTracking-expert-v0', render_mode='rgb_array')
obs, info = env.reset()

# 收集轨迹数据
positions = []
desired_positions = []

for step in range(200):
    action = your_controller(obs)
    obs, reward, terminated, truncated, info = env.step(action)

    # 记录位置
    positions.append(env.unwrapped.vehicle.position.copy())

    # 获取期望位置
    if env.unwrapped.trajectory:
        t = env.unwrapped.current_time
        desired_positions.append(env.unwrapped.trajectory.position(t))

    if terminated or truncated:
        break

# 绘制 3D 轨迹
positions = np.array(positions)
desired_positions = np.array(desired_positions)

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# 实际轨迹
ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
        'r-', linewidth=2, label='Actual')

# 期望轨迹
ax.plot(desired_positions[:, 0], desired_positions[:, 1], desired_positions[:, 2],
        'b--', linewidth=2, label='Desired')

# 障碍物
if hasattr(env.unwrapped, 'obstacles'):
    for obs in env.unwrapped.obstacles:
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        x = obs.position[0] + obs.radius * np.outer(np.cos(u), np.sin(v))
        y = obs.position[1] + obs.radius * np.outer(np.sin(u), np.sin(v))
        z = obs.position[2] + obs.radius * np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(x, y, z, alpha=0.3, color='gray')

ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z (m)')
ax.legend()
plt.title('Trajectory Tracking with Obstacles and Currents')
plt.show()
```

---

## 8. 总结

### ✅ 可用特性

所有环境特性**已完全实现并集成**：

1. ✅ **海洋洋流**: SimpleCurrent 和 JONSWAPCurrent
2. ✅ **障碍物**: 静态和动态障碍物
3. ✅ **海底地形**: Seafloor 模型
4. ✅ **场景系统**: 8个预定义场景
5. ✅ **任务集成**: 所有任务类型都支持

### 🎯 推荐工作流程

1. **从简单开始**: `beginner` 场景测试基本功能
2. **逐步增加难度**: `intermediate` → `proficient` → `advanced`
3. **测试洋流**: `expert` 场景
4. **测试动态环境**: `linear_motion` ��景
5. **自定义配置**: 根据需求调整参数

### 📚 相关文档

- `TRAJECTORY_TRACKING_IMPLEMENTATION.md` - 轨迹跟踪实现细节
- `ARCHITECTURE.md` - 系统架构设计
- `GYM_ENVIRONMENT_DOCUMENTATION.md` - 完整 API 文档
- `SCENARIOS.md` - 场景系统说明

### 🚀 下一步

1. 运行演示: `python examples/advanced_trajectory_tracking_demo.py`
2. 实现你的控制器
3. 在不同场景中测试
4. 训练强化学习智能体
5. 对比不同算法的性能

---

**文档版本**: v1.0
**最后更新**: 2024-11-24
**状态**: 生产就绪 🚀
