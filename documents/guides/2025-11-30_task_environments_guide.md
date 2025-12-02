# Task-based Environments Guide

## 概述

从 v0.1.0 开始，Gym-Ocean 为每个任务类型提供独立的 Gymnasium 环境注册。这意味着您可以直接创建特定任务的环境，而不需要手动配置任务对象。

## 🎯 可用的任务类型

Gym-Ocean 提供三种任务类型：

### 1. PathFollowing（路径跟踪）
- **目标**：准确跟踪预定义的 3D 路径
- **奖励**：基于跟踪误差和路径进度
- **成功条件**：到达终点航点
- **失败条件**：跟踪误差过大、超时、碰撞

### 2. ObstacleAvoidance（避障）
- **目标**：在避开障碍物的同时到达目标
- **奖励**：接近目标的进度，避开障碍物
- **惩罚**：与障碍物接近，碰撞
- **成功条件**：无碰撞到达目标
- **失败条件**：碰撞、超时

### 3. EnergyEfficiency（能效优化）
- **目标**：以最小能耗完成路径跟踪
- **奖励**：路径进度和能效表现
- **惩罚**：高功率消耗
- **成功条件**：在能量预算内到达目标
- **失败条件**：能量耗尽、超时

## 📝 环境命名规范

### 格式

```
Ocean-{TaskName}-{scenario}-v0
```

- **TaskName**: `PathFollowing`, `ObstacleAvoidance`, 或 `EnergyEfficiency`
- **scenario**: 场景名称（可选）
- **v0**: 版本号

### 示例

```python
# Task-only（使用默认 beginner 场景）
'Ocean-PathFollowing-v0'
'Ocean-ObstacleAvoidance-v0'
'Ocean-EnergyEfficiency-v0'

# Task × Scenario 组合
'Ocean-PathFollowing-beginner-v0'
'Ocean-ObstacleAvoidance-expert-v0'
'Ocean-EnergyEfficiency-energy_efficient-v0'

# 向后兼容（PathFollowing 任务）
'Ocean-beginner-v0'
'OceanNavigation-v0'
```

## 🚀 使用方法

### 方法 1：使用 gym.make()

```python
import gymnasium as gym

# 创建 PathFollowing 任务环境
env = gym.make('Ocean-PathFollowing-v0')

# 或指定场景
env = gym.make('Ocean-ObstacleAvoidance-intermediate-v0')

# 运行 episode
obs, info = env.reset()
for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

env.close()
```

### 方法 2：直接实例化

```python
from gym_ocean import OceanNavigationEnv, get_default_config

config = get_default_config()

# 创建特定任务的环境
env = OceanNavigationEnv(
    config=config,
    task_type='path_following',  # or 'obstacle_avoidance', 'energy_efficiency'
    scenario='beginner'
)

obs, info = env.reset()
# ... 运行环境
env.close()
```

### 方法 3：使用自定义 Task 对象

```python
from gym_ocean import OceanNavigationEnv
from gym_ocean.envs.tasks import PathFollowingTask

# 创建自定义任务
config = {'max_cross_track_error': 15.0, 'progress_weight': 10.0}
custom_task = PathFollowingTask(config)

# 使用自定义任务创建环境
env = OceanNavigationEnv(
    task=custom_task,
    scenario='expert'
)
```

## 🌊 可用场景

每个任务类型都可以与以下场景组合：

| 场景名称 | 描述 | 难度 |
|---------|------|------|
| `beginner` | 简单直线路径，无障碍物 | ⭐ |
| `intermediate` | 带静态障碍物 | ⭐⭐ |
| `proficient` | 更多障碍物 | ⭐⭐⭐ |
| `advanced` | 复杂障碍物分布 | ⭐⭐⭐⭐ |
| `expert` | 障碍物 + 海流 | ⭐⭐⭐⭐⭐ |
| `linear_motion` | 移动障碍物 | ⭐⭐⭐⭐ |
| `energy_efficient` | 优化能效 | ⭐⭐⭐ |
| `horizontal_test` | 水平面导航 | ⭐⭐ |

## 📊 环境统计

```python
from gymnasium.envs.registration import registry

# 列出所有 Ocean 环境
ocean_envs = [env_id for env_id in registry if 'Ocean' in env_id]
print(f"Total environments: {len(ocean_envs)}")

# 按任务类型分组
for task in ['PathFollowing', 'ObstacleAvoidance', 'EnergyEfficiency']:
    task_envs = [e for e in ocean_envs if task in e]
    print(f"{task}: {len(task_envs)} environments")
```

## 💡 实践示例

### 示例 1：比较不同任务

```python
import gymnasium as gym
import numpy as np

tasks = [
    'Ocean-PathFollowing-beginner-v0',
    'Ocean-ObstacleAvoidance-beginner-v0',
    'Ocean-EnergyEfficiency-beginner-v0'
]

for task_env in tasks:
    env = gym.make(task_env)
    obs, info = env.reset(seed=42)
    
    total_reward = 0
    for _ in range(100):
        action = np.array([0.5, 0.0, 0.0])  # 相同动作
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    
    print(f"{task_env}: Total reward = {total_reward:.2f}")
    env.close()
```

### 示例 2：训练不同任务

```python
from stable_baselines3 import PPO
import gymnasium as gym

# 训练 PathFollowing
env = gym.make('Ocean-PathFollowing-beginner-v0')
model = PPO('MlpPolicy', env, verbose=1)
model.learn(total_timesteps=100_000)
model.save("path_following_ppo")

# 训练 ObstacleAvoidance
env = gym.make('Ocean-ObstacleAvoidance-intermediate-v0')
model = PPO('MlpPolicy', env, verbose=1)
model.learn(total_timesteps=100_000)
model.save("obstacle_avoidance_ppo")
```

### 示例 3：渐进难度训练

```python
import gymnasium as gym

scenarios = ['beginner', 'intermediate', 'proficient', 'advanced', 'expert']

for scenario in scenarios:
    env_id = f'Ocean-PathFollowing-{scenario}-v0'
    env = gym.make(env_id)
    
    print(f"Training on {scenario} scenario...")
    # 训练代码
    
    env.close()
```

## 🔧 自定义任务

如果需要创建自定义任务，可以继承 `Task` 基类：

```python
from gym_ocean.core.task import Task, TaskResult
import numpy as np

class CustomTask(Task):
    def reset(self, **kwargs):
        super().reset()
        # 自定义初始化
        return {'task_type': 'custom'}
    
    def compute_reward(self, state, action, next_state):
        # 自定义奖励函数
        return 0.0
    
    def is_terminated(self, state):
        # 自定义成功条件
        return False
    
    def is_truncated(self, state):
        # 自定义失败条件
        return False

# 使用自定义任务
from gym_ocean import OceanNavigationEnv
env = OceanNavigationEnv(task=CustomTask(config), scenario='beginner')
```

## 📚 相关文档

- [PATH_FOLLOWING_PROBLEM_DEFINITION.md](PATH_FOLLOWING_PROBLEM_DEFINITION.md) - 路径跟踪任务详解
- [SCENARIOS.md](SCENARIOS.md) - 场景系统详解
- [GYM_ENVIRONMENT_DOCUMENTATION.md](GYM_ENVIRONMENT_DOCUMENTATION.md) - 环境 API 文档
- [examples/task_environments_demo.py](../examples/task_environments_demo.py) - 完整示例代码

## 🎓 最佳实践

1. **任务选择**：根据研究目标选择合适的任务类型
2. **场景递进**：从 beginner 开始，逐步增加难度
3. **参数调优**：每个任务都有可配置的参数
4. **对比实验**：在相同场景下比较不同任务的表现
5. **自定义扩展**：根据需求创建自定义任务

## ❓ 常见问题

### Q: 如何知道有哪些环境可用？

```python
from gymnasium.envs.registration import registry
ocean_envs = sorted([e for e in registry if 'Ocean' in e])
for env_id in ocean_envs:
    print(env_id)
```

### Q: Task × Scenario 有多少种组合？

3 个任务 × 8 个场景 = 24 种组合，外加 3 个 task-only 环境和 8 个向后兼容环境。

### Q: 旧的环境 ID 还能用吗？

是的！所有旧的环境 ID（如 `OceanNavigation-v0`）都保持向后兼容，默认使用 PathFollowing 任务。

### Q: 如何创建自己的任务？

继承 `Task` 基类并实现必要的方法，然后传递给 `OceanNavigationEnv`。

## 🔄 版本历史

- **v0.1.0** (2024-10): 引入 Task × Scenario 矩阵注册系统
  - 每个任务类型现在是独立的 Gymnasium 环境
  - 支持 24+ 种 Task × Scenario 组合
  - 保持向后兼容

## 📝 总结

新的 Task-based 环境系统让 Gym-Ocean 更加模块化和易用。每个任务类型都是一个独立的环境，可以轻松地：

- ✅ 直接通过 `gym.make()` 创建特定任务的环境
- ✅ 组合任意任务和场景
- ✅ 比较不同任务的表现
- ✅ 为不同任务训练专门的策略
- ✅ 扩展和自定义任务

**开始使用**：`python examples/task_environments_demo.py`

