# Vehicle Factory使用指南

生成时间：2025-12-02

## 概述

`gym-ocean`现在提供了统一的vehicle factory接口，可以轻松切换不同的载具类型。这使得在RL训练和高保真仿真之间切换变得非常简单。

---

## 可用载具

### 1. NTNU AUV（推荐用于RL训练）

**特点**：
- 来自gym_auv的轻量级模型
- 质量：18 kg
- 长度：1.08 m
- 最大推力：14 N
- 仿真速度快，适合大规模RL实验

**推荐场景**：
- RL算法训练
- 快速原型开发
- 算法对比测试
- 与gym_auv代码兼容

### 2. Remus100（用于高保真仿真）

**特点**：
- 基于Fossen模型的高保真AUV
- 质量：31.9 kg
- 长度：1.6 m
- 最大推力：3 N
- 精确的物理模型

**推荐场景**：
- 高保真仿真验证
- 算法最终测试
- 研究级仿真

---

## 使用方法

### 方法1：直接使用factory function

```python
from gym_ocean.vehicles import create_vehicle

# 创建NTNU载具（默认）
vehicle = create_vehicle()  
# 或显式指定
vehicle = create_vehicle('ntnu')

# 创建Remus100载具
vehicle = create_vehicle('remus100')

# 使用自定义配置
vehicle = create_vehicle('ntnu', step_size=0.05)
```

### 方法2：在环境配置中指定

**配置文件** (`config.yaml`):
```yaml
vehicle:
  type: ntnu  # 或 'remus100'

simulation:
  step_size: 0.1
  max_steps: 2000
```

**Python代码**:
```python
import gymnasium as gym
from gym_ocean.core.config_loader import load_config

# 加载配置
config = load_config('path_following', 'config.yaml')

# 创建环境（会自动使用配置中的vehicle type）
env = gym.make('PathFollowing-v0', config=config)
```

### 方法3：在defaults.yaml中设置默认值

编辑 `gym_ocean/config/defaults.yaml`:
```yaml
vehicle:
  type: ntnu  # 设置全局默认载具
```

所有环境将默认使用此载具，除非在特定配置中覆盖。

---

## API参考

### `create_vehicle()`

```python
def create_vehicle(
    vehicle_type: str = 'ntnu',
    config: Dict[str, Any] = None,
    **kwargs
) -> Union[NTNU, Remus100]:
    """
    创建载具实例
    
    Args:
        vehicle_type: 载具类型 ('ntnu' 或 'remus100')
        config: 配置字典
        **kwargs: 额外的配置参数
    
    Returns:
        载具实例
    """
```

**示例**:
```python
# 默认配置
vehicle = create_vehicle()

# 指定类型
vehicle = create_vehicle('remus100')

# 使用config字典
vehicle = create_vehicle('ntnu', config={'step_size': 0.05})

# 使用kwargs
vehicle = create_vehicle('ntnu', step_size=0.05, mass=20.0)
```

### `get_available_vehicles()`

```python
def get_available_vehicles() -> list:
    """获取所有可用载具类型"""
```

**示例**:
```python
from gym_ocean.vehicles import get_available_vehicles

vehicles = get_available_vehicles()
print(vehicles)  # ['ntnu', 'remus100']
```

### `get_vehicle_info()`

```python
def get_vehicle_info(vehicle_type: str = None) -> Dict[str, Any]:
    """
    获取载具信息
    
    Args:
        vehicle_type: 特定载具类型，或None获取所有
    
    Returns:
        载具信息字典
    """
```

**示例**:
```python
from gym_ocean.vehicles import get_vehicle_info

# 获取所有载具信息
all_info = get_vehicle_info()

# 获取特定载具信息
ntnu_info = get_vehicle_info('ntnu')
print(f"质量: {ntnu_info['mass']} kg")
print(f"长度: {ntnu_info['length']} m")
```

---

## 完整示例

### 示例1：在训练脚本中使用

```python
import gymnasium as gym
from gym_ocean.core.config_loader import load_config

# 加载配置
config = load_config('path_following', 'ntnu_training.yaml')

# 配置文件内容：
# vehicle:
#   type: ntnu  # 使用NTNU进行快速训练
# simulation:
#   step_size: 0.1
#   max_steps: 2000

# 创建环境
env = gym.make('PathFollowing-v0', config=config)

# 训练...
for episode in range(1000):
    obs, info = env.reset()
    done = False
    while not done:
        action = agent.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
```

### 示例2：对比两种载具

```python
from gym_ocean.vehicles import create_vehicle
import numpy as np

# 创建两种载具
ntnu = create_vehicle('ntnu')
remus = create_vehicle('remus100')

# 相同动作
action = np.array([0.5, 0.1, -0.1])

# 重置
ntnu.reset()
remus.reset()

# 执行相同动作
for _ in range(100):
    ntnu.step(action, dt=0.1)
    remus.step(action, dt=0.1)

# 对比结果
print(f"NTNU最终位置: {ntnu.position}")
print(f"Remus100最终位置: {remus.position}")
print(f"NTNU能量消耗: {ntnu.total_energy_consumed} J")
```

### 示例3：动态切换载具

```python
def train_with_different_vehicles():
    """使用不同载具训练并对比"""
    
    vehicles = ['ntnu', 'remus100']
    results = {}
    
    for vehicle_type in vehicles:
        print(f"训练 {vehicle_type}...")
        
        # 创建配置
        config = {
            'vehicle': {'type': vehicle_type},
            'simulation': {'step_size': 0.1}
        }
        
        # 创建环境
        env = gym.make('PathFollowing-v0', config=config)
        
        # 训练
        agent = PPO('MlpPolicy', env)
        agent.learn(total_timesteps=100000)
        
        # 评估
        mean_reward = evaluate_policy(agent, env, n_eval_episodes=10)
        results[vehicle_type] = mean_reward
        
        print(f"{vehicle_type} 平均奖励: {mean_reward}")
    
    return results
```

---

## 配置文件模板

### NTNU训练配置

```yaml
# config/path_following/ntnu_training.yaml
vehicle:
  type: ntnu  # 轻量级载具，快速训练

simulation:
  step_size: 0.1
  max_steps: 2000

navigation:
  lookahead_distance: 10.0
  cruise_speed: 1.5

rewards:
  - tracking
  - obstacle_avoidance
  - energy
  - smoothness

reward_weights:
  tracking: 1.0
  obstacle_avoidance: 2.0
  energy: 0.05
  smoothness: 0.2
```

### Remus100验证配置

```yaml
# config/path_following/remus_validation.yaml
vehicle:
  type: remus100  # 高保真载具，最终验证

simulation:
  step_size: 0.05  # 更小的时间步
  max_steps: 4000

navigation:
  lookahead_distance: 15.0
  cruise_speed: 1.0  # Remus100速度较慢

rewards:
  - tracking
  - obstacle_avoidance
  - energy

reward_weights:
  tracking: 1.0
  obstacle_avoidance: 3.0
  energy: 0.1
```

---

## 性能对比

### 仿真速度

| 载具 | 100步耗时 | 相对速度 |
|-----|----------|---------|
| NTNU | ~5 ms | 1.0x (基准) |
| Remus100 | ~15 ms | 0.33x |

### 模型复杂度

| 特性 | NTNU | Remus100 |
|-----|------|----------|
| 参数数量 | ~50 | ~200 |
| 动力学复杂度 | 中等 | 高 |
| 适合RL训练 | ✅ 是 | ⚠️ 慢 |
| 物理真实性 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

---

## 最佳实践

### 1. 分阶段训练

```python
# 阶段1: 使用NTNU快速训练
config_phase1 = {'vehicle': {'type': 'ntnu'}}
env = gym.make('PathFollowing-v0', config=config_phase1)
agent = PPO('MlpPolicy', env)
agent.learn(total_timesteps=1000000)

# 阶段2: 使用Remus100微调
config_phase2 = {'vehicle': {'type': 'remus100'}}
env = gym.make('PathFollowing-v0', config=config_phase2)
agent.set_env(env)
agent.learn(total_timesteps=100000)
```

### 2. 开发-测试工作流

```python
# 开发阶段：使用NTNU快速迭代
if args.mode == 'dev':
    vehicle_type = 'ntnu'
    timesteps = 100000
# 测试阶段：使用Remus100验证
elif args.mode == 'test':
    vehicle_type = 'remus100'
    timesteps = 10000

config = {'vehicle': {'type': vehicle_type}}
env = gym.make('PathFollowing-v0', config=config)
```

### 3. 自动化对比

```python
def compare_vehicles(config_base, timesteps=10000):
    """对比不同载具的性能"""
    results = {}
    
    for vehicle_type in ['ntnu', 'remus100']:
        config = config_base.copy()
        config['vehicle'] = {'type': vehicle_type}
        
        env = gym.make('PathFollowing-v0', config=config)
        agent = PPO('MlpPolicy', env)
        agent.learn(total_timesteps=timesteps)
        
        mean_reward, std_reward = evaluate_policy(
            agent, env, n_eval_episodes=10, return_std=True
        )
        
        results[vehicle_type] = {
            'mean_reward': mean_reward,
            'std_reward': std_reward
        }
    
    return results
```

---

## 故障排查

### 问题1：环境未使用正确的载具

**症状**：即使设置了`vehicle.type`，环境仍使用默认载具

**解决方案**：
```python
# 确保配置正确加载
config = load_config('path_following', 'your_config.yaml')
print(f"载具类型: {config.get('vehicle', {}).get('type', 'default')}")

# 确保传递给环境
env = gym.make('PathFollowing-v0', config=config)
```

### 问题2：载具类型不存在

**症状**：`ValueError: Unknown vehicle type`

**解决方案**：
```python
from gym_ocean.vehicles import get_available_vehicles

# 检查可用载具
available = get_available_vehicles()
print(f"可用载具: {available}")

# 使用正确的名称（小写）
vehicle = create_vehicle('ntnu')  # ✅ 正确
vehicle = create_vehicle('NTNU')  # ✅ 也可以（自动转小写）
vehicle = create_vehicle('ntnu_auv')  # ❌ 错误
```

---

## 总结

- ✅ 使用`create_vehicle()`工厂函数创建载具
- ✅ 在配置文件中设置`vehicle.type`来切换载具
- ✅ 默认使用`ntnu`进行快速RL训练
- ✅ 使用`remus100`进行高保真验证
- ✅ 利用不同载具的优势进行分阶段开发

**推荐工作流**：
1. 开发阶段：NTNU快速迭代
2. 调试阶段：NTNU大量实验
3. 验证阶段：Remus100最终测试
4. 发布阶段：两者对比确保鲁棒性

