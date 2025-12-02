# Gym-Ocean 架构简化重构

**日期**: 2025-11-29
**版本**: 0.2.0

## 概述

本次重构主要目标是简化 Gym-Ocean 的架构，降低复杂度，使用户接口更加清晰。

## 重构方案

### 方案D: Safe RL 变为可选扩展

**问题**: Safe RL (CostComposer) 直接内置在 AUVEnv 中，增加了基础环境的复杂度。

**解决方案**: 将 Safe RL 功能移至可选的 Wrapper。

#### 改动文件

| 文件 | 改动 |
|-----|------|
| `gym_ocean/envs/wrappers/safe_rl_wrapper.py` | 新增 SafeRLWrapper 类 |
| `gym_ocean/envs/wrappers/__init__.py` | 导出 SafeRLWrapper, wrap_safe_rl |
| `gym_ocean/envs/auv_env.py` | 移除 costs/cost_configs 参数和 CostComposer |
| `gym_ocean/__init__.py` | 更新导出，移除 Ocean-SafeRL-v0 注册 |

#### 新用法

```python
from gym_ocean import AUVEnv
from gym_ocean.envs.wrappers import SafeRLWrapper, wrap_safe_rl

# 基础环境（无 cost 计算）
env = AUVEnv(task='path_following')

# 方式1: 使用 SafeRLWrapper
safe_env = SafeRLWrapper(
    env,
    costs=['collision', 'velocity', 'attitude'],
    cost_limit=25.0,
)

# 方式2: 使用辅助函数
safe_env = wrap_safe_rl(env, costs=['collision'], cost_limit=50.0)

# 使用
obs, info = safe_env.reset()
obs, reward, terminated, truncated, info = safe_env.step(action)
print(info['cost'])         # 单步 cost
print(info['episode_cost']) # 累计 cost
print(info['costs'])        # cost 分解
```

#### 可用的 Cost 组件

- `collision`: 碰撞成本（碰撞=1.0，否则=0）
- `velocity`: 超速成本
- `attitude`: 姿态限制成本
- `depth`: 深度限制成本
- `energy`: 能耗成本

---

### 方案B: 简化 WorldConfig/WorldGenerator

**问题**: 用户需要先创建 WorldConfig，再创建 WorldGenerator，然后调用 generate()，步骤繁琐。

**解决方案**:
1. 在 WorldConfig 中添加 `generate()` 方法
2. 将 WorldGenerator 隐藏为内部实现

#### 改动文件

| 文件 | 改动 |
|-----|------|
| `gym_ocean/core/world_config.py` | 添加 `generate()` 方法 |
| `gym_ocean/envs/auv_env.py` | 使用 `world_config.generate()` |
| `gym_ocean/core/__init__.py` | 移除 WorldGenerator 公开导出 |
| `gym_ocean/__init__.py` | 移除 WorldGenerator 公开导出 |

#### 新用法

```python
from gym_ocean import WorldConfig

# 简化后（1步）
world_config = WorldConfig.create(
    path='curved',
    ocean='moderate',
    obstacles='sparse',
    seed=42
)
world = world_config.generate()

# 访问生成的对象
path = world.path
obstacles = world.obstacles
current = world.current
terrain = world.terrain
initial_state = world.initial_state
```

#### 对比

```python
# 旧方式（2步）
from gym_ocean.core.world_generator import WorldGenerator
generator = WorldGenerator(config)
world = generator.generate(world_config)

# 新方式（1步）
world = world_config.generate()
```

---

## 架构变化总结

### 简化前

```
用户 -> AUVEnv(task, rewards, costs, world)
              |
              +-> RewardComposer (内置)
              +-> CostComposer (内置)
              +-> WorldGenerator (显式创建)
```

### 简化后

```
用户 -> AUVEnv(task, rewards, world)
              |
              +-> RewardComposer (内置)
              +-> WorldConfig.generate() (隐藏 WorldGenerator)

用户 -> SafeRLWrapper(env, costs)  # 可选
              |
              +-> CostComposer
```

---

## 公开 API 变化

### 移除的导出

- `WorldGenerator` - 使用 `WorldConfig.generate()` 替代
- `GeneratedWorld` - 通过 `WorldConfig.generate()` 返回
- `Ocean-SafeRL-v0` 环境注册 - 使用 `SafeRLWrapper` 替代

### 新增的导出

- `SafeRLWrapper` - Safe RL wrapper 类
- `wrap_safe_rl` - Safe RL 辅助函数

---

## 测试结果

- 单元测试: 153/153 通过
- 示例测试: 7/7 通过

---

## 迁移指南

### Safe RL 迁移

```python
# 旧代码
env = AUVEnv(
    task='path_following',
    costs=['collision', 'velocity'],
)

# 新代码
from gym_ocean.envs.wrappers import SafeRLWrapper
env = AUVEnv(task='path_following')
env = SafeRLWrapper(env, costs=['collision', 'velocity'])
```

### WorldGenerator 迁移

```python
# 旧代码
from gym_ocean.core.world_generator import WorldGenerator
generator = WorldGenerator(config)
world = generator.generate(world_config)

# 新代码
world = world_config.generate(config)  # 或 world_config.generate()
```

---

## 文件结构

```
gym_ocean/
├── __init__.py              # 更新导出
├── core/
│   ├── __init__.py          # 移除 WorldGenerator 导出
│   ├── world_config.py      # 添加 generate() 方法
│   └── world_generator.py   # 保留为内部实现
└── envs/
    ├── auv_env.py           # 移除 CostComposer
    └── wrappers/
        ├── __init__.py      # 新增导出
        └── safe_rl_wrapper.py  # 新增文件
```
