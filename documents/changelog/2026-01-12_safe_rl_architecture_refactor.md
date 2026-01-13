---
title: Safe RL 架构重构 - Wrapper 模式
version: 1.0.0
created: 2026-01-12
updated: 2026-01-12
author: Wang Zihao
status: published
---

# Safe RL 架构重构

## 概述

本次重构彻底重新设计了 Safe RL 的实现方式，从继承模式改为 **Wrapper 模式**，参考 OmniSafe 的设计理念，实现约束与任务的完全解耦。

## 问题分析

### 旧架构的问题

| 问题 | 描述 |
|------|------|
| **约束与任务目标重叠** | `SafeTerrainFollowingEnv` 使用 `min_clearance` 约束地形高度，与任务目标（保持 8-12m 高度）重叠 |
| **无意义的测试场景** | Stage 1-3 没有障碍物，碰撞约束永远为 0，Safe RL 无法体现优势 |
| **双重惩罚** | `clearance` 同时出现在奖励和约束中，导致训练冲突 |
| **耦合度高** | `SafeTerrainFollowingEnv` 继承 `TerrainFollowingEnv`，修改困难 |

### 核心问题：约束设计错误

```
旧设计（错误）:
  任务目标: 保持 8-12m 高度
  安全约束: min_clearance = 10m  ← 与任务目标重叠！
  
  结果: Agent 无论如何都会违反约束，λ 失控增长，策略过于保守
```

## 新架构设计

### 设计原则（参考 OmniSafe）

```
┌─────────────────────────────────────────────────────────────┐
│                  Safe RL = 任务 + 安全约束                    │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   任务目标 (Reward)          安全约束 (Cost)                  │
│   ├── 路径跟踪              ├── 碰撞避免 (距离障碍物)         │
│   ├── 高度保持              ├── 速度限制                    │
│   └── 能耗优化              └── 姿态限制                    │
│                                                             │
│        ↓                          ↓                        │
│   引导 Agent 完成任务         保证 Agent 安全                 │
│                                                             │
│   ✗ 两者不应重叠             ✓ 完全独立                      │
└─────────────────────────────────────────────────────────────┘
```

### 架构对比

| 特性 | 旧架构 | 新架构 |
|------|--------|--------|
| 实现方式 | 继承 `TerrainFollowingEnv` | `SafeRLWrapper` 包装任何环境 |
| 约束设计 | `min_clearance`（与任务重叠）| 碰撞/速度/姿态（独立于任务）|
| 测试场景 | Stage 1-3（无障碍物）| Stage 4-5（有障碍物）|
| 可配置性 | 硬编码 | `ConstraintConfig` 灵活配置 |
| 代码耦合 | 高 | 低 |

### 新架构流程

```
┌─────────────┐     ┌─────────────────┐     ┌─────────────┐
│ Task Env    │ ──► │ SafeRLWrapper   │ ──► │ Monitor     │
│ (任务奖励)   │     │ (约束成本)       │     │ (日志)      │
└─────────────┘     └────────┬────────┘     └─────────────┘
                             │
                  ┌──────────▼──────────┐
                  │ ConstraintEvaluator │
                  │  - Collision        │
                  │  - Velocity         │
                  │  - Attitude         │
                  └─────────────────────┘
```

## 文件变更

### 删除的文件

| 文件 | 原因 |
|------|------|
| `gym_ocean/envs/terrain_following/safe_env.py` | 约束设计与任务目标重叠 |
| `gym_ocean/config/terrain_following/safe_rl/stage1_loose.yaml` | 无障碍物，约束无意义 |
| `gym_ocean/config/terrain_following/safe_rl/stage2_medium.yaml` | 无障碍物，约束无意义 |
| `gym_ocean/config/terrain_following/safe_rl/stage3_strict.yaml` | 无障碍物，约束无意义 |
| `gym_ocean/config/terrain_following/safe_rl/stage4_tight.yaml` | 已被新配置替代 |

### 修改的文件

| 文件 | 改动 |
|------|------|
| `gym_ocean/envs/wrappers/safe_rl_wrapper.py` | **重写**：OmniSafe 风格 Wrapper |
| `safe_rl/train.py` | **重写**：使用 Wrapper 模式 |

### 新增的文件

| 文件 | 说明 |
|------|------|
| `gym_ocean/config/terrain_following/safe_rl/stage4_obstacles.yaml` | 有障碍物的 Safe RL 配置 |

## 新 API 使用

### SafeRLWrapper

```python
from gym_ocean.envs.terrain_following import TerrainFollowingEnv
from gym_ocean.envs.wrappers.safe_rl_wrapper import SafeRLWrapper, ConstraintConfig
from gym_ocean.config import Config

# 1. 创建任务环境（有障碍物！）
config = Config.from_yaml('terrain_following/safe_rl/stage4_obstacles')
env = TerrainFollowingEnv(env_config=config)

# 2. 配置约束
constraint_config = ConstraintConfig(
    safety_distance=5.0,      # 开始惩罚距离
    critical_distance=2.0,    # 重惩罚距离
    collision_cost=10.0,      # 碰撞成本
    max_linear_velocity=3.0,  # 速度限制
    max_angular_velocity=0.5,
    max_roll=1.05,            # 姿态限制
    max_pitch=1.22,
)

# 3. 包装为 Safe RL 环境
safe_env = SafeRLWrapper(env, cost_limit=25.0, constraint_config=constraint_config)

# 4. 使用
obs, info = safe_env.reset()
obs, reward, terminated, truncated, info = safe_env.step(action)
cost = info['cost']  # 单步约束成本
```

### 训练命令

```bash
# Safe RL 在有障碍物场景训练（推荐）
python safe_rl/train.py \
    --scenario terrain_following/safe_rl/stage4_obstacles \
    --timesteps 500000

# 从预训练 PPO 模型开始（可选）
python safe_rl/train.py \
    --scenario terrain_following/safe_rl/stage4_obstacles \
    --pretrained baselines/results/terrain_following/curriculum/stage4_ppo.zip \
    --timesteps 300000
```

## 配置分离设计

### 设计原则

配置分为两类：
- **环境配置** (`gym_ocean/config/...`): 约束参数（碰撞距离、权重、启用的约束）
- **算法配置** (`safe_rl/configs/`): Lagrangian PPO 参数（cost_limit, learning_rate）

### 物理约束自动检测

物理约束（速度、姿态）从 AUV 配置自动读取：

| 约束 | 来源 | NTNU | Remus100 |
|------|------|------|----------|
| `max_linear_velocity` | `AUVConfig.U_max` | 2.0 m/s | ~2.5 m/s |
| `max_angular_velocity` | 默认值 | 0.5 rad/s | 0.5 rad/s |
| `max_roll` | `task_config.extra` | 1.05 (~60°) | 1.05 (~60°) |
| `max_pitch` | `task_config.extra` | 1.22 (~70°) | 1.22 (~70°) |

### 环境配置 (stage4_obstacles.yaml)

```yaml
# 任务配置
task_config:
  obstacles:
    count: 6
    placement: on_path

# 约束配置（环境层面，不包含算法参数）
constraints:
  collision:
    safety_distance: 5.0      # 开始惩罚距离
    critical_distance: 2.0    # 重惩罚距离
    cost: 10.0                # 碰撞事件成本
  
  weights:
    collision: 1.0
    velocity: 0.3
    attitude: 0.3
  
  enabled:
    - collision
    - velocity
    - attitude
```

### 算法配置 (safe_rl/configs/lagrangian_ppo.yaml)

```yaml
# Lagrangian 参数（算法层面）
lagrangian:
  cost_limit: 25.0          # 每回合最大成本
  learning_rate: 0.01       # λ 学习率
  init_value: 0.1           # λ 初始值
  max_value: 5.0            # λ 上限

# PPO 参数
ppo:
  learning_rate: 3.0e-4
  n_steps: 2048
  batch_size: 64
```

### ConstraintConfig 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `safety_distance` | float | 5.0 | 开始惩罚的距离 (m) |
| `critical_distance` | float | 2.0 | 重惩罚距离 (m) |
| `collision_cost` | float | 10.0 | 碰撞事件成本 |
| `max_linear_velocity` | Optional[float] | None | 最大线速度，None=从AUV读取 |
| `max_angular_velocity` | Optional[float] | None | 最大角速度，None=默认0.5 |
| `max_roll` | Optional[float] | None | 最大横滚角，None=从配置读取 |
| `max_pitch` | Optional[float] | None | 最大俯仰角，None=从配置读取 |
| `weights` | Dict | {...} | 约束权重 |
| `enabled_constraints` | List | [...] | 启用的约束列表 |

## Safe RL 优势体现

在有障碍物的场景（Stage 4-5）中，Safe RL 相比普通 RL 的优势：

| 指标 | 说明 |
|------|------|
| **约束满足率 (CSR)** | Safe RL 应该更高 |
| **碰撞率** | Safe RL 应该更低 |
| **任务完成率** | 两者应该相当 |

## 后续工作

1. **对比实验**：普通 PPO vs Safe RL (PPO-Lag) 在 Stage 4-5 的表现
2. **消融实验**：不同约束权重、cost_limit 的影响
3. **创建 Stage 5 配置**：更复杂的障碍物场景

## 参考

- [OmniSafe](https://github.com/PKU-Alignment/omnisafe) - Safe RL 框架设计参考
- `gym_ocean/envs/components/constraint_evaluator.py` - 约束评估器（已集成到 `BaseAUVEnv._compute_cost()`）
