---
title: 开发者指南
version: 1.2.0
created: 2025-12-17
updated: 2026-04-17
author: Gym-Ocean Team
status: published
---

# Gym-Ocean 开发者指南

## 1. 项目架构

Gym-Ocean 采用模块化设计，核心组件位于 `gym_ocean/` 目录下：

- **`gym_ocean/config/`**: 配置系统。实现在 `_core/` 子目录（`Config`, `EnvironsConfig`, `BaseTaskConfig` 及子类），YAML 预设按任务分目录存放。
- **`gym_ocean/environment/`**: 物理环境生成。包含 `current/`（多尺度洋流模型）和 `terrain/`（地形生成与查询），由 `EnvironsGenerator` 统一协调。
- **`gym_ocean/envs/`**: Gymnasium 环境封装。`BaseAUVEnv` 基类 + 10 种任务环境。`components/` 含共享组件（障碍物、传感器、路径、导航等），`wrappers/` 含 SafeRL/ResidualRL 包装器。
- **`gym_ocean/vehicles/`**: AUV 动力学模型。`NTNU`（轻量，RK4 积分），`Remus100`（高保真），`TT-AUV`，`BlueROV2 Heavy`（全驱动悬停型）。
- **`algorithms/`**: 训练、评估和研究脚本。按 `baseline/`、`safe_rl/`、`residual_rl/`、`pinn/` 组织。

## 2. 核心类说明

### 2.1 Vehicle (载具)
位于 `gym_ocean/vehicles/vehicle.py`。
负责计算流体动力学力、更新状态（位置、速度、姿态）。
- `step(action, dt)`: 执行动作，更新物理状态。
- `_dynamics()`: 计算受力。

### 2.2 Task (任务)
位于 `gym_ocean/envs/` 内部。
当前架构不再维护独立的 `gym_ocean/tasks/` 目录；任务逻辑由具体环境类与共享组件共同完成。
- `_task_reset()`: 生成路径、轨迹、目标、障碍物等任务场景
- `_update_task()`: 更新任务相关状态并返回任务状态字典（须含 `progress`）
- `_compute_reward()`: 计算奖励分解
- `_is_terminated()` / `_is_truncated()`: 判定任务结束

### 2.3 Environment (环境)
位于 `gym_ocean/envs/base_env.py` (基类) 和具体环境文件。
将 Vehicle、任务逻辑和 Ocean 组合在一起，提供标准的 RL 接口。

### 2.4 统一 `info` Contract
`BaseAUVEnv` 统一组织 `reset()` / `step()` 返回的 `info` 字段，研究代码应优先消费以下键：
- `task_name`
- `task`
- `bounds`
- `episode_summary`（回合结束时额外暴露 `episode`）
- `termination`
- `reward_terms`
- `collision`
- `task_metrics`

核心环境是纯净 DRL 环境，`info` 不含 `cost_terms` / `safety_metrics`；需要 Safe-RL
约束的研究在外部 wrapper 中计算并注入。AUTO 推力模式下额外暴露 `thrust_controller`。

## 3. 扩展指南

### 3.1 添加新任务
1. 在 `gym_ocean/envs/` 下创建新任务目录（如 `my_task/env.py`）。
2. 继承 `BaseAUVEnv` 类，实现 `_task_reset()`, `_initialize_vehicle_state()`, `_update_task()`, `_build_task_observation()`, `_compute_reward()`, `_is_terminated()`, `_is_truncated()` 等扩展点。
3. 在配置系统中添加对应任务配置，并确保 `gym_ocean.make()` 能正确解析到该任务。
4. 在 `gym_ocean/__init__.py` 中注册新环境。
5. 为新环境补充统一 contract 测试，至少覆盖 reset/step/termination/info schema。

### 3.2 添加新载具
1. 在 `gym_ocean/vehicles/` 下创建新载具文件。
2. 继承 `Vehicle` 类，定义物理参数（质量、阻力系数、推力配置等）。
3. 实现 `action_spec`，明确动作维度、上下界、通道名与 `auto_channels`。
4. 在 `gym_ocean/vehicles/__init__.py` 的工厂方法中注册新载具。
5. 为新增载具补充 `tests/unit/vehicles/` 单元测试，并至少验证一次环境接入。

## 4. 测试

项目使用 `pytest` 进行测试。

**运行所有测试：**
```bash
pytest
```

**运行单元测试：**
```bash
pytest tests/unit/
```

**运行集成测试：**
```bash
pytest tests/integration/
```

**查看覆盖率：**
```bash
pytest --cov=. --cov-report=term-missing
```

## 5. 代码风格
- 遵循 PEP 8 规范。
- 使用 `black` 格式化代码。
- 使用 `flake8` 进行代码检查。
- 优先保持文档、实现、测试三者同步。
- 提交前请运行测试确保无回归。
