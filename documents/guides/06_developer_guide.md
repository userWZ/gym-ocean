---
title: 开发者指南
version: 1.1.0
created: 2025-12-17
updated: 2026-03-04
author: Gym-Ocean Team
status: published
---

# Gym-Ocean 开发者指南

## 1. 项目架构

Gym-Ocean 采用模块化设计，核心组件位于 `gym_ocean/` 目录下：

- **`gym_ocean/config/`**: 配置系统。实现在 `_core/` 子目录（`Config`, `EnvironsConfig`, `BaseTaskConfig` 及子类），YAML 预设按任务分目录存放。
- **`gym_ocean/environment/`**: 物理环境生成。包含 `current/`（多尺度洋流模型）和 `terrain/`（地形生成与查询），由 `EnvironsGenerator` 统一协调。
- **`gym_ocean/envs/`**: Gymnasium 环境封装。`BaseAUVEnv` 基类 + 7 种任务环境。`components/` 含共享组件（障碍物、传感器、路径、导航等），`wrappers/` 含 SafeRL/ResidualRL/PINN 包装器。
- **`gym_ocean/vehicles/`**: AUV 动力学模型。`NTNU`（轻量，RK4 积分），`Remus100`（高保真），`TT-AUV`。
- **`gym_ocean/pinn/`**: PINN 洋流观测器，用于数据驱动的洋流预测。

## 2. 核心类说明

### 2.1 Vehicle (载具)
位于 `gym_ocean/vehicles/vehicle.py`。
负责计算流体动力学力、更新状态（位置、速度、姿态）。
- `step(action, dt)`: 执行动作，更新物理状态。
- `_dynamics()`: 计算受力。

### 2.2 Task (任务)
位于 `gym_ocean/tasks/`。
每个环境对应一个 Task 类（如 `PathFollowingTask`）。
- `compute_reward(obs, info)`: 计算当前步的奖励。
- `is_done(obs, info)`: 判断回合是否结束。
- `reset()`: 重置任务状态（如生成新路径）。

### 2.3 Environment (环境)
位于 `gym_ocean/envs/base_env.py` (基类) 和具体环境文件。
将 Vehicle, Task 和 Ocean 组合在一起，提供标准的 RL 接口。

## 3. 扩展指南

### 3.1 添加新任务
1. 在 `gym_ocean/envs/` 下创建新任务目录（如 `my_task/env.py`）。
2. 继承 `BaseAUVEnv` 类，实现 `_task_reset()`, `_task_step()`, `_get_observation()`, `_is_terminated()`, `_is_truncated()` 等扩展点。
3. 在 `gym_ocean/config/_core/task_config.py` 中添加对应的 `MyTaskConfig` 并注册到 `TASK_CONFIG_REGISTRY`。
4. 在 `gym_ocean/__init__.py` 中注册新环境。

### 3.2 添加新载具
1. 在 `gym_ocean/vehicles/` 下创建新载具文件。
2. 继承 `Vehicle` 类，定义物理参数（质量、阻力系数、推力配置等）。
3. 在 `gym_ocean/vehicles/__init__.py` 的工厂方法中注册新载具。

## 4. 测试

项目使用 `pytest` 进行测试。

**运行所有测试：**
```bash
pytest
```

**运行单元测试：**
```bash
pytest -m unit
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
- 提交前请运行测试确保无回归。
