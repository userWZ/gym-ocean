---
title: 环境观测空间与控制器修复
version: 1.0.0
created: 2026-02-27
updated: 2026-02-27
author: Gym-Ocean Team
status: published
---

# 2026-02-27 环境观测空间与控制器修复

## 背景

在 Residual RL 多任务实验准备阶段，对 PathFollowing、Hover、TrajectoryTracking、Docking 四个任务环境进行了系统性验证。发现 Docking 和 TrajectoryTracking 存在严重的观测空间缺陷，以及 Docking PID 基线控制器的推力计算 Bug。

## 修改概要

### 1. [严重] DockingEnv 观测空间补全

**文件**: `gym_ocean/envs/docking/env.py`

**问题**: 观测空间中完全缺少对接站位置和接近方向信息。RL 智能体无法感知目标在哪里，训练不可能收敛。

**修复**: 在载具状态之后增加 6 维任务特定观测：
- 对接站相对位置 (3 维): `(dock_pos - vehicle_pos) / max_distance`，裁剪至 [-1, 1]
- 接近方向 (3 维): 对接站 `approach_direction` 单位向量

**观测维度变化**: 240 → **246**

### 2. [严重] TrajectoryTrackingEnv 观测空间补全

**文件**: `gym_ocean/envs/trajectory_tracking/env.py`

**问题**: 观测空间中缺少当前轨迹参考点信息和时间进度。RL 智能体无法感知应该追踪的目标位置。

**修复**: 增加 4 维任务特定观测：
- 轨迹参考点相对位置 (3 维): `(ref_pos - vehicle_pos) / max_position_error`，裁剪至 [-1, 1]
  - trajectory 模式: 从 trajectory 对象查询 `trajectory(t/T)`
  - waypoint 模式: 当前航点位置
- 归一化进度 (1 维):
  - trajectory 模式: `t / T` (时间/总时长)
  - waypoint 模式: `step / max_steps` (步数/最大步数)

**观测维度变化**: 240 → **244**

### 3. [严重] Docking PID 基线控制器推力为零

**文件**: `gym_ocean/envs/wrappers/residual/baseline_adapters.py`

**问题**: `DockingPIDBaselineController` 中推力计算使用 `alignment = np.cos(heading_err)`。当航向误差超过 90° 时（AUV 初始随机朝向时常见），`cos(heading_err) < 0`，经 `max(alignment, 0.0)` 截断后推力为 0。车辆无法前进，永远无法接近对接站。

**修复前**:
```python
alignment = np.cos(heading_err)
thrust = self._approach_thrust * max(alignment, 0.0)
```

**修复后**:
```python
alignment = np.cos(heading_err / 2.0) ** 2
thrust = max(self._approach_thrust * alignment, min_thrust)  # min_thrust = 0.15
```

`cos(err/2)^2` 在全 [-π, π] 范围内保持正值（从 1.0 平滑衰减到 0），确保 AUV 即使航向未对齐也能向前移动。

**效果**: Docking PID 基线回报从 **-47.6** 提升到 **+2.5**，平均接近距离 **10.7m**。

### 4. [正常] HoverEnv 观测空间验证

**结果**: HoverEnv 已正确包含目标相对位置 (3 维)，`(target - pos) / 50.0`。无需修改。

### 5. [正常] PathFollowingEnv 观测空间验证

**结果**: PathFollowingEnv 已正确包含航向/俯仰误差 (2 维)。PID 基线回报为负 (-60.0) 属正常行为（奖励函数包含惩罚项，PID 非完美控制器）。无需修改。

## 各环境观测空间修复后对比

| 环境 | 修复前维度 | 修复后维度 | 任务特定观测 |
|------|-----------|-----------|-------------|
| PathFollowing | 242 | 242 (不变) | 航向/俯仰误差 (2) |
| Hover | 243 | 243 (不变) | 目标相对位置 (3) |
| TrajectoryTracking | **240** | **244** | 轨迹参考位置 (3) + 进度 (1) |
| Docking | **240** | **246** | 对接站位置 (3) + 方向 (3) |

## 基线控制器修复后性能对比

| 环境 | 控制器 | 修复前回报 | 修复后回报 | 备注 |
|------|--------|-----------|-----------|------|
| PathFollowing | PID | -60.0±36.5 | -60.0±36.5 (不变) | 正常 |
| Hover | PID | 282.9±148.4 | 282.9±148.4 (不变) | 正常 |
| TrajectoryTracking | PD | 2482.0±0.1 | 2482.0±0.1 (不变) | 正常 |
| Docking | PID | **-47.6±44.3** | **+2.4±3.5** | 推力修复 |

## 文档同步更新

- `documents/architecture/04_envs.md` (v1.1.0 → v1.2.0): 更新各环境观测空间表格，添加 ResidualRLWrapper 文档
- `documents/guides/03_task_reference.md` (v1.0.0 → v1.1.0): 更新全部四个环境的观测空间详细描述，新增维度对比总表

## 影响范围

- 使用 DockingEnv 或 TrajectoryTrackingEnv 训练的 RL 模型需要重新训练（观测维度已变更）
- Residual RL 的 `run_experiments.sh` 中涉及 Docking 和 TrajectoryTracking 的实验需要重新执行
- 已有的 PathFollowing 和 Hover 模型不受影响
