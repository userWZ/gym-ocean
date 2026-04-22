---
title: 导航误差归一化残留清理
version: 1.0.0
created: 2026-04-19
updated: 2026-04-19
author: Codex
status: published
---

# 导航误差归一化残留清理

## 背景

2026-04-14 的观测归一化解耦要求环境只返回原始物理值，归一化交由训练侧处理。
本次检查发现导航 tracker 与部分任务状态中仍保留旧的 `get_normalized_errors()` 与
`*_error_norm` 字段，PathFollowing / TerrainFollowing 还会把归一化后的航向、俯仰误差写入
`chi_error` / `upsilon_error`。

## 变更

- 移除 `PathFollower`、`PathProgressTracker`、`TrajectoryTracker` 中的
  `get_normalized_errors()`，改为 `get_errors()` 返回原始误差。
- `speed_error` 改为原始速度误差 `cruise_speed - measured_speed`，单位为 m/s，不再裁剪或缩放。
- `PathFollowingEnv` 与 `TerrainFollowingEnv` 的 `chi_error`、`upsilon_error` 改为直接使用原始
  `heading_error`、`pitch_error`（rad）。
- `TrajectoryTrackingEnv` 的任务状态字段从 `position_error_norm` / `velocity_error_norm` 改为
  `position_error_magnitude` / `velocity_error_magnitude`，明确表示原始向量长度。
- 清理奖励内部容易误读的局部变量命名（如 `e_norm`、`norm_distance`）。

## 说明

Residual-RL wrapper 中的 `residual_norm` 保留不变；它表示残差动作向量的原始范数指标，
不是环境观测归一化字段。

## 验证

- `conda run -n auv pytest tests/unit/components/test_navigation.py tests/unit/components/test_path_follower_correctness.py tests/unit/envs/test_task_envs_extended.py`
- `conda run -n auv pytest tests/unit/`
- `conda run -n auv pytest tests/integration/`
