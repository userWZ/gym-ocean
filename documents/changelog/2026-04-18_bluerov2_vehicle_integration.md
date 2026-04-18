---
title: BlueROV2 Heavy 载具接入
version: 1.0.0
created: 2026-04-18
updated: 2026-04-18
author: Codex
status: published
---

# BlueROV2 Heavy 载具接入

## 背景

为 `hover` 任务补充一个更贴合定点保持场景的全驱动载具模型。现有 `NTNU`、`Remus100`、`TT_AUV` 都是鱼雷型欠驱动 AUV，动作空间统一为 `[thrust, rudder, elevator]`，不适合作为悬停任务的专用 vehicle。

本次新增 `BlueROV2 Heavy` 作为 8 推进器全驱动载具，接入 `gym_ocean/vehicles/` 体系，并保持与 `BaseAUVEnv`、工厂函数、动作空间动态构建机制兼容。

## 主要变更

### 1. 新增 BlueROV2 Heavy 载具模块

新增目录：

```text
gym_ocean/vehicles/bluerov2/
├── __init__.py
├── bluerov2.py
├── bluerov2_config.py
├── bluerov2_actuators.py
└── bluerov2_dynamics.py
```

实现内容：

- `BlueROV2HeavyConfig`
  - 定义质量、尺寸、转动惯量、重心/浮心、8 个推进器位置与方向
  - 定义对角线线性/二次阻尼、推进器最大推力和执行器时间常数
- `BlueROV2HeavyActuators`
  - 实现 8 推进器归一化指令 `[-1, 1]` 的一阶执行器模型
- `BlueROV2HeavyDynamics`
  - 由推进器位置与方向自动构造 `6x8` 推进器分配矩阵
  - 实现简化 6-DOF 刚体动力学、阻尼和重浮心恢复力
- `BlueROV2Heavy`
  - 适配 `Vehicle` 抽象接口
  - 提供 `action_spec`、`validate_action`、能耗统计、`relative_velocity`、`velocity` 等统一属性

### 2. 接入 vehicle 工厂与公共导出

修改文件：

- `gym_ocean/vehicles/__init__.py`
- `gym_ocean/__init__.py`

变更内容：

- 注册 `vehicle_type='bluerov2'`
- 在 `get_available_vehicles()` 和 `get_vehicle_info()` 中暴露新载具
- 对外导出 `BlueROV2Heavy` 与 `BlueROV2HeavyConfig`

### 3. 动作空间扩展为 8 维推进器输入

`BlueROV2Heavy.action_spec` 定义为：

- `dim = 8`
- `low = [-1, ..., -1]`
- `high = [1, ..., 1]`
- `channels = ["thruster_1", ..., "thruster_8"]`
- `auto_channels = []`

这意味着：

- `manual` 模式下，agent 直接控制 8 个推进器
- `auto` 模式下，因为 `auto_channels=[]`，当前实现会退化为透传，不会自动代管某个推进器通道

### 4. HoverEnv 接入验证

新增测试确认 `HoverEnv` 可在以下配置下正常运行：

```python
Config(task='hover', vehicle_type='bluerov2', thrust_mode='manual')
```

本次**没有**修改 `hover` 的默认 `vehicle_type`，仍由调用方显式选择是否使用 `bluerov2`。

### 5. 文档同步更新

更新以下长期维护文档：

- `documents/guides/02_configuration_guide.md`
- `documents/architecture/05_vehicles.md`
- `documents/guides/06_developer_guide.md`

同步内容包括：

- `vehicle_type` 新增 `bluerov2`
- 说明 BlueROV2 Heavy 为 8 推进器全驱动悬停型载具
- 明确不同载具的动作维度与语义差异

## 测试

### 新增/更新测试

- `tests/unit/vehicles/test_bluerov2.py`
- `tests/unit/vehicles/test_vehicle_factory.py`
- `tests/unit/vehicles/test_action_spec.py`
- `tests/unit/envs/test_task_envs.py`
- `tests/unit/components/test_auto_thrust_controller.py`

### 验证命令

```bash
conda run -n auv pytest tests/unit/vehicles/test_bluerov2.py tests/unit/vehicles/test_vehicle_factory.py tests/unit/vehicles/test_action_spec.py
conda run -n auv pytest tests/unit/envs/test_task_envs.py -k bluerov2
conda run -n auv pytest tests/unit/components/test_auto_thrust_controller.py
conda run -n auv pytest tests/unit/
conda run -n auv pytest tests/integration/
```

### 验证结果

- `tests/unit/`：`430 passed`
- `tests/integration/`：`192 passed, 1 skipped`

## 影响范围

本次变更直接影响：

- `gym_ocean/vehicles/` 载具体系
- `gym_ocean/__init__.py` 公共导出
- `HoverEnv` 对全驱动车的接入能力
- 与 `action_spec` 相关的动作空间构建和测试

本次变更未涉及：

- 默认 `hover` 配置切换
- 基于 `bluerov2` 的专用控制器或 residual baseline
- `AUTO` 模式下的多通道悬停控制策略

## 后续建议

如果后续把 `BlueROV2 Heavy` 作为 `hover` 主车使用，建议继续做三件事：

1. 为 `hover/default.yaml` 单独提供 `bluerov2` 预设
2. 为全驱动悬停任务设计专用 baseline controller，而不是沿用鱼雷型 `[thrust, rudder, elevator]` 控制器
3. 重新审视 `AUTO` 模式在全驱动车上的语义，避免保留仅适用于巡航型 AUV 的 surge PI 假设
