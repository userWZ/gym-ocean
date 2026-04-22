---
title: TrajectoryTracking 成功判据与环境随机性链路修复
version: 1.0.0
created: 2026-04-18
updated: 2026-04-18
author: Codex
status: published
---

# TrajectoryTracking 成功判据与环境随机性链路修复

## 背景

针对任务环境审查中确认的两个高优先级问题，本轮修改聚焦于：

1. `TrajectoryTrackingEnv` 的成功判据过于宽松，之前只要轨迹时间走完就会记为成功，无法区分“存活到终点”和“真正跟踪到终点”。
2. 环境层的随机性链路仍存在多处隐式全局 `np.random` 使用，导致 `reset(seed=...)`、`task_config.seed` 和各组件内部随机过程之间不完全一致，影响可复现性。

本轮不处理 `DockingEnv` 成功判据对齐、`HoverEnv` 任务定义调整，以及 `DataCollectionEnv` / `TargetTrackingEnv` 的轻度一致性问题。

## 变更内容

### 1. TrajectoryTracking 成功判据收紧

**文件**：
- `gym_ocean/envs/trajectory_tracking/env.py`
- `gym_ocean/envs/trajectory_tracking/rewards.py`
- `gym_ocean/config/_core/task_config.py`
- `gym_ocean/config/trajectory_tracking/default.yaml`
- `gym_ocean/envs/components/safety/termination_tracker.py`

主要修改：

- 为 `TrajectoryTrackingTaskConfig` 新增正式字段 `goal_threshold`，默认值为 `5.0` 米。
- `TrajectoryTrackingEnv` 保持“轨迹时间结束即结束 episode”的行为不变，但：
  - 仅当 `trajectory_complete=True` 且终点误差 `goal_distance <= goal_threshold` 时，才通过 `TerminationReason.SUCCESS` 记为成功。
  - 若轨迹时间结束但终点误差未达标，则以新的 `TerminationReason.GOAL_NOT_REACHED` 截断结束。
- 在 `state_dict` 中新增 `terminal_goal_reached`，用于显式表达终点精度是否达标。
- `TrajectoryTrackingReward` 的 `completion_bonus` 改为只在真实成功时发放，不再对“时间结束但未跟踪到位”的回合给完成奖励。

这样修改后，`TrajectoryTrackingEnv` 的任务语义从“活到轨迹末端”修正为“按时跑完整条轨迹，并在终点保持足够小的误差”。

### 2. BaseAUVEnv 统一 reset seed 解析逻辑

**文件**：
- `gym_ocean/envs/base_env.py`

主要修改：

- 新增 `_resolve_reset_seed()`，统一解析本回合有效 seed，优先级为：
  1. `env.reset(seed=...)`
  2. `task_config.seed`
  3. `env.seed`
- 将解析出的有效 seed 回填到 `self._episode_seed`，并在 reset 时同步到：
  - Gymnasium `self.np_random`
  - 全局 `np.random.seed(...)`（用于兼容仍未完全重构的历史代码）
  - `environs_config.seed`
  - `environs_config.current.seed`
- 新增 `_get_component_seed(component_name)`，用于从回合 seed 派生组件级 seed，避免传感器噪声直接扰动主 RNG 序列。

这一步把环境级 seed 入口明确固定下来，为后续组件去全局随机化提供了稳定基础。

### 3. Trajectory 生成链路改为可接收环境 RNG

**文件**：
- `gym_ocean/envs/components/generation/trajectory_generator.py`
- `gym_ocean/envs/trajectory_tracking/env.py`

主要修改：

- `generate_trajectory()` 新增可选参数 `rng`，优先使用调用方传入的 `np.random.Generator`，只有未提供时才回退到 `config.seed`。
- `TrajectoryTrackingEnv._task_reset()` 改为将 `self.np_random` 显式传入轨迹生成器。
- `_get_trajectory_config()` 同时保留 `task_config.seed` 到 `TrajectoryConfig.seed`，兼容没有显式传 `reset(seed=...)` 的场景。

这样做后：

- `reset(seed=...)` 会真正控制轨迹形状随机性；
- 仅设置 `task_config.seed` 时也能保持轨迹可复现；
- 轨迹生成与其他任务生成器的 RNG 传递风格保持一致。

### 4. 障碍物生成与移动障碍物内部随机过程去全局化

**文件**：
- `gym_ocean/envs/components/obstacles/generator.py`
- `gym_ocean/envs/components/obstacles/models.py`
- `gym_ocean/envs/base_env.py`

主要修改：

- `ObstacleGenerator.generate()` 新增 `rng` 参数，并由 `BaseAUVEnv._generate_obstacles()` 统一传入 `self.np_random`。
- 障碍物位置、半径、运动模式、移动参数、随机方向等采样全面改为使用传入 `rng`。
- `MovingObstacle` 新增内部 `rng`，线性随机方向、随机游走初始化和更新都不再依赖全局 `np.random`。
- 历史辅助函数 `create_obstacles_on_path()` 和 `create_random_obstacles()` 也改为使用局部 `default_rng(seed)`。

结果是：

- 同 seed 下，障碍物生成结果和移动轨迹严格一致；
- 障碍物组件不再通过隐式全局随机状态污染其他模块。

### 5. DVL 噪声在各任务环境 reset 中与 episode seed 对齐

**文件**：
- `gym_ocean/envs/path_following/env.py`
- `gym_ocean/envs/terrain_following/env.py`
- `gym_ocean/envs/hover/env.py`
- `gym_ocean/envs/depth_tracking/env.py`
- `gym_ocean/envs/target_tracking/env.py`
- `gym_ocean/envs/data_collection/env.py`
- `gym_ocean/envs/docking/env.py`
- `gym_ocean/envs/tidal_nav/env.py`
- `gym_ocean/envs/trajectory_tracking/env.py`
- `gym_ocean/envs/waypoint_nav/env.py`

主要修改：

- 所有启用 DVL 的任务环境在 `_task_reset()` 中不再调用裸 `self.dvl.reset()`。
- 统一改为：

```python
self.dvl.reset(seed=self._get_component_seed("dvl"))
```

这样做的目的是：

- 保证同一个 episode seed 下，DVL 噪声完全可复现；
- 同时让 DVL 拥有与主环境独立但稳定的随机流，不与其他任务场景采样互相干扰。

### 6. 洋流 eddy 生成种子传递修正

**文件**：
- `gym_ocean/environment/current/preset.py`
- `gym_ocean/environment/current/generator.py`

主要修改：

- `CurrentPreset.from_config()` 现在优先读取 `CurrentConfig.seed`，只有未配置时才回退到随机生成 `current_seed`。
- `EddyGenerator.generate_constrained()` 新增 `rng` 参数，并由 `CurrentPreset` 显式传入。
- 约束 eddy 生成时的边界检查从“固定用最大半径估计 margin”改为“按当前候选半径计算 margin”，避免在较小仿真边界下直接触发 `high - low < 0` 的无解报错。

这不仅提升了可复现性，也修复了 `rough` 洋流预设在部分较小边界配置下的潜在运行时错误。

### 7. 观测边界修正

**文件**：
- `gym_ocean/envs/components/observation/observation_utils.py`

主要修改：

- 将 `energy_efficiency` 观测的物理上界从 `2.0` 调整为 `100.0`。

原因是集成测试显示 `TerrainFollowingEnv` 在早期高进度/低能耗阶段会出现效率值超过旧上界的情况，导致 `observation_space.contains(obs)` 偶发失败。该问题属于旧 bounds 过紧，不是本轮 seed 修复引入的新问题。

## 测试与验证

本轮新增或更新了与本次修改直接对应的测试：

- `tests/unit/envs/test_task_envs_extended.py`
  - `TrajectoryTrackingEnv` 成功/失败终点语义
  - `task_config.seed` 控制轨迹生成
  - DVL 噪声在同 seed 下可复现
- `tests/unit/envs/test_rewards.py`
  - `completion_bonus` 仅在真实成功时发放
- `tests/unit/components/test_generators.py`
  - eddy 生成同 seed 可复现
  - 障碍物生成与移动过程同 RNG 可复现
- `tests/unit/components/test_components.py`
  - 新增 `TerminationReason.GOAL_NOT_REACHED` 的分类断言
- `tests/unit/envs/test_base_env_obstacles.py`
  - 适配 `ObstacleGenerator.generate(..., rng=...)`

验证命令：

```bash
conda run -n auv pytest tests/unit/
conda run -n auv pytest tests/integration/
```

验证结果：

- `tests/unit/`: `417 passed, 1 warning`
- `tests/integration/`: `192 passed, 1 skipped, 1 warning`

## 影响范围

- **直接行为变化**
  - `TrajectoryTrackingEnv` 的 `success rate` 会更严格，也更符合任务定义。
  - 轨迹完成但终点误差过大的 episode 将不再被误记为成功。
- **实验复现性**
  - 轨迹、障碍物、移动障碍物、DVL 噪声、rough 洋流下的 eddy 生成，在同 seed 下现在更稳定且可解释。
- **未在本轮处理**
  - `DockingEnv` 成功判据与漏斗几何奖励的一致性问题仍保留，待后续单独实现。
  - `HoverEnv` 任务定义调整、`DataCollectionEnv` / `TargetTrackingEnv` 的轻度一致性问题未在本轮修改。
