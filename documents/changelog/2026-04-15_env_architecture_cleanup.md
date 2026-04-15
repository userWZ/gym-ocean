---
title: 环境架构全面精简 — 观测系统重构、安全组件整合、任务环境逐一清理
version: 1.0.0
created: 2026-04-15
updated: 2026-04-15
author: wangzihao
status: published
---

# 环境架构全面精简

## 背景

在完成观测归一化解耦（2026-04-14）后，对 `base_env.py` 及全部 10 个任务环境进行了系统性架构审查与重构，目标是消除冗余代码、统一设计模式、提升可读性。

本次变更涉及 44 个文件，净减少约 430 行代码。

## 主要变更

### 1. 观测系统迁移至组件注册模式

**文件**: `base_env.py`, `observation_utils.py`, `observation/__init__.py`

- 将观测构建逻辑从 `base_env.py` 的大型 `if/elif` 链迁移到 `observation_utils.py`，采用组件注册模式
- 引入 `ObsBounds` 和 `PhysicalRanges` 数据类管理观测范围
- 提供独立的 `build_vehicle_state`, `build_current_observation`, `build_fls_observation`, `build_dvl_observation`, `build_energy_state` 函数
- `component_bounds()` 统一返回各组件的物理范围
- `_is_component_enabled()` 同时检查配置开关和运行时可用性

### 2. 安全组件职责整合

**文件**: `collision_detector.py`, `constraint_evaluator.py`, `base_env.py`

- `CollisionDetector` 成为障碍物间距的**唯一数据源**，`ConstraintEvaluator` 不再独立计算
- `_check_base_truncation` 直接使用 `TerminationTracker.check_*` 方法的布尔返回值，移除冗余的前置条件检查
- 合并能量观测的两个开关（`observe_energy` + `energy_enabled`）为统一判定逻辑

### 3. base_env 代码整理

**文件**: `base_env.py`

- 移除 `get_termination_info()` 方法，直接通过 `env.termination_tracker` 访问
- 属性可见性优化：`_path` → `path`, `_waypoints` → `waypoints`, `_env_config` → `env_config` 等
- 所有方法添加中文 docstring
- 代码按逻辑分区（构造/Gymnasium 接口/观测系统/状态构建/安全与终止/子类扩展点）
- 新增 `_init_fls()` 和 `_init_dvl()` 辅助方法，统一传感器初始化
- `info` 字典结构标准化

### 4. waypoint_generator 完全重写

**文件**: `waypoint_generator.py`, `path_generator.py`, `generation/__init__.py`

- 删除 `WaypointConfig` dataclass
- 所有生成函数统一接受 `rng: np.random.Generator` 参数，消除全局 `np.random.seed()` 调用
- 新增 `generate_chain_waypoints()` 和 `_sample_chain_waypoint()`，从 `WaypointNavEnv` 中提取链式航点生成逻辑
- `PathGenerator.generate()` 全链路传入 `rng`

### 5. extra 配置字段提升为正式字段

**文件**: `task_config.py`, 多个 YAML 配置文件

| 环境 | 提升的字段 | 目标 dataclass |
|------|-----------|---------------|
| TerrainFollowing | `max_roll`, `max_pitch` | `TerrainFollowingTaskConfig` |
| TrajectoryTracking | `trajectory_type`, `n_laps`, `amplitude`, `randomness` | `TrajectoryTrackingTaskConfig` |

相关 YAML 文件同步更新：
- `config/trajectory_tracking/default.yaml`
- `config/residual_rl/tt_calm.yaml`
- `config/residual_rl/tt_moderate.yaml`
- `config/terrain_following/safe_rl/stage4_obstacles.yaml`

### 6. 任务环境逐一清理

#### 全环境通用修改
- 替换 `cfg`/`tc` 等缩写变量为完整名称
- 统一使用 `self._init_fls()` / `self._init_dvl()` 替代重复的手动传感器初始化
- 移除冗余的 `self._sonar_ranges` 声明
- 移除未使用的 `import gymnasium as gym`

#### 各环境特定修改

| 环境 | 修改内容 |
|------|---------|
| **PathFollowingEnv** | 移除 `self.tracker` 冗余 None 检查；`path_generator.generate` 传入 `rng` |
| **TerrainFollowingEnv** | 移除碰撞容错机制（碰撞即终止）；修正过时 docstring；移除 `extra` 解析 |
| **DockingEnv** | 移除 `getattr` 取配置；字典展开简化 `_build_task_state`；缓存 `_dock_distance` |
| **DepthTrackingEnv** | 简化冗余速度构造和 `hasattr` 检查 |
| **TrajectoryTrackingEnv** | 展开 `f = self.tracker` 别名；`extra` 字段提升为正式配置 |
| **WaypointNavEnv** | 移除内嵌生成逻辑，改用 `generate_chain_waypoints` |
| **TidalNavEnv** | 简化 `vehicle_vel_ned` 赋值，移除冗余 `hasattr` |
| **TargetTrackingEnv** | 字典展开简化 `_build_task_state`；缓存 `_compute_relative_velocity_world()` 结果 |

#### 跳过的环境
- **HoverEnv**: 全驱动 AUV 专用任务，待后续处理
- **DataCollectionEnv**: 已识别问题（死类 `SensorNodeConfig`、死变量 `_current_velocity_h`、`overflowed` 语义混淆等），留待后续处理

### 7. 下游文件同步

- `safe_rl_wrapper.py`: 更新 `max_roll`/`max_pitch` 读取方式
- `omnisafe_wrapper.py`: 适配 info 字典变更
- `algorithms/` 下多个文件: 适配 `get_termination_info` 移除
- `visualization/data_history.py`: 适配 info 字典键名变更

## 测试

- 所有单元测试和集成测试通过（已知的 PathFollowing/TerrainFollowing 观测边界测试除外，为预存问题）
- 测试文件同步更新: `test_base_env_obstacles.py`, `test_observe_energy.py`, `test_task_envs_extended.py`, `test_info_contract.py`, `test_components.py`, `test_config.py`

## 验证命令

```bash
pytest tests/unit/ -x -q
pytest tests/integration/ -x -q
```

## 影响范围

- `gym_ocean/envs/` 全部环境及基类
- `gym_ocean/envs/components/` 观测、生成、安全组件
- `gym_ocean/config/` 任务配置 dataclass 及 YAML
- `algorithms/` 评估与训练脚本
- `tests/` 单元与集成测试
