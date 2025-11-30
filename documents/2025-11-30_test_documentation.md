# Gym-Ocean 测试文档

本文档详细描述了 Gym-Ocean 项目中所有测试文件及其测试内容。

---

## 目录结构

```
tests/
├── conftest.py                          # 共享 fixtures
├── test_gaussian_ou.py                  # 高斯涡流和 OU 过程测试
├── unit/                                # 单元测试
│   ├── test_auv.py                      # AUV 组件测试
│   ├── test_simulation.py               # 仿真组件测试
│   ├── test_navigation.py               # 导航组件测试
│   ├── test_path_follower_correctness.py # 路径跟踪器正确性测试
│   ├── test_trajectory_tracker.py       # 轨迹跟踪器测试
│   ├── test_ocean_environment.py        # 海洋环境系统测试
│   ├── test_ocean.py                    # 地形模型测试
│   ├── test_ocean_current_coupling.py   # 海流耦合测试
│   ├── test_trajectory_tracking_task.py # 轨迹跟踪任务测试
│   └── test_tasks.py                    # 任务系统测试
└── integration/                         # 集成测试
    ├── test_rendering.py                # 渲染功能测试
    ├── test_auv_integration.py          # AUV 集成测试
    └── test_complete_simulation.py      # 完整仿真测试
```

---

## 共享 Fixtures (conftest.py)

### 配置 Fixtures

| Fixture 名称 | 描述 |
|-------------|------|
| `basic_config` | 基础配置字典，包含 step_size、max_t_steps、sensor 配置等 |
| `auv_config` | AUV 配置 (AUVConfig)，mass=30.5, max_thrust=100.0 |
| `task_config` | 任务配置，包含 max_steps、max_cross_track_error 等 |

### 组件 Fixtures

| Fixture 名称 | 描述 |
|-------------|------|
| `auv_instance` | 已重置的 AUV 实例 |
| `path_follower` | PathFollower 实例 (lookahead_distance=10.0) |
| `waypoint_manager` | WaypointManager 实例，包含 5 个默认航点 |
| `episode_manager` | EpisodeManager 实例 |
| `physics_engine` | AnalyticalPhysicsEngine 实例 |
| `path_following_primary_task` | 路径跟踪主任务实例 |
| `hover_primary_task` | 悬停主任务实例 |
| `reward_composer` | 奖励组合器实例 |
| `cost_composer` | 代价组合器实例 |

### 测试数据 Fixtures

| Fixture 名称 | 描述 |
|-------------|------|
| `sample_state` | 12 维状态向量 [位置, 姿态, 速度, 角速度] |
| `sample_action` | 3 维动作向量 [推力, 舵角, 升降舵] |
| `sample_waypoints` | 3 个样本航点数组 |
| `reset_random_seed` | 自动重置随机种子为 42 |

---

## 单元测试详细说明

### 1. test_auv.py - AUV 组件测试

#### TestAUVConfig - AUV 配置测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_default_config` | 测试默认配置创建，验证 mass=30.5, step_size=0.1, max_thrust=100.0 |
| `test_custom_config` | 测试自定义配置，验证自定义参数正确设置 |
| `test_config_to_dict` | 测试配置转换为字典格式 |

#### TestAUVKinematics - AUV 运动学测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_euler_to_rotation_matrix` | 测试欧拉角到旋转矩阵的转换，包括零角度和 90° 偏航 |
| `test_body_to_world_velocity` | 测试体坐标系到世界坐标系的速度变换 |
| `test_smallest_signed_angle` | 测试角度包装到 [-π, π] 范围 |

#### TestAUVDynamics - AUV 动力学测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_mass_matrix` | 测试质量矩阵计算，验证 6×6 维度、正对角线、对称性 |
| `test_damping_matrix` | 测试阻尼矩阵计算，验证维度和非零对角元素 |
| `test_restoring_forces` | 测试重力/浮力恢复力计算 |

#### TestAUVActuators - AUV 执行器测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_initialization` | 测试执行器初始化状态 (推力=0, 舵角=0 等) |
| `test_set_controls` | 测试控制输入设置和饱和限制 |
| `test_power_consumption` | 测试功率和能量消耗计算 |

#### TestAUVIntegration - AUV 集成测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_creation` | 测试 AUV 实例创建 |
| `test_reset` | 测试 AUV 重置功能，验证状态归零 |
| `test_step` | 测试 AUV 单步仿真，验证状态变化 |
| `test_properties` | 测试所有属性返回正确维度 (位置、速度、姿态等) |
| `test_energy_tracking` | 测试能量消耗跟踪和累积 |

---

### 2. test_simulation.py - 仿真组件测试

#### TestIntegrators - 数值积分器测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_euler_integrator` | 测试欧拉积分，验证 dy/dt=y 的数值解 |
| `test_rk4_integrator` | 测试 RK4 积分，验证衰减方程精度 |
| `test_rk45_integrator` | 测试 RK45 积分，验证谐振子能量守恒 |

#### TestEpisodeManager - 回合管理器测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_initialization` | 测试管理器初始化状态 |
| `test_reset` | 测试重置功能，验证步数和奖励归零 |
| `test_step_tracking` | 测试步骤跟踪和历史记录 |
| `test_truncation` | 测试截断条件 (最大步数、最小奖励) |
| `test_episode_statistics` | 测试回合统计信息收集 |

#### TestPhysicsEngine - 物理引擎测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_initialization` | 测试物理引擎初始化 |
| `test_reset` | 测试时间重置 |
| `test_collision_detection` | 测试碰撞检测功能 |

---

### 3. test_navigation.py - 导航组件测试

#### TestPathFollower - 路径跟踪器测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_initialization` | 测试初始化状态 (lookahead_distance、progress 等) |
| `test_reset` | 测试重置功能 |
| `test_error_normalization` | 测试误差归一化到 [-1, 1] 范围 |

#### TestWaypointManager - 航点管理器测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_initialization` | 测试航点管理器初始化 |
| `test_waypoint_reaching` | 测试航点到达检测 |
| `test_get_current_waypoint` | 测试获取当前航点 |
| `test_goal_distance` | 测试到目标距离计算 |
| `test_completion` | 测试完成检测 |

---

### 4. test_path_follower_correctness.py - 路径跟踪器正确性测试

| 测试函数 | 测试内容 |
|---------|----------|
| `test_geomutils_integration` | 测试 geomutils 工具函数 (旋转矩阵、角度包装) |
| `test_position_errors_calculation` | 测试横向误差和高度误差计算 |
| `test_guidance_computation` | 测试引导指令计算 (期望航向、俯仰) |
| `test_heading_error_relative_to_desired` | 测试航向误差相对于期望航向计算 |
| `test_complete_update_cycle` | 测试完整更新周期 |
| `test_speed_error_calculation` | 测试速度误差计算 |
| `test_normalized_errors` | 测试归一化误差输出 |
| `test_speed_control_disabled` | 测试禁用速度控制模式 |
| `test_speed_control_enabled` | 测试启用速度控制模式 |
| `test_speed_control_requires_velocity` | 测试速度控制需要速度输入 |

---

### 5. test_trajectory_tracker.py - 轨迹跟踪器测试

#### TestTrajectory - 轨迹类测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_trajectory_creation` | 测试轨迹创建 (时间边界、持续时间) |
| `test_trajectory_position` | 测试位置插值 |
| `test_trajectory_velocity` | 测试速度计算 |
| `test_trajectory_attitude` | 测试姿态 (航向角) 计算 |
| `test_trajectory_completion` | 测试完成状态检测 |
| `test_trajectory_invalid_inputs` | 测试无效输入错误处理 |

#### TestTrajectoryTracker - 轨迹跟踪器测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_tracker_initialization` | 测试跟踪器初始化 (增益矩阵、前馈) |
| `test_tracker_with_scalar_gains` | 测试标量增益转换为矩阵 |
| `test_tracker_reset` | 测试重置功能 |
| `test_tracker_update_zero_error` | 测试零误差更新 |
| `test_tracker_update_with_position_error` | 测试位置误差修正 |
| `test_tracker_update_with_velocity_error` | 测试速度误差修正 |
| `test_tracker_feedforward` | 测试前馈控制 |
| `test_tracker_normalized_errors` | 测试归一化误差 |
| `test_tracker_metrics` | 测试跟踪性能指标 |

#### TestTrajectoryHelpers - 轨迹辅助函数测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_constant_velocity_trajectory` | 测试恒速轨迹生成 |

---

### 6. test_ocean_environment.py - 海洋环境系统测试

#### TestMeanCurrentConfig - 平均海流配置测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_default_config` | 测试默认配置 |
| `test_custom_config` | 测试自定义配置 (强度、方向、潮汐) |

#### TestMeanCurrent - 平均海流测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_initialization` | 测试初始化 |
| `test_disabled_returns_zero` | 测试禁用时返回零速度 |
| `test_velocity_direction` | 测试速度方向 (北向、东向) |
| `test_depth_decay` | 测试深度衰减效应 |
| `test_tidal_variation` | 测试潮汐变化效应 |

#### TestTurbulence - 湍流测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_initialization` | 测试初始化 |
| `test_disabled_returns_zero` | 测试禁用时返回零速度 |
| `test_ou_process_statistics` | 测试 OU 过程统计特性 (均值、方差) |
| `test_reset_clears_state` | 测试重置清除状态 |

#### TestEddyField - 涡流场测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_initialization` | 测试初始化 |
| `test_disabled_returns_zero` | 测试禁用时返回零速度 |
| `test_random_eddy_generation` | 测试随机涡流生成 (边界、参数范围) |
| `test_fixed_eddies` | 测试固定涡流配置 |
| `test_rankine_vortex_profile` | 测试 Rankine 涡旋速度剖面 |
| `test_vortex_tangential_direction` | 测试涡旋切向速度方向 |

#### TestOceanEnvironment - 复合海洋环境测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_default_initialization` | 测试默认初始化 |
| `test_from_preset_calm` | 测试 calm 预设 (无海流) |
| `test_from_preset_moderate` | 测试 moderate 预设 |
| `test_from_preset_rough` | 测试 rough 预设 |
| `test_from_difficulty` | 测试难度级别插值 |
| `test_reset_reproducibility` | 测试重置可重复性 |
| `test_simulate_step_advances_time` | 测试时间步进 |
| `test_get_velocity_body` | 测试体坐标系速度变换 |
| `test_callable_interface` | 测试可调用接口 |
| `test_get_info` | 测试信息获取 |

#### TestPresets - 预设测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_all_presets_exist` | 测试所有预设存在 |
| `test_get_ocean_preset_valid` | 测试获取有效预设 |
| `test_get_ocean_preset_invalid` | 测试无效预设报错 |
| `test_get_ocean_preset_with_overrides` | 测试带覆盖参数的预设 |
| `test_calm_preset_has_no_currents` | 测试 calm 预设无海流 |
| `test_rough_preset_has_all_components` | 测试 rough 预设包含所有组件 |

---

### 7. test_ocean.py - 地形模型测试

#### TestTerrain - 地形测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_initialization` | 测试地形初始化 (默认深度) |
| `test_depth_query` | 测试位置深度查询 |
| `test_safety_check` | 测试海底安全裕度检查 |
| `test_clearance` | 测试离底高度计算 |

---

### 8. test_ocean_current_coupling.py - 海流耦合测试

#### TestOceanCurrentCoupling - 海���耦合效应测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_no_current_baseline` | 测试无海流基线运动 |
| `test_current_affects_motion` | 测试海流对轨迹的影响 |
| `test_relative_velocity_computation` | 测试相对速度计算 |
| `test_tailwind_reduces_drag` | 测试顺流减小阻力 |
| `test_crosswind_causes_drift` | 测试侧向海流造成漂移 |
| `test_current_velocity_body_frame` | 测试体坐标系海流速度变换 |
| `test_stationary_auv_in_current` | 测试静止 AUV 在海流中的漂移 |

#### TestOceanEnvironmentIntegration - 海洋环境集成测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_ocean_preset_calm` | 测试 calm 预设产生极小海流 |
| `test_ocean_preset_moderate` | 测试 moderate 预设产生明显海流 |
| `test_ocean_preset_rough` | 测试 rough 预设产生显著海流 |
| `test_ocean_time_evolution` | 测试海流随时间演化 |

---

### 9. test_trajectory_tracking_task.py - 轨迹跟踪任务测试

#### TestTrajectoryTrackingPrimaryTask
| 测试方法 | 测试内容 |
|---------|----------|
| `test_initialization` | 测试任务初始化 (名称、参数) |
| `test_reset` | 测试重置功能 |
| `test_success_on_completion` | 测试轨迹完成时成功判定 |
| `test_not_terminated_when_incomplete` | 测试未完成时不终止 |
| `test_truncation_on_large_position_error` | 测试位置误差过大时截断 |
| `test_truncation_on_collision` | 测试碰撞时截断 |
| `test_info_contains_task_info` | 测试 info 字典包含任务信息 |
| `test_status_structure` | 测试 TaskStatus 结构 |

---

### 10. test_tasks.py - 任务系统测试

#### TestPathFollowingPrimaryTask
| 测试方法 | 测试内容 |
|---------|----------|
| `test_initialization` | 测试任务初始化 |
| `test_reset` | 测试重置功能 |
| `test_success_condition` | 测试成功条件 (到达目标) |
| `test_failure_conditions` | 测试失败条件 (碰撞、横向误差过大) |

#### TestHoverPrimaryTask
| 测试方法 | 测试内容 |
|---------|----------|
| `test_initialization` | 测试悬停任务初始化 |
| `test_reset` | 测试重置功能 |
| `test_success_condition` | 测试悬停成功条件 |

#### TestRewardComposer - 奖励组合器测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_create_composer` | 测试创建奖励组合器 |
| `test_compute_rewards` | 测试奖励计算 |
| `test_weight_modification` | 测试权重修改 |

#### TestCostComposer - 代价组合器测试 (Safe RL)
| 测试方法 | 测试内容 |
|---------|----------|
| `test_create_cost_composer` | 测试创建代价组合器 |
| `test_compute_costs` | 测试代价计算 (非负) |
| `test_collision_cost` | 测试碰撞产生正代价 |

#### TestTaskInterface - 任务接口测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_task_status_structure` | 测试 TaskStatus 结构 (terminated, truncated, info) |

---

### 11. test_gaussian_ou.py - 高斯涡流和 OU 过程测试

#### TestGaussianEddy - 高斯涡流测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_gaussian_eddy_creation` | 测试高斯涡流创建 |
| `test_gaussian_eddy_velocity_at_center` | 测试涡心速度为零 |
| `test_gaussian_eddy_decay` | 测试高斯速度随距离衰减 |
| `test_gaussian_rotation_direction` | 测试旋转方向 (逆时针) |
| `test_random_gaussian_eddies` | 测试随机高斯涡流生成 |

#### TestOUProcess - OU 过程测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_ou_process_enabled` | 测试 OU 过程启用 |
| `test_ou_process_evolution` | 测试 OU 过程时间演化 |
| `test_ou_process_statistics` | 测试 OU 过程统计特性 |
| `test_ou_process_affects_velocity` | 测试 OU 过程影响速度 |
| `test_ou_process_info` | 测试 OU 过程信息输出 |

#### TestPresets
| 测试方法 | 测试内容 |
|---------|----------|
| `test_rough_dynamic_preset` | 测试 rough_dynamic 预设 |
| `test_preset_backward_compatibility` | 测试预设向后兼容性 |

#### TestCombinedSystem - 组合系统测试
| 测试方法 | 测试内容 |
|---------|----------|
| `test_combined_system` | 测试高斯涡流 + OU 过程 + 湍流组合 |

---

## 集成测试详细说明

### 1. test_rendering.py - 渲染功能测试

#### TestRendering
| 测试方法 | 测试内容 |
|---------|----------|
| `test_no_render_mode` | 测试无渲染模式返回 None |
| `test_human_render_mode` | 测试 human 模式显示窗口 |
| `test_rgb_array_render_mode` | 测试 rgb_array 模式返回 numpy 数组 |
| `test_renderer_reset` | 测试渲染器在回合间正确重置 |
| `test_multiple_renders_per_step` | 测试单步多次渲染 |
| `test_frame_collection` | 测试帧收集用于视频创建 |

| 独立测试函数 | 测试内容 |
|-------------|----------|
| `test_renderer_import` | 测试 GymRenderer 可导入 |
| `test_rendering_guide_exists` | 测试渲染文档存在 |
| `test_render_demo_exists` | 测试渲染演示脚本存在 |

---

### 2. test_auv_integration.py - AUV 集成测试

#### TestAUVIntegration
| 测试方法 | 测试内容 |
|---------|----------|
| `test_auv_with_physics_engine` | 测试 AUV 与物理引擎协同工作 |
| `test_auv_with_episode_manager` | 测试 AUV 与回合管理器协同工作 |
| `test_auv_energy_consumption` | 测试不同推力下的能量消耗追踪 |

#### TestNavigationIntegration
| 测试方法 | 测试内容 |
|---------|----------|
| `test_tracker_with_waypoint_manager` | 测试路径跟踪器与航点管理器协同 |

#### TestTaskIntegration
| 测试方法 | 测试内容 |
|---------|----------|
| `test_task_with_auv` | 测试任务与 AUV 协同工作 |

---

### 3. test_complete_simulation.py - 完整仿真测试

#### TestCompleteSimulation (标记: @slow)
| 测试方法 | 测试内容 |
|---------|----------|
| `test_minimal_simulation` | 测试最小完整仿真循环 (AUV + Task + EpisodeManager) |
| `test_simulation_with_different_tasks` | 测试不同任务类型的仿真 (PathFollowing, Hover, TrajectoryTracking) |

#### TestComponentInteraction
| 测试方法 | 测试内容 |
|---------|----------|
| `test_all_components_together` | 测试所有主要组件协同工作 (AUV + PathFollower + WaypointManager + EpisodeManager + Task) |

---

## 测试标记说明

| 标记 | 描述 | 使用方法 |
|------|------|----------|
| `@pytest.mark.unit` | 单元测试 | `pytest -m unit` |
| `@pytest.mark.integration` | 集成测试 | `pytest -m integration` |
| `@pytest.mark.slow` | 慢速测试 | `pytest -m "not slow"` 跳过 |

---

## 运行测试命令

```bash
# 运行所有测试
pytest tests/

# 仅运行单元测试
pytest tests/unit/

# 仅运行集成测试
pytest tests/integration/

# 运行特定测试文件
pytest tests/unit/test_auv.py

# 运行特定测试类
pytest tests/unit/test_auv.py::TestAUVConfig

# 运行特定测试方法
pytest tests/unit/test_auv.py::TestAUVConfig::test_default_config

# 跳过慢速测试
pytest -m "not slow"

# 显示详细输出
pytest -v

# 显示覆盖率
pytest tests/ --cov=. --cov-report=term-missing
```

---

## 测试覆盖模块总结

| 模块 | 测试文件 | 主要测试内容 |
|------|----------|--------------|
| `vehicles/auv/` | `test_auv.py` | AUV 配置、运动学、动力学、执行器 |
| `simulation/` | `test_simulation.py` | 积分器、回合管理、物理引擎 |
| `navigation/` | `test_navigation.py`, `test_path_follower_correctness.py`, `test_trajectory_tracker.py` | 路径跟踪、航点管理、轨迹跟踪 |
| `environment/ocean/` | `test_ocean_environment.py`, `test_ocean_current_coupling.py`, `test_gaussian_ou.py` | 海流、涡流、湍流、耦合效应 |
| `environment/terrain/` | `test_ocean.py` | 地形模型 |
| `tasks/` | `test_tasks.py`, `test_trajectory_tracking_task.py` | 任务系统、奖励/代价组合 |
| `utils/` | `test_rendering.py` | 渲染功能 |
| 集成 | `test_auv_integration.py`, `test_complete_simulation.py` | 组件协同、完整仿真 |
