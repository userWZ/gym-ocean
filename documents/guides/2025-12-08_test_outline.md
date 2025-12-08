# gym-ocean 测试大纲

## 测试结构

```
tests/
├── conftest.py                      # 共享 fixtures
├── README.md                        # 测试说明
├── test_gaussian_ou.py              # 高斯/OU 过程测试
├── unit/                            # 单元测试
│   ├── test_auv.py                  # AUV 基础测试
│   ├── test_navigation.py           # 导航组件测试
│   ├── test_ntnu_vehicle.py         # NTNU 载具测试
│   ├── test_ocean.py                # 海洋/地形测试
│   ├── test_ocean_current_coupling.py  # 海流耦合测试
│   ├── test_ocean_environment.py    # 海洋环境测试
│   ├── test_path_follower_correctness.py  # 路径跟踪器正确性
│   ├── test_remus100.py             # Remus100 测试
│   ├── test_simulation.py           # 仿真/积分器测试
│   ├── test_trajectory_tracker.py   # 轨迹跟踪器测试
│   └── test_vehicle_factory.py      # 载具工厂测试
└── integration/                     # 集成测试
    ├── test_auv_integration.py      # AUV 集成测试
    ├── test_complete_simulation.py  # 完整仿真测试
    ├── test_remus100_env.py         # Remus100 环境测试
    └── test_rendering.py            # 渲染测试
```

## 测试命令

```bash
# 运行所有测试
pytest tests/

# 只运行单元测试
pytest tests/unit/

# 只运行集成测试
pytest tests/integration/

# 运行快速测试（排除慢速标记）
pytest -m "not slow"

# 运行特定测试文件
pytest tests/unit/test_navigation.py -v

# 运行并显示覆盖率
pytest --cov=gym_ocean --cov-report=term-missing

# 排除渲染测试（无头环境）
pytest tests/ --ignore=tests/integration/test_rendering.py
```

## 单元测试详情

### test_auv.py
- `TestRemus100ConfigLegacy`: Remus100 配置测试
  - `test_default_config`: 默认配置验证
  - `test_custom_config`: 自定义配置验证
  - `test_config_to_dict`: 配置序列化
- `TestAUVKinematics`: AUV 运动学测试
  - `test_euler_to_rotation_matrix`: 欧拉角转旋转矩阵
  - `test_body_to_world_velocity`: 体坐标系到世界坐标系速度转换
  - `test_smallest_signed_angle`: 最小有符号角度计算
- `TestRemus100Integration`: Remus100 集成测试
  - `test_creation`: 创建测试
  - `test_reset`: 重置测试
  - `test_step`: 步进测试
  - `test_properties`: 属性访问
  - `test_energy_tracking`: 能量跟踪

### test_navigation.py
- `TestPathFollower`: 路径跟踪器测试
  - `test_initialization`: 初始化验证
  - `test_reset`: 重置功能
  - `test_error_normalization`: 误差归一化
- `TestWaypointManager`: 航点管理器测试
  - `test_initialization`: 初始化验证
  - `test_waypoint_reaching`: 航点到达检测
  - `test_get_current_waypoint`: 获取当前航点
  - `test_goal_distance`: 目标距离计算
  - `test_completion`: 完成检测

### test_path_follower_correctness.py
- `test_geomutils_integration`: 几何工具集成测试
- `test_position_errors_calculation`: 位置误差计算
- `test_guidance_computation`: 制导计算
- `test_heading_error_relative_to_desired`: 航向误差相对于期望值
- `test_complete_update_cycle`: 完整更新周期
- `test_speed_error_calculation`: 速度误差计算
- `test_normalized_errors`: 归一化误差
- `test_speed_control_disabled`: 速度控制禁用
- `test_speed_control_enabled`: 速度控制启用
- `test_speed_control_requires_velocity`: 速度控制需要速度输入

### test_trajectory_tracker.py
- `TestTrajectory`: 轨迹类测试
  - `test_trajectory_creation`: 轨迹创建
  - `test_trajectory_position`: 位置插值
  - `test_trajectory_velocity`: 速度计算
  - `test_trajectory_attitude`: 姿态计算
  - `test_trajectory_completion`: 完成检测
  - `test_trajectory_invalid_inputs`: 无效输入处理
- `TestTrajectoryTracker`: 轨迹跟踪器测试
  - `test_tracker_initialization`: 初始化
  - `test_tracker_with_scalar_gains`: 标量增益
  - `test_tracker_reset`: 重置
  - `test_tracker_update_zero_error`: 零误差更新
  - `test_tracker_update_with_position_error`: 位置误差更新
  - `test_tracker_update_with_velocity_error`: 速度误差更新
  - `test_tracker_feedforward`: 前馈控制
  - `test_tracker_normalized_errors`: 归一化误差
  - `test_tracker_errors`: 误差存储验证
- `TestTrajectoryHelpers`: 轨迹辅助函数测试
  - `test_constant_velocity_trajectory`: 恒速轨迹创建

### test_ocean.py
- `TestTerrain`: 地形测试
  - `test_generate_flat`: 平坦地形生成
  - `test_generate_slope`: 坡度地形生成
  - `test_seafloor_z_query`: 海底深度查询
  - `test_water_depth_query`: 水深查询
  - `test_safety_check`: 安全检查
  - `test_clearance`: 间隙计算
  - `test_safe_depth_range`: 安全深度范围
- `TestTerrainGenerator`: 地形生成器测试
  - `test_add_seamount`: 添加海山
  - `test_add_canyon`: 添加峡谷
- `TestTerrainPresets`: 地形预设测试
  - `test_seamount_chain`: 海山链
  - `test_submarine_canyon`: 海底峡谷
- `TestPathValidation`: 路径验证测试
  - `test_is_path_valid`: 路径有效性检查
  - `test_constrain_waypoints`: 航点约束

### test_ocean_environment.py
- `TestMeanCurrentConfig`: 平均海流配置测试
- `TestMeanCurrent`: 平均海流测试
  - `test_initialization`: 初始化
  - `test_disabled_returns_zero`: 禁用返回零
  - `test_velocity_direction`: 速度方向
  - `test_depth_decay`: 深度衰减
  - `test_tidal_variation`: 潮汐变化
- `TestTurbulence`: 湍流测试
  - `test_initialization`: 初始化
  - `test_disabled_returns_zero`: 禁用返回零
  - `test_ou_process_statistics`: OU 过程统计
  - `test_reset_clears_state`: 重置清除状态
- `TestEddyField`: 涡流场测试
  - `test_initialization`: 初始化
  - `test_disabled_returns_zero`: 禁用返回零
  - `test_random_eddy_generation`: 随机涡流生成
  - `test_fixed_eddies`: 固定涡流
  - `test_rankine_vortex_profile`: Rankine 涡旋剖面
  - `test_vortex_tangential_direction`: 涡旋切向方向
- `TestOceanEnvironment`: 海洋环境综合测试
  - `test_default_initialization`: 默认初始化
  - `test_from_preset_calm`: calm 预设
  - `test_from_preset_moderate`: moderate 预设
  - `test_from_preset_rough`: rough 预设
  - `test_from_difficulty`: 难度设置
  - `test_reset_reproducibility`: 重置可重复性
  - `test_simulate_step_advances_time`: 步进时间推进
  - `test_get_velocity_body`: 体坐标系速度
  - `test_callable_interface`: 可调用接口
  - `test_get_info`: 信息获取
- `TestPresets`: 预设测试
  - `test_all_presets_exist`: 所有预设存在
  - `test_get_ocean_preset_valid`: 有效预设获取
  - `test_get_ocean_preset_invalid`: 无效预设处理
  - `test_get_ocean_preset_with_overrides`: 预设覆盖
  - `test_calm_preset_has_no_currents`: calm 无海流
  - `test_rough_preset_has_all_components`: rough 包含所有组件

### test_ocean_current_coupling.py
- `TestOceanCurrentCoupling`: 海流耦合测试
  - `test_no_current_baseline`: 无海流基线
  - `test_current_affects_motion`: 海流影响运动
  - `test_relative_velocity_computation`: 相对速度计算
  - `test_tailwind_reduces_drag`: 顺流减小阻力
  - `test_crosswind_causes_drift`: 横流引起漂移
  - `test_current_velocity_body_frame`: 体坐标系海流速度
  - `test_stationary_auv_in_current`: 静止 AUV 在海流中
- `TestOceanEnvironmentIntegration`: 海洋环境集成测试
  - `test_ocean_preset_calm`: calm 预设
  - `test_ocean_preset_moderate`: moderate 预设
  - `test_ocean_preset_rough`: rough 预设
  - `test_ocean_time_evolution`: 时间演化

### test_remus100.py
- `TestRemus100Config`: 配置测试
  - `test_basic_parameters`: 基础参数
  - `test_mass_computation`: 质量计算
  - `test_inertia_computation`: 惯性计算
  - `test_lamb_factors`: Lamb 因子
  - `test_buoyancy`: 浮力
- `TestRemus100Dynamics`: 动力学测试
  - `test_mass_matrices`: 质量矩阵
  - `test_coriolis_skew_symmetry`: 科里奥利力反对称性
  - `test_damping_matrix`: 阻尼矩阵
  - `test_restoring_forces_equilibrium`: 恢复力平衡
  - `test_hydrodynamic_forces_zero_velocity`: 零速度水动力
  - `test_dynamics_integration`: 动力学积分
- `TestRemus100Actuators`: 执行器测试
  - `test_control_saturation`: 控制饱和
  - `test_propeller_thrust_zero_rpm`: 零转速推力
  - `test_propeller_thrust_positive`: 正推力
  - `test_control_surface_forces_neutral`: 中性控制面力
  - `test_rudder_sway_force`: 舵横向力
  - `test_elevator_heave_force`: 升降舵垂向力
  - `test_actuator_dynamics`: 执行器动力学
  - `test_power_consumption`: 功率消耗
- `TestRemus100Integration`: 集成测试
  - `test_initialization`: 初始化
  - `test_reset`: 重置
  - `test_step_still_water`: 静水步进
  - `test_step_with_current`: 有海流步进
  - `test_rudder_yaw_response`: 舵偏航响应
  - `test_elevator_pitch_response`: 升降舵俯仰响应
  - `test_energy_tracking`: 能量跟踪
  - `test_numerical_stability_long_run`: 长时间数值稳定性

### test_ntnu_vehicle.py
- `test_ntnu_initialization`: 初始化测试
- `test_ntnu_reset`: 重置测试
- `test_ntnu_step`: 步进测试
- `test_ntnu_actuators`: 执行器测试
- `test_ntnu_energy_tracking`: 能量跟踪
- `test_ntnu_angles`: 角度测试
- `test_ntnu_current_effects`: 海流效应
- `test_ntnu_validate_action`: 动作验证
- `test_ntnu_chi_upsilon`: 航向/俯仰角
- `test_ntnu_stability`: 稳定性
- `test_ntnu_config`: 配置测试

### test_simulation.py
- `TestIntegrators`: 积分器测试
  - `test_euler_integrator`: 欧拉积分器
  - `test_rk4_integrator`: RK4 积分器
  - `test_rk45_integrator`: RK45 积分器
- `TestCollisionDetector`: 碰撞检测器测试
  - `test_initialization`: 初始化
  - `test_collision_detection`: 碰撞检测

### test_vehicle_factory.py
- `test_create_ntnu_default`: 创建默认 NTNU
- `test_create_remus100_default`: 创建默认 Remus100
- `test_create_with_config_dict`: 使用配置字典创建
- `test_create_with_kwargs`: 使用关键字参数创建
- `test_create_invalid_type`: 无效类型处理
- `test_get_available_vehicles`: 获取可用载具
- `test_get_vehicle_info_all`: 获取所有载具信息
- `test_get_vehicle_info_specific`: 获取特定载具信息
- `test_get_vehicle_info_invalid`: 无效载具信息处理
- `test_case_insensitive`: 大小写不敏感
- `test_vehicle_functionality`: 载具功能

### test_gaussian_ou.py
- `TestGaussianEddy`: 高斯涡流测试
  - `test_gaussian_eddy_creation`: 创建
  - `test_gaussian_eddy_velocity_at_center`: 中心速度
  - `test_gaussian_eddy_decay`: 衰减
  - `test_gaussian_rotation_direction`: 旋转方向
  - `test_random_gaussian_eddies`: 随机涡流
- `TestOUProcess`: OU 过程测试
  - `test_ou_process_enabled`: 启用
  - `test_ou_process_evolution`: 演化
  - `test_ou_process_statistics`: 统计
  - `test_ou_process_affects_velocity`: 影响速度
  - `test_ou_process_info`: 信息
- `TestPresets`: 预设测试
  - `test_rough_dynamic_preset`: rough_dynamic 预设
  - `test_preset_backward_compatibility`: 向后兼容性
- `TestCombinedSystem`: 组合系统测试
  - `test_combined_system`: 组合测试

## 集成测试详情

### test_auv_integration.py
- `TestAUVIntegration`: AUV 集成测试
  - `test_auv_energy_consumption`: 能量消耗测试
- `TestNavigationIntegration`: 导航集成测试
  - `test_tracker_with_waypoint_manager`: 跟踪器与航点管理器
- `TestEnvironmentIntegration`: 环境集成测试
  - `test_env_with_auv`: 环境与 AUV 协同

### test_complete_simulation.py
- `TestCompleteSimulation`: 完整仿真测试
  - `test_minimal_simulation`: 最小仿真
  - `test_simulation_with_different_tasks`: 不同任务仿真
- `TestComponentInteraction`: 组件交互测试
  - `test_all_components_together`: 所有组件协同
- `TestSafeRLWrapper`: Safe RL 包装器测试
  - `test_safe_rl_wrapper_integration`: 集成测试

### test_remus100_env.py
- `TestRemus100Integration`: Remus100 环境集成测试
  - `test_env_creation`: 环境创建
  - `test_env_reset`: 环境重置
  - `test_env_step_calm_water`: 静水步进
  - `test_env_step_with_current`: 有海流步进
  - `test_episode_completion`: 回合完成
  - `test_control_authority`: 控制权限
  - `test_energy_tracking_in_env`: 环境中的能量跟踪
  - `test_numerical_stability_long_episode`: 长回合数值稳定性
  - `test_different_tasks`: 不同任务测试

### test_rendering.py (需要 GUI 环境)
- `TestRendering`: 渲染测试
  - `test_no_render_mode`: 无渲染模式
  - `test_human_render_mode`: 人类渲染模式
  - `test_rgb_array_render_mode`: RGB 数组渲染模式
  - `test_renderer_reset`: 渲染器重置
  - `test_multiple_renders_per_step`: 每步多次渲染
  - `test_frame_collection`: 帧收集
- `test_renderer_import`: 渲染器导入测试
- `test_render_demo_exists`: 渲染演示存在

## 共享 Fixtures (conftest.py)

| Fixture | 说明 |
|---------|------|
| `basic_config` | 基础配置字典 |
| `auv_config` | Remus100 配置 |
| `auv_instance` | Remus100 实例 |
| `path_follower` | PathFollower 实例 |
| `waypoint_manager` | WaypointManager 实例 |
| `collision_detector` | CollisionDetector 实例 |
| `task_config` | 任务配置字典 |
| `sample_state` | 示例状态向量 |
| `sample_action` | 示例动作向量 |
| `sample_waypoints` | 示例航点数组 |
| `reset_random_seed` | 自动重置随机种子 |

## 测试标记

| 标记 | 说明 |
|-----|------|
| `@pytest.mark.unit` | 单元测试 |
| `@pytest.mark.integration` | 集成测试 |
| `@pytest.mark.slow` | 慢速测试 |

## 测试统计

| 类别 | 数量 |
|-----|------|
| 单元测试 | ~150 |
| 集成测试 | ~35 |
| 总计 | ~185 |

## 已删除的测试

以下测试因依赖已删除模块而被移除：

| 测试文件 | 原因 |
|---------|------|
| `test_docking_task.py` | 依赖已删除的 `gym_ocean.tasks.DockingPrimaryTask` |
| `test_hover_task.py` | 依赖已删除的 `gym_ocean.tasks.HoverPrimaryTask` |
| `test_tasks.py` | 依赖已删除的 `gym_ocean.tasks` 模块 |
| `test_trajectory_tracking_task.py` | 依赖已删除的 `gym_ocean.tasks.TrajectoryTrackingPrimaryTask` |
| `test_scl.py` | 依赖已删除的 `gym_ocean.algorithms` 模块 |

## 更新日志

- **2025-12-08**: 更新测试大纲以反映环境继承体系重构
  - 移除 PrimaryTask 相关测试
  - 更新导航组件导入路径
  - 添加 SafeRLWrapper 集成测试
  - 简化集成测试结构
