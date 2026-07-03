---
name: auv-task-domain
description: >-
  Gym-Ocean AUV 任务与车辆领域知识手册:10 个任务环境(path/terrain/docking/hover/depth/target/
  trajectory/tidal_nav/waypoint_nav/data_collection)的目标、success 语义、观测物理量;4 种车辆
  (bluerov2/ntnu/remus100/tt_auv)动力学;海流三层合成、地形碰撞、base_env info 契约、NED 坐标系与
  安全不变量。改环境、设计 reward、排查训练异常时查询。
---
# Gym-Ocean AUV Task Domain

## 治理元数据

```yaml
tier: reference
status: active
scope: AUV 任务/车辆/海流/地形领域知识,供 env-validation、auv-reward-shaping、training-setup 查询
tool_generated_artifacts: []
```

## 目标

给出 Gym-Ocean AUV 环境的领域事实,让环境验证、reward 设计和训练排查建立在真实物理与任务语义上,
不靠猜测。所有条目附源文件;数值以代码/`gym_ocean/config/<task>/default.yaml` 为准。

## 通用约定

- **动作空间**由 `vehicle.action_spec` 决定(`gym_ocean/envs/base_env.py`):
  `thrust_mode=manual` 策略输出完整车辆动作;`thrust_mode=auto` 时欠驱动车(ntnu/remus100/tt_auv)
  thrust 通道 `[0]` 由 `AutoThrustController` PI 巡航,策略只输出 rudder+elevator(2D);bluerov2 无
  auto 通道,始终 8 维推进器。
- **通用观测**(`task_config.observe_components`,`observation/observation_utils.py`):
  `vehicle`(9:体轴相对流速 u,v,w + roll,pitch,yaw + p,q,r)、`current`(3,NED)、`fls`(默认 24)、
  `dvl`(可变)、`energy`(3:功率/累计能量/能效)。任务再追加各自任务观测。
- **reward 汇总命名不统一**(设计 reward 时注意):path/terrain/trajectory 用 `raw_*`+`weighted_*`+`total`;
  hover/waypoint/tidal 用 `r_*`+`r_*_raw`+`total`;docking/data_collection 用单键 `r_*`+`total`。

## 10 个任务速查(源:`gym_ocean/envs/<task>/env.py` + `rewards.py`)

| 任务 | 目标 | success 语义 | 关键任务观测 | reward 主项 |
| --- | --- | --- | --- | --- |
| path_following | 沿 QPMI 3D 路径跟踪到终点 | reached_goal 或 goal_distance<5m | heading_error, pitch_error | tracking(cross²+heading²+progress), waypoint_bonus, attitude, collision |
| terrain_following | 保持相对海底 clearance 前进 | 到终点 + 终端 clearance 在带内 + band occupancy≥0.85 | heading/pitch/clearance error, clearance | tracking(+pitch), clearance(band), waypoint_bonus, roll_stability, collision |
| docking | 对准 + 安全速度接触对接站 | distance≤docking ∧ alignment≤thresh ∧ contact_speed≤0.3m/s | USBL, approach/lateral speed, cone_deviation, distance | r_distance, r_alignment, r_speed, r_corridor, r_collision, r_contact(+v4) |
| hover | 定点保持抗流抗扰 | consecutive_stable≥hold_duration(100) ∧ pos<1m | 目标相对位置(3) | position_tracking(gauss), stability_bonus, velocity, attitude, energy, smoothness |
| depth_tracking | 跟踪时变深度剖面 | consecutive_on_target≥hold(depth_error<1m) | signed depth_error, target_depth_rate | depth_tracking(gauss), pitch_stability, smoothness, collision |
| target_tracking | 追踪运动目标保持距离 | tracking_stable≥hold(距离+方位+USBL detected) | USBL, 相对速度(3), distance/closing | range_tracking, bearing_alignment, speed_matching, visibility, energy |
| trajectory_tracking | 跟踪时间参数化 p_d(t) | trajectory_complete ∧ goal_distance≤thresh | pos/vel error(6), heading/pitch, elapsed_time, curvature | tracking(tanh), time_progress, attitude, completion(+50), collision |
| tidal_nav | 潮流场导航,鼓励借流 | goal_distance≤12m | delta_xy(2), goal_distance | progress, energy_efficiency(洋流助力), smoothness, collision, success(+200) |
| waypoint_nav | 依次到 N 个离散航点 | 全部航点到达 | 当前航点相对位置(3), wp_distance, reached/remaining | progress, waypoint_bonus(+50), proximity, heading_align, speed, clearance, stability |
| data_collection | 访问 Poisson 产数据节点采集 | collection_count≥max_collections | rel_to_target(3), clearance, counts, buffer_ratio | r_distance, r_collection, r_collision, r_boundary, r_terrain, r_energy, r_overflow |

## 4 种车辆速查(源:`gym_ocean/vehicles/`)

| 车辆 | 类型 | 驱动 | 关键参数 | 积分器 | auto_channels |
| --- | --- | --- | --- | --- | --- |
| bluerov2 | 全驱动 ROV/AUV,8 推进器悬停平台 | 6-DOF 全驱动,动作 8×[−1,1] | mass 13kg,浮力 1.01(略正),max_thrust 20N/推进器,safety_radius 0.35m | RK4 | `[]` |
| ntnu | 简化鱼雷型 AUV(RL 友好) | 欠驱动 `[thrust,rudder,elevator]`,14N/±30° | mass 18kg,正浮力(B=W+1N),状态即相对流速 ν_r | RK45 | `[0]` |
| remus100 | Fossen 高保真鱼雷型 | 欠驱动,thrust→RPM(max1525),舵±15° | mass≈31.9kg,中性浮力,Lamb 椭球 added mass | RK45 | `[0]` |
| tt_auv | TT-OA 兼容大型鱼雷 | 欠驱动 3 通道,thrust 0–500N,舵±25° | mass 167kg,length 2.38m,完整 6-DOF 系数 | RK4 | `[0]` |

所有车辆 12D 状态:NED 位置 + body 速度;海流每步转 body frame,`nu_r = nu - nu_c` 进水动力
(ntnu 状态本身即 ν_r)。积分器见 `vehicles/integrators.py`。

## 海流与地形

- **海流**(`environment/current/current.py`):三层合成 `V_total = V_mean + V_eddy + V_turbulence`
  (背景+潮汐+OU 慢变 / Rankine-Lamb-Oseen 涡 / OU 湍流);NED,z 向下为正;preset `calm/moderate/rough`。
  `observe_current=true` 时观测 3D NED 海流;**tidal_nav** 显式用 `energy_efficiency` 奖励借流。
- **地形**(`environment/terrain/terrain.py`):preset(flat/slope/seamount/canyon/ridge/...)+ 程序化 +
  数据驱动(.npy/CSV/NetCDF/GeoTIFF);z=0 水面、水下为负;`clearance = z_vehicle - z_seafloor`(正=离底高度)。
  **terrain_following** 用 `target_z = terrain(x,y) + clearance`;depth_tracking 与地形 decouple。

## base_env info 契约(源:`gym_ocean/envs/base_env.py`)

- `info["episode_summary"]`:steps / reward / **success**(仅 done 步为真值,非 done 恒 False)。
- `info["termination"]`:reason / terminated / truncated / success / details。
- `info["reward_terms"]`:`_compute_reward` 第二个 dict 原样写入(命名见上,不统一)。
- `info["episode"]`:仅 done 时出现,内容 = episode_summary。
- **success 来源**:`termination.success = (TerminationTracker.reason == SUCCESS)`;各任务在
  `_is_terminated()` 调 `set_success`/`check_success`。**评估 success 只能读这些字段,不从 reward 反推。**
- 核心环境**不产出 Safe-RL cost**;约束 cost 由外部 wrapper 计算。

## 物理与安全不变量

- **硬约束(truncated/立即失败)**:障碍碰撞、海底碰撞(clearance<safety_radius)、步数上限、
  姿态超限(|roll|>~1.05,|pitch|>~1.22 rad)、NaN/Inf、各任务硬阈值(cross-track、depth error、
  docking overspeed、data_collection 越界)。源:`components/safety/{collision_detector,termination_tracker}.py`。
- **软约束(reward shaping,不终止)**:能耗、离底 clearance、边界接近、动作平滑、buffer overflow。
- **注意**:`TerminationTracker.check_energy` / `check_bounds` / `check_vortex_proximity` 已实现但
  **默认未被任务 env 调用**;若要启用需在任务里显式接线。

## 坐标系与单位

- 位置 x,y,z(m,NED,水下为负);姿态 φ,θ,ψ(rad);体轴速度 u,v,w(m/s,body);角速度 p,q,r(rad/s,body)。
- 观测 vehicle 速度是**相对水体**(已扣海流);观测 current 是 NED。
- **环境内不做观测归一化**,输出 raw 物理量,`observation_space` 用物理界;归一化由训练侧
  `VecNormalize`/wrapper 负责。reward 内部可用 `chi_error = heading/π` 稳定量级,但**不进观测**。

## 领域 sanity 检查项(供 env-validation 使用)

- success 语义与该任务上表一致,且只来自 `termination.success`。
- 车辆驱动模式与 `thrust_mode` 匹配(欠驱动 auto 时策略只控 rudder/elevator)。
- 海流/地形 preset 合理,起点/航点/节点满足最小 clearance。
- 硬约束阈值(姿态、clearance、cross-track、docking 速度)与物理量级匹配,不因训练难而私自放宽。
- reward_terms 已在 info 暴露,便于 `auv-reward-shaping` 定位主导项。

## 关键文件索引

| 主题 | 文件 |
| --- | --- |
| 框架生命周期 / info | `gym_ocean/envs/base_env.py` |
| 终止原因枚举 | `gym_ocean/envs/components/safety/termination_tracker.py` |
| 观测契约 | `gym_ocean/envs/components/observation/observation_utils.py` |
| 碰撞 / 净空 | `gym_ocean/envs/components/safety/collision_detector.py` |
| 海流模型 | `gym_ocean/environment/current/current.py` |
| 地形 / query | `gym_ocean/environment/terrain/terrain.py` |
| 默认超参 | `gym_ocean/config/<task>/default.yaml` |
