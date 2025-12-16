# PathColav3d vs PathFollowingEnv 一致性比较

## 概述

本文档比较 `gym_auv/envs/pathcolav3d.py` (PathColav3d) 和 `gym_ocean/envs/path_following/env.py` (PathFollowingEnv) 两个环境的实现差异。

---

## 1. 架构设计差异

| 方面 | PathColav3d (gym_auv) | PathFollowingEnv (gym_ocean) |
|------|----------------------|------------------------------|
| **继承结构** | 直接继承 `gym.Env` | 继承 `BaseAUVEnv` (模块化设计) |
| **代码风格** | 单文件实现 (~817行) | 多文件组件化 (~273行 env + ~671行 base) |
| **配置系统** | `env_config` 字典直接注入属性 | `EnvConfig` 数据类 + YAML 配置 |
| **组件化** | 内嵌所有功能 | 独立组件 (SensorSystem, ObservationManager 等) |

---

## 2. 动作空间

### PathColav3d
```python
# 3D 动作空间: [推力, 舵角, 升降舵角]
self.action_space = gym.spaces.Box(
    low=np.array([0, -1, -1], dtype=np.float32),
    high=np.array([1, 1, 1], dtype=np.float32)
)
```

### PathFollowingEnv
```python
# 自动推力模式: 2D 动作空间 [舵角, 升降舵角]
if self.thrust_mode == ThrustControlMode.AUTO:
    self.action_space = gym.spaces.Box(
        low=np.array([-1.0, -1.0], dtype=np.float32),
        high=np.array([1.0, 1.0], dtype=np.float32)
    )
# 手动推力模式: 3D 动作空间 [推力, 舵角, 升降舵角]
else:
    self.action_space = gym.spaces.Box(
        low=np.array([0.0, -1.0, -1.0], dtype=np.float32),
        high=np.array([1.0, 1.0, 1.0], dtype=np.float32)
    )
```

**差异**: gym_ocean 支持自动推力模式 (AutoThrustController 通过 PI 控制器维持巡航速度)，减少 RL 训练的动作空间维度。

---

## 3. 观测空间

### PathColav3d 观测结构 (共 n_observations 维)
```
[0-8]   AUV 状态: u, v, w, φ, θ, ψ, p, q, r (9维)
[9-11]  海流: current_x, current_y, current_z (3维)
[12-13] 误差: chi_error, upsilon_error (2维)
[14+]   声纳: sensor_input_size[0] * sensor_input_size[1]
[+3]    能量 (可选): power, total_energy, efficiency
```

### PathFollowingEnv 观测结构
通过 `ObservationManager.observe()` 构建:
```
- 车辆状态 (速度、姿态、角速度)
- 海流分量 (可选)
- 导航误差 (chi_error, upsilon_error)
- 声纳读数 (下采样后)
- 能量数据 (可选)
- 地形高度 (可选)
```

**差异**: 结构类似，但 gym_ocean 通过 `ObservationManager` 组件化管理，更易扩展。

---

## 4. 奖励函数比较

### PathColav3d 奖励组件

| 组件 | 计算方式 |
|------|----------|
| **path_tracking** | `-(e² * k_cross_track + chi_error² * k_heading + upsilon_error² * k_pitch) + progress * k_progress` |
| **completion** | 到达目标 → `completion_bonus` (默认100) |
| **control_quality** | `-action_change * k_smoothness - action² * k_control_efficiency + energy_reward` |
| **motion_stability** | `-(roll² + pitch²) * k_attitude - yaw_rate² * k_yaw_rate` |

**总奖励**: `sum(reward_components.values())`

### PathFollowingEnv 奖励组件

| 组件 | 权重 (默认) | 计算方式 |
|------|-------------|----------|
| **progress** | +1.0 | `delta_progress * 10` |
| **cross_track** | -0.1 | `cte / max_cross_track_error` |
| **heading** | -0.05 | `heading_error` |
| **collision** | -10.0 | 碰撞时触发 |
| **goal** | +10.0 | 到达目标时触发 |

```python
REWARD_SCHEMA = {
    'progress': (1.0, False),      # 前进奖励
    'cross_track': (0.1, True),    # 惩罚
    'heading': (0.05, True),       # 惩罚
    'collision': (10.0, True),     # 惩罚
    'goal': (10.0, False),         # 奖励
}
```

### 奖励差异分析

| 差异点 | PathColav3d | PathFollowingEnv |
|--------|-------------|------------------|
| **碰撞处理** | 不计入奖励，通过 constraint 系统处理 | 直接作为奖励惩罚 |
| **控制平滑性** | 包含动作导数惩罚 | 无 |
| **能量消耗** | 可选的能量奖励/惩罚 | 通过 EnergyMonitor 监控，但不直接计入奖励 |
| **姿态稳定性** | 包含 roll/pitch/yaw_rate 惩罚 | 无 |
| **路径进度** | `progress * k_progress` (绝对进度) | `delta_progress * 10` (增量进度) |

---

## 5. 环境初始化比较

### PathColav3d Reset 流程
```python
def reset(self, seed=None, options=None):
    # 1. 设置随机种子
    np.random.seed(seed)

    # 2. 重置变量
    self.vessel = None
    self.path = None
    self.waypoint_index = 0
    self.prog = 0
    self.collided = False
    self.energy_consumption = 0.0

    # 3. 生成环境
    self.generate_environment()  # ScenarioGenerator → path, current, obstacles, initial_state

    # 4. 更新控制误差
    self.update_control_errors()

    # 5. 获取初始观测
    self.observation = self.observe(np.zeros(6))
    return self.observation, {}
```

### PathFollowingEnv Reset 流程
```python
def reset(self, seed=None, options=None):
    # 1. 设置随机种子
    np.random.seed(seed)
    self.action_space.seed(seed)
    self._world_config.seed = seed

    # 2. 生成世界
    self._environs = self._world_config.generate({'bounds': self._bounds_config.to_dict()})
    self.path = self._environs.path
    self.obstacles = self._environs.obstacles
    self.current = self._environs.current
    self.terrain = self._environs.terrain
    self.bounds = self._environs.bounds

    # 3. 重置载具
    self.vehicle.reset(self._environs.initial_state)

    # 4. 重置计数器和组件
    self._step_count = 0
    self._cumulative_reward = 0.0
    self.path_follower.reset()
    self.thrust_controller.reset() if auto mode

    # 5. 任务特定重置
    task_info = self._task_reset()

    # 6. 获取初始观测
    observation = self._get_observation(np.zeros(6))
    return observation, info
```

### 初始化差异

| 差异点 | PathColav3d | PathFollowingEnv |
|--------|-------------|------------------|
| **配置来源** | `env_config` 字典 + `scenario` 字符串 | `EnvConfig` + `WorldConfig` |
| **世界生成** | `ScenarioGenerator.generate_scenario()` | `WorldConfig.generate()` |
| **初始状态** | 通过 scenario_config | 通过 `_environs.initial_state` |
| **导航初始化** | 无独立导航器 | PathFollower, WaypointManager |
| **推力控制** | 无自动控制 | AutoThrustController (可选) |
| **渲染器** | 无内置渲染 | PyVistaRenderer (延���初始化) |

---

## 6. 终止条件比较

### PathColav3d
```python
end_cond_1 = self.reward < self.min_reward           # 奖励过低
end_cond_2 = self.total_t_steps >= self.max_t_steps  # 超时
end_cond_3 = np.linalg.norm(endpoint - position) < accept_rad and waypoint_index == n_waypoints-2  # 到达终点
end_cond_4 = abs(prog - path.length) <= accept_rad/2.0  # 完成路径

done = end_cond_1 or end_cond_2 or end_cond_3 or end_cond_4
```

### PathFollowingEnv
```python
# 成功终止 (terminated)
def _is_terminated(self, state_dict):
    return state_dict.get('reached_goal', False)

# 截断 (truncated)
def _is_truncated(self, state_dict):
    if state_dict.get('collided', False):
        return True
    if state_dict.get('seafloor_collision', False):
        return True
    if abs(cross_track_error) > self._max_cross_track_error:
        return True
    return self._check_base_truncation()  # 步数超限或累积奖励过低
```

### 差异

| 条件 | PathColav3d | PathFollowingEnv |
|------|-------------|------------------|
| **终止/截断分离** | 合并为 `done` | 分开 `terminated` / `truncated` |
| **碰撞处理** | 只记录 `self.collided`，不直接触发终止 | 触发截断 |
| **路径偏离** | 无限制 | 超过 `max_cross_track_error` 截断 |
| **地形碰撞** | 无 | 触发截断 |

---

## 7. 约束系统 (Safe RL)

### PathColav3d 约束
```python
def evaluate_safety_constraints(self, action):
    constraint_info = {
        'costs': {},
        'violations': {},
        'values': {},
        'thresholds': {}
    }

    # 1. 碰撞约束
    collision_result = self.evaluate_collision_constraint()

    # 2. 能量约束 (可选)
    energy_result = self.evaluate_energy_constraint(action)

    # 3. 速��约束
    velocity_result = self.evaluate_velocity_constraint()

    # 4. 姿态约束
    attitude_result = self.evaluate_attitude_constraint()

    return constraint_info
```

### PathFollowingEnv 约束
通过 `BaseAUVEnv._compute_cost()` 实现:
```python
def _compute_cost(self, state_dict, action):
    cost = 0.0
    info = {}

    # 碰撞成本
    if collided or seafloor_collision:
        info['collision'] = 1.0
        cost += 1.0

    # 速度约束
    if speed > max_speed:
        v_cost = min((speed - max_speed) / max_speed, 1.0)
        cost += v_cost

    # 姿态约束
    roll_violation = max(0, abs(roll) - max_roll) / max_roll
    pitch_violation = max(0, abs(pitch) - max_pitch) / max_pitch
    cost += min(roll_violation + pitch_violation, 1.0)

    return cost, info
```

**差异**: PathColav3d 有更完整的约束系统，包含阈值、违规状态等详细信息；PathFollowingEnv 约束系统较简化。

---

## 8. 一致性问题总结

### 需要对齐的关键差异

1. **奖励函数**
   - PathColav3d 使用绝对进度奖励，PathFollowingEnv 使用增量进度
   - PathColav3d 包含控制平滑性和姿态稳定性奖励，PathFollowingEnv 无
   - PathColav3d 将碰撞从奖励中分离到约束系统，PathFollowingEnv 直接惩罚

2. **终止条件**
   - PathColav3d 不因碰撞直接终止，PathFollowingEnv 碰撞触发截断
   - PathColav3d 无路径偏离限制，PathFollowingEnv 有 `max_cross_track_error`

3. **动作空间**
   - PathColav3d 只有手动推力模式，PathFollowingEnv 支持自动推力模式

4. **约束系统**
   - PathColav3d 有完整的 Safe RL 约束框架，PathFollowingEnv 约束系统较简化

### 建议的对齐方案

1. **若要完全兼容 PathColav3d 行为**:
   - 添加控制平滑性奖励组件
   - 添加姿态稳定性奖励组件
   - 实现完整的约束评估系统
   - 碰撞不触发截断，改为约束成本

2. **若保持 gym_ocean 当前设计**:
   - 保持模块化架构优势
   - 通过配置启用/禁用各奖励组件
   - 提供 `PathColav3dCompatEnv` wrapper 实现完全兼容

---

## 9. 代码对照表

| 功能 | PathColav3d | PathFollowingEnv |
|------|-------------|------------------|
| 路径进度计算 | `path.get_closest_u()` | `path.get_closest_u()` ✓ |
| 误差计算 | `update_control_errors()` | `path_follower.update()` |
| 传感器更新 | `update_sensor_readings()` | `sensor_system.update_sensor_readings()` |
| 碰撞检测 | 内嵌在 `step()` | `collision_detector.check_collisions()` |
| 能量监控 | `vessel.total_energy_consumed` | `energy_monitor.update()` |
| 场景生成 | `ScenarioGenerator` | `WorldConfig.generate()` |
