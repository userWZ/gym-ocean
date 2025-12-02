# 轨迹跟踪 + 避障：冲突与解决方案

> **📌 重要更新**: 本文档已根据 `pathcolav3d.py` 的实际架构进行修正。
> PathColav3D 使用的是 **Path Following + 恒定速度控制** 的设计。
> 详细分析见 `PATHCOLAV3D_ARCHITECTURE_ANALYSIS.md`

## 核心问题

**问题**: 在有随机障碍物的环境中，使用 Trajectory Tracking 同时避障是否可行？

**简短回答**: ⚠️ **会造成严重冲突，不推荐直接结合使用**

---

## 为什么会冲突？

### Trajectory Tracking 的刚性约束

```
轨迹跟踪的本质：
- 在时刻 t，AUV 必须在位置 p_d(t)
- 在时刻 t，AUV 必须以速度 v_d(t) 运动
- 轨迹是预先计算好的，不能偏离
```

### 避障的灵活性需求

```
避障的本质：
- 需要偏离原定路线
- 需要减速或加速
- 需要即时响应
- 路径不可预测
```

### 冲突示例

```
场景：AUV 正在执行轨迹跟踪，前方突然出现障碍物

Trajectory Tracker 说：
"t=5s，你必须在 [10, 5, -15]，速度 [2, 0, 0]"

避障控制器说：
"前方有障碍物！必须向右转并减速！"

结果：
❌ 如果听 Trajectory Tracker → 撞上障碍物
❌ 如果听避障控制器 → 违反时间约束，跟踪失败
⚠️ 两者都听 → 控制指令冲突，行为不可预测
```

---

## 详细分析

### 1. 控制冲突

#### Trajectory Tracking 的控制律

```python
# 严格的 PD 控制
position_error = p(t) - p_d(t)
velocity_error = v(t) - v_d(t)

# 控制命令：强制跟踪轨迹
a_cmd = a_d(t) - K_p @ position_error - K_d @ velocity_error

# 转换为舵角和推力
thrust, rudder, elevator = convert(a_cmd)
```

**特点**: 
- 控制目标：回到轨迹
- 不考虑：障碍物
- 行为：强制纠正偏差

#### 避障控制

```python
# 基于传感器的避障
if obstacle_distance < safe_distance:
    # 避障机动：转向 + 减速
    desired_heading = obstacle_avoidance_heading()
    desired_speed = max(current_speed * 0.5, min_speed)
    
    thrust = speed_controller(desired_speed)
    rudder = heading_controller(desired_heading)
```

**特点**:
- 控制目标：避开障碍物
- 不考虑：轨迹约束
- 行为：偏离原路线

#### 冲突结果

```python
# 两个控制器都想控制同一个执行器
thrust = trajectory_tracker_thrust  # 要求保持速度
thrust = obstacle_avoidance_thrust  # 要求减速

rudder = trajectory_tracker_rudder  # 要求回到轨迹
rudder = obstacle_avoidance_rudder  # 要求转向避障

# 冲突！哪个优先？
```

### 2. 时间约束的刚性

```
轨迹：p_d(t) = 精确的时间函数

t=0s:  p_d = [0, 0, -10]     ← 必须在这
t=5s:  p_d = [10, 5, -15]    ← 必须在这
t=10s: p_d = [20, 0, -20]    ← 必须在这

如果避障导致偏离：
实际: t=5s, p = [10, 8, -15]  （向右避障，偏离 3m）

问题：
- 位置误差累积
- 无法"追赶"轨迹（时间不会倒流）
- 后续所有时刻都错位
```

### 3. 性能下降

即使使用某种仲裁机制（如优先级或加权），也会导致：

```python
# 尝试同时满足两个目标
control = w1 * trajectory_control + w2 * obstacle_avoidance_control

问题：
❌ w1 大 → 避障不足，可能碰撞
❌ w2 大 → 轨迹跟踪失败
⚠️ 折中 → 两个目标都完成不好
```

---

## 解决方案对比

### 方案 1: 使用 Path Following（推荐 ✅）

**核心思想**: 放松时间约束，只关心几何路径

```python
# Path Following + 避障
class PathFollowingWithObstacleAvoidance:
    def __init__(self):
        self.path_follower = PathFollower(
            lookahead_distance=10.0,
            enable_speed_control=False  # 速度自由！
        )
        self.obstacle_avoidance = ObstacleAvoidance()
    
    def compute_control(self, state, path, obstacles):
        # 1. 路径跟踪（提供参考方向）
        path_result = self.path_follower.update(...)
        desired_heading_path = path_result['desired_heading']
        
        # 2. 避障（提供安全方向）
        obstacle_heading, safe_speed = self.obstacle_avoidance.compute(
            state, obstacles
        )
        
        # 3. 融合（优先避障）
        if obstacle_detected:
            # 避障优先
            desired_heading = obstacle_heading
            desired_speed = safe_speed
        else:
            # 正常跟踪路径
            desired_heading = desired_heading_path
            desired_speed = cruise_speed
        
        # 4. 生成控制
        thrust = speed_controller(desired_speed)
        rudder = heading_controller(desired_heading)
        
        return thrust, rudder
```

**优点**:
- ✅ 时间自由：可以减速避障
- ✅ 路径自由：可以偏离后再回来
- ✅ 控制清晰：避障优先级明确
- ✅ 不会失败：偏离后可以重新跟踪

**缺点**:
- ❌ 没有时间约束
- ❌ 不适合时间关键任务

### 方案 2: 动态轨迹重规划（复杂 ⚠️）

**核心思想**: 检测到障碍物时，实时重新规划轨迹

```python
class DynamicTrajectoryTracking:
    def __init__(self):
        self.trajectory_tracker = TrajectoryTracker()
        self.trajectory_planner = TrajectoryPlanner()
        self.current_trajectory = None
    
    def step(self, state, obstacles):
        # 1. 检查当前轨迹是否安全
        if self.is_collision_free(self.current_trajectory, obstacles):
            # 安全：继续跟踪
            return self.trajectory_tracker.update(...)
        else:
            # 不安全：重新规划
            print("Obstacle detected! Replanning...")
            
            # 2. 生成新的避障轨迹
            self.current_trajectory = self.trajectory_planner.replan(
                current_state=state,
                goal=self.original_goal,
                obstacles=obstacles,
                start_time=current_time  # 关键：从当前时刻重新规划
            )
            
            # 3. 跟踪新轨迹
            return self.trajectory_tracker.update(...)
```

**优点**:
- ✅ 保持时间约束
- ✅ 能避开障碍物
- ✅ 理论上最优

**缺点**:
- ❌ 实现复杂
- ❌ 计算开销大（实时规划）
- ❌ 可能无解（障碍物太密集）
- ❌ 频繁重规划导致不稳定

### 方案 3: 软约束轨迹跟踪（折中 ⚠️）

**核心思想**: 轨迹作为软约束，允许偏离

```python
class SoftTrajectoryTracking:
    def compute_control(self, state, trajectory, obstacles):
        # 1. 计算轨迹跟踪误差
        trajectory_error = state.position - trajectory.position(t)
        
        # 2. 计算避障势场
        obstacle_potential = self.compute_obstacle_potential(obstacles)
        
        # 3. 组合代价函数（软约束）
        cost = (
            w_trajectory * ||trajectory_error||^2 +  # 轨迹跟踪项
            w_obstacle * obstacle_potential +        # 避障项
            w_control * ||control||^2               # 控制平滑项
        )
        
        # 4. 优化求解
        optimal_control = minimize(cost)
        
        return optimal_control
```

**优点**:
- ✅ 平衡两个目标
- ✅ 理论上优雅

**缺点**:
- ❌ 权重调参困难
- ❌ 实时优化开销大
- ❌ 性能不如专用方法

---

## 实际建议

### 情况 1: 随机障碍物环境（你的场景）

**推荐**: **Path Following + 避障** ✅

```python
# 在你的环境中（匹配 PathColav3D 设计）
class OceanNavigationEnv:
    def __init__(self):
        # 使用 PathFollower（不是 TrajectoryTracker）
        self.path_follower = PathFollower(
            lookahead_distance=10.0,
            cruise_speed=1.5,
            enable_speed_control=True  # ✅ 正确：提供速度误差给底层控制器
        )
        
        self.obstacle_avoidance = ObstacleAvoidance(
            safe_distance=5.0,
            sensor_range=20.0
        )
    
    def step(self, action):
        # 1. 更新路径跟踪
        path_result = self.path_follower.update(...)
        
        # 2. 检测障碍物
        nearby_obstacles = self.detect_obstacles()
        
        # 3. 避障决策
        if nearby_obstacles:
            # 避障模式：RL 智能体需要学会避障
            # 可以使用 action 直接控制
            # 或者使用避障模块辅助
            obstacle_guidance = self.obstacle_avoidance.compute(...)
            
            # 提供避障信息给 RL 智能体
            obs['obstacle_distance'] = ...
            obs['obstacle_heading'] = ...
        
        # 4. RL 智能体决策（融合路径跟踪和避障）
        # action = RL_policy(obs)
        self.vehicle.step(action)
```

**原因**:
- ✅ 路径跟随允许偏离
- ✅ 速度可以自由调节（减速避障）
- ✅ 偏离后可以重新回到路径
- ✅ 适合 RL 训练（探索性强）
- ✅ 实现简单

### 情况 2: 无障碍物或已知障碍物

**可以使用**: **Trajectory Tracking** ✅

```python
# 适用场景：
- 障碍物位置已知且固定
- 可以离线规划避开障碍物的轨迹
- 不需要实时避障

# 实现
trajectory = plan_trajectory_avoiding_known_obstacles(
    waypoints,
    known_obstacles
)

trajectory_tracker = TrajectoryTracker()
```

### 情况 3: 需要时间同步 + 有障碍物

**必须使用**: **动态轨迹重规划** ⚠️

```python
# 适用场景：
- 编队任务（必须保持时间同步）
- 时间关键任务
- 有动态障碍物

# 实现（复杂）
class AdaptiveTrajectoryTracker:
    def step(self):
        if collision_predicted:
            new_trajectory = replan_trajectory(
                current_state,
                goal,
                obstacles,
                time_constraints
            )
            self.trajectory = new_trajectory
        
        return self.trajectory_tracker.update(...)
```

---

## 在 RL 环境中的实现

### 推荐架构（Path Following + RL 避障）

```python
class OceanNavigationEnv(gym.Env):
    def __init__(self, config):
        # 使用 PathFollower
        self.path_follower = PathFollower(
            lookahead_distance=config['la_dist'],
            enable_speed_control=False  # 让 RL 控制速度
        )
        
        # 障碍物检测
        self.sensor_system = SensorSystem(
            sensor_range=config['sonar_range']
        )
    
    def _get_observation(self):
        # 1. 路径跟踪信息
        path_obs = {
            'cross_track_error': self.path_follower.cross_track_error,
            'heading_error': self.path_follower.heading_error,
            'altitude_error': self.path_follower.altitude_error,
        }
        
        # 2. 障碍物信息
        obstacle_obs = {
            'sensor_readings': self.sensor_system.get_readings(),
            'closest_obstacle_distance': ...,
            'closest_obstacle_bearing': ...,
        }
        
        # 3. 组合观测
        obs = np.concatenate([
            path_obs.values(),
            obstacle_obs.values()
        ])
        
        return obs
    
    def _compute_reward(self, state, action):
        # 多目标奖励
        reward = 0
        
        # 1. 路径跟踪奖励
        reward -= w1 * (cross_track_error**2 + heading_error**2)
        
        # 2. 避障奖励（重要！）
        if collision:
            reward -= w2 * 1000  # 大惩罚
        elif closest_obstacle < safe_distance:
            reward -= w3 * (1 / closest_obstacle)  # 距离越近惩罚越大
        
        # 3. 进度奖励
        reward += w4 * progress_delta
        
        return reward
```

**RL 智能体的任务**:
- 学习在跟踪路径的同时避开障碍物
- 自主决定何时偏离路径避障
- 自主决定何时返回路径
- 权衡路径跟踪精度和避障安全

---

## 对比总结

| 方法 | 时间约束 | 避障能力 | 实现复杂度 | 适用场景 | 推荐度 |
|------|---------|---------|-----------|---------|--------|
| **Path Following + 避障** | ❌ 无 | ✅ 强 | 🟢 简单 | 随机障碍物 | ⭐⭐⭐⭐⭐ |
| **动态轨迹重规划** | ✅ 有 | ✅ 强 | 🔴 复杂 | 时间关键+障碍物 | ⭐⭐⭐ |
| **软约束跟踪** | ⚠️ 软约束 | ⚠️ 中等 | 🟡 中等 | 研究实验 | ⭐⭐ |
| **直接结合** | ✅ 有 | ❌ 弱 | 🟡 中等 | ❌ 不推荐 | ⭐ |

---

## 代码示例

### 推荐实现：Path Following + RL 避障

```python
from gym_ocean.navigation import PathFollower
from gym_ocean.envs.components import SensorSystem

class OceanNavigationWithObstacles(gym.Env):
    def __init__(self, config):
        # Path Following（允许偏离）
        self.path_follower = PathFollower(
            lookahead_distance=config['la_dist'],
            cruise_speed=config['cruise_speed'],
            enable_speed_control=False  # 速度由 RL 控制
        )
        
        # 传感器
        self.sensor_system = SensorSystem(config)
        
        # 随机障碍物
        self.obstacles = []
    
    def reset(self):
        # 生成随机障碍物
        self.obstacles = self._generate_random_obstacles()
        return obs
    
    def step(self, action):
        # action = [thrust, rudder, elevator]
        
        # 1. 更新路径跟踪
        path_result = self.path_follower.update(
            self.vehicle.position,
            self.vehicle.velocity,
            self.vehicle.attitude,
            self.path,
            self.progress
        )
        
        # 2. 更新传感器（检测障碍物）
        self.sensor_system.update(self.vehicle, self.obstacles)
        
        # 3. 执行动作（RL 智能体负责避障）
        self.vehicle.step(action)
        
        # 4. 计算奖励
        reward = self._compute_reward(path_result, collision_info)
        
        # 5. 检查碰撞
        done = self._check_collision() or self._check_goal_reached()
        
        return obs, reward, done, False, info
    
    def _compute_reward(self, path_result, collision_info):
        reward = 0
        
        # 路径跟踪
        reward -= 2.0 * path_result['cross_track_error']**2
        reward -= 1.0 * path_result['heading_error']**2
        
        # 避障（关键）
        if collision_info['collided']:
            reward -= 1000  # 碰撞大惩罚
        else:
            # 距离惩罚
            d = collision_info['closest_distance']
            if d < 10.0:
                reward -= 10.0 / (d + 1.0)  # 距离越近惩罚越大
        
        # 进度奖励
        reward += 5.0 * self.progress_delta
        
        return reward
```

---

## 结论

### 对于你的场景（随机障碍物环境）

✅ **使用 Path Following，不要用 Trajectory Tracking**

**原因**:
1. **灵活性**: Path Following 允许偏离路径避障
2. **速度自由**: 可以减速或加速避障
3. **容错性**: 偏离后可以重新回到路径
4. **实现简单**: 不需要复杂的重规划
5. **适合 RL**: RL 智能体可以学会权衡路径跟踪和避障

### Trajectory Tracking 的适用场景

仅在以下情况使用：
- ✅ 无障碍物或障碍物已知
- ✅ 必须严格的时间同步（如编队）
- ✅ 可以接受动态重规划的复杂度

### 最终建议

#### 方案 A: PathColav3D 风格（推荐 ⭐⭐⭐⭐⭐）

```python
# 匹配 PathColav3D 的设计
path_follower = PathFollower(
    lookahead_distance=10.0,
    cruise_speed=1.5,
    enable_speed_control=True  # ✅ 速度恒定，通过转向避障
)

# 底层控制器维持速度
thrust_controller = PI()

# RL 动作空间：只控制方向
action_space = Box(low=[-1, -1], high=[1, 1])  # [rudder, elevator]
```

**特点**:
- ✅ 速度由底层控制器维持（简单、可靠）
- ✅ RL 只学习方向控制（降低学习难度）
- ✅ 避障通过转向完成
- ✅ 符合水下航行器典型操作

#### 方案 B: 完全 RL 控制（高级）

```python
# 高级用法：RL 完全控制速度
path_follower = PathFollower(
    lookahead_distance=10.0,
    enable_speed_control=False  # 速度自由
)

# RL 动作空间：包含推力
action_space = Box(low=[0, -1, -1], high=[1, 1, 1])  # [thrust, rudder, elevator]
```

**特点**:
- ⚠️ 学习难度更高
- ⚠️ 可能学到低效策略（频繁减速）
- ✅ 可以应对更复杂场景（突发障碍物）

**不要使用**:
```python
# trajectory_tracker = TrajectoryTracker(...)  # ❌ 不适合有障碍物
```

**详细分析见**: `documents/PATHCOLAV3D_ARCHITECTURE_ANALYSIS.md`

**Path Following + RL 避障 = 最佳方案** 🎯


