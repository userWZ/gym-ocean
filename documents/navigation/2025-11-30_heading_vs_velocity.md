# 期望航向 vs 期望速度：重要区别

## 关键问题

**Q: `PathFollower` 中有 `desired_heading` 和 `desired_pitch`，这是速度跟踪吗？**

**A: 不是！这是方向（姿态）跟踪，不是速度跟踪。**

---

## 核心区别

### 1. 期望航向/俯仰角（Desired Heading/Pitch）

这是 **方向**（direction/orientation），告诉 AUV **朝哪个方向指**。

```python
# PathFollower 输出
desired_heading = 45°   # 航向角：朝东北方向
desired_pitch = -10°    # 俯仰角：略微下潜

# 这只是方向！没有速度信息！
```

**类比**：指南针告诉你"往东走"，但没说"以多快的速度走"

### 2. 期望速度（Desired Velocity）

这是 **速度矢量**（velocity vector），告诉 AUV **以多快的速度、朝哪个方向运动**。

```python
# Trajectory Tracker 需要的
desired_velocity = [2.0, 1.0, -0.5]  # [vx, vy, vz] m/s
# 同时包含：
# - 速度大小：sqrt(2^2 + 1^2 + 0.5^2) = 2.29 m/s
# - 运动方向：与速度向量方向一致
```

**类比**：不仅告诉你"往东走"，还告诉你"以 5 km/h 的速度走"

---

## PathFollower 中的变量分析

让我们看看 `PathFollower` 实际返回了什么：

```python
# gym_ocean/navigation/path_follower.py
return {
    'cross_track_error': self.cross_track_error,      # 横向位置误差 (m)
    'altitude_error': self.altitude_error,            # 高度位置误差 (m)
    'heading_error': self.heading_error,              # 航向角误差 (rad)
    'pitch_error': self.pitch_error,                  # 俯仰角误差 (rad)
    'desired_heading': desired_heading,               # 期望航向角 (rad) ← 方向！
    'desired_pitch': desired_pitch,                   # 期望俯仰角 (rad) ← 方向！
    'path_heading': chi_path,                         # 路径航向角 (rad)
    'path_pitch': upsilon_path,                       # 路径俯仰角 (rad)
}

# ❌ 没有速度相关的！
# 没有：desired_velocity
# 没有：velocity_error
# 没有：current_velocity
```

---

## 详细对比

### 姿态（Attitude）vs 速度（Velocity）

| 概念 | 姿态角 | 速度 |
|------|-------|------|
| **是什么** | AUV **指向**哪里 | AUV **运动**多快 |
| **符号** | [φ, θ, ψ] (roll, pitch, yaw) | [vx, vy, vz] 或 [u, v, w] |
| **单位** | 弧度 (rad) 或 度 (°) | 米/秒 (m/s) |
| **物理意义** | 朝向、方向 | 位置变化率 |
| **例子** | "AUV 朝东北方向" | "AUV 以 2 m/s 向东北移动" |

### 直观例子

想象一辆车：

```
情况 1: 只知道方向
- 车头朝北（航向 = 0°）
- 车没动（速度 = 0 m/s）
- 或者车以 1 m/s 向北
- 或者车以 10 m/s 向北
→ 只有方向，不知道速度！

情况 2: 知道方向和速度
- 车头朝北（航向 = 0°）
- 车以 5 m/s 向北移动（速度 = 5 m/s）
→ 完整的运动状态！
```

---

## PathFollower 的实际工作方式

### PathFollower 做了什么

```python
# 步骤 1: 计算位置误差（在路径坐标系中）
cross_track_error = 横向偏离路径多少米
altitude_error = 高度偏离路径多少米

# 步骤 2: 使用 LOS 制导计算期望方向
desired_heading = path_heading + arctan(-e / lookahead)
desired_pitch = path_pitch + arctan(h / ...)

# 步骤 3: 计算方向误差
heading_error = current_heading - desired_heading
pitch_error = current_pitch - desired_pitch

# ❌ 步骤 4: 没有！不计算速度误差
```

### PathFollower 没有做什么

```python
# ❌ 不计算期望速度
# desired_velocity = ???  # 没有这个

# ❌ 不计算速度误差  
# velocity_error = current_velocity - desired_velocity  # 没有这个

# ❌ 不关心 AUV 以多快的速度运动
# 只关心 AUV 是否朝正确的方向指
```

---

## 为什么 PathFollower 不需要速度跟踪？

### Path Following 的哲学

```
Path Following:
"只要你沿着路径走，我不管你走多快"

目标：
✅ 横向误差最小
✅ 朝正确方向
❌ 不关心速度（由上层控制器或智能体决定）
```

### 速度如何控制？

在 Path Following 中，速度通常由**另一个控制器**决定：

```python
# 典型的 Path Following 控制架构

# 1. PathFollower: 计算期望方向
result = path_follower.update(position, attitude, path, progress)
desired_heading = result['desired_heading']
desired_pitch = result['desired_pitch']

# 2. 速度控制器: 独立决定速度（例如恒速）
desired_speed = 2.0  # 或者由能量优化、避障等决定

# 3. 底层控制器: 执行
control_thrust(desired_speed)
control_rudder(heading_error)
control_elevator(pitch_error)
```

**关键**: 速度和方向是**解耦**的（独立控制）

---

## Trajectory Tracker 的区别

### Trajectory Tracker 必须跟踪速度

```python
# TrajectoryTracker 工作流程

# 1. 获取期望状态（位置 + 速度）
desired_position = trajectory.position(t)
desired_velocity = trajectory.velocity(t)  # ← 关键！需要速度

# 2. 计算误差（位置 + 速度）
position_error = current_position - desired_position
velocity_error = current_velocity - desired_velocity  # ← 速度误差！

# 3. PD 控制
acceleration_cmd = a_d - K_p * position_error - K_d * velocity_error

# 4. 转换为控制命令
thrust = compute_thrust_from_acceleration(acceleration_cmd)
```

**关键**: 位置和速度是**耦合**的（必须同时控制）

---

## 实际代码对比

### PathFollower 的输出

```python
# gym_ocean/navigation/path_follower.py

class PathFollower:
    def update(self, vehicle_position, vehicle_attitude, path, progress):
        # ...
        return {
            # 位置误差
            'cross_track_error': float,
            'altitude_error': float,
            
            # 姿态/方向相关
            'heading_error': float,              # 角度误差
            'pitch_error': float,                # 角度误差
            'desired_heading': float,            # 期望角度（不是速度！）
            'desired_pitch': float,              # 期望角度（不是速度！）
            
            # ❌ 没有速度信息
        }
```

### TrajectoryTracker 的输出

```python
# gym_ocean/navigation/trajectory_tracker.py

class TrajectoryTracker:
    def update(self, t, vehicle_position, vehicle_velocity, vehicle_attitude, trajectory):
        # ...
        return {
            # 位置误差
            'position_error': np.ndarray,        # 3D 位置误差
            
            # 速度误差（关键！）
            'velocity_error': np.ndarray,        # 3D 速度误差 ← 这个才是速度跟踪
            
            # 姿态误差
            'attitude_error': np.ndarray,
            
            # 期望状态
            'desired_position': np.ndarray,
            'desired_velocity': np.ndarray,      # 期望速度 ← 注意
            'commanded_acceleration': np.ndarray,
        }
```

---

## 数值例子

### 场景：AUV 在路径上

```python
# 当前状态
current_position = [10, 5, -15]
current_velocity = [1.0, 0.5, -0.2]  # 正在以这个速度运动
current_heading = 30°  # 朝东北方向

# 路径状态
path_position = [10, 4, -15]
path_heading = 45°  # 路径方向
```

#### PathFollower 计算

```python
# 输入：只需要位置和姿态
result = path_follower.update(
    current_position,     # [10, 5, -15]
    [0, 0, 30°],         # attitude
    path,
    progress
)

# 输出
{
    'cross_track_error': 1.0,      # 横向偏离 1 米
    'desired_heading': 40°,        # 应该朝 40° 方向
    'heading_error': -10°,         # 当前 30°，偏了 10°
    
    # ❌ 没有说应该以多快的速度！
    # 没有：desired_velocity
    # 没有：velocity_error
}

# PathFollower 说：
# "你偏离路径 1 米，应该朝 40° 方向"
# 但不说："你应该以 2 m/s 的速度运动"
```

#### TrajectoryTracker 计算

```python
# 输入：需要位置、速度和姿态
result = trajectory_tracker.update(
    t = 5.0,                    # 时间！
    current_position,           # [10, 5, -15]
    current_velocity,           # [1.0, 0.5, -0.2] ← 需要速度
    [0, 0, 30°],
    trajectory
)

# 输出
{
    'position_error': [0, 1, 0],           # 位置误差
    'velocity_error': [-1.0, -0.5, 0.1],  # 速度误差 ← 关键！
    'desired_velocity': [2.0, 1.0, -0.3], # 期望速度 ← 有这个！
    
    'commanded_acceleration': [0.5, 0.2, 0],
}

# TrajectoryTracker 说：
# "你偏离 1 米，速度慢了 1 m/s"
# "你应该加速到 [2.0, 1.0, -0.3] m/s"
```

---

## 为什么容易混淆？

### 相似之处

1. 都有"期望"（desired）的概念
   - PathFollower: desired_heading, desired_pitch
   - TrajectoryTracker: desired_velocity

2. 都计算误差
   - PathFollower: heading_error, pitch_error
   - TrajectoryTracker: velocity_error

### 不同之处（关键！）

| PathFollower | TrajectoryTracker |
|--------------|-------------------|
| 期望**方向** | 期望**速度** |
| 角度误差 | 速度误差 |
| 不关心速度大小 | **必须**关心速度 |
| 速度自由 | 速度受约束 |

---

## 如何判断是否有速度跟踪？

### 检查清单

```python
# ✅ 有速度跟踪，如果：
1. 计算期望速度（desired_velocity）
2. 获取当前速度（current_velocity）
3. 计算速度误差（velocity_error = current - desired）
4. 在控制或奖励中使用速度误差

# ❌ 没有速度跟踪，如果：
1. 只有期望方向（desired_heading/pitch）
2. 只有姿态误差（heading_error, pitch_error）
3. 不计算速度误差
4. 速度可以自由选择
```

### PathFollower 检查

```python
# gym_ocean/navigation/path_follower.py

# ❌ 没有 desired_velocity
# ❌ 没有 velocity_error
# ❌ 没有使用 current_velocity（除了接收姿态）
# ✅ 有 desired_heading/pitch（但这是方向，不是速度）

结论：PathFollower 没有速度跟踪
```

---

## 总结

### 关键要点

1. **期望航向/俯仰角 ≠ 期望速度**
   - 航向/俯仰：AUV **指向**哪里（方向）
   - 速度：AUV **运动**多快（速度大小+方向）

2. **PathFollower 只做方向制导**
   - 计算横向误差、高度误差
   - 计算期望方向（heading, pitch）
   - **不跟踪速度**

3. **TrajectoryTracker 同时做位置和速度跟踪**
   - 计算 3D 位置误差
   - 计算 3D **速度误差** ← 这才是速度跟踪
   - 生成加速度命令

### 速度跟踪的标志

```python
# 真正的速度跟踪必须有：
velocity_error = current_velocity - desired_velocity

# 不是：
heading_error = current_heading - desired_heading  # 这是方向跟踪
```

### 简单记忆

```
PathFollower:
- 输入：位置、姿态、路径
- 输出：期望方向（heading, pitch）
- 不跟踪：速度 ❌

TrajectoryTracker:
- 输入：时间、位置、速度、姿态、轨迹
- 输出：期望速度、加速度命令
- 跟踪：位置 + 速度 ✅
```

---

## 快速自检

**问：这段代码有速度跟踪吗？**

```python
# 代码 A
result = controller.update(position, attitude, path)
desired_heading = result['desired_heading']
```
**答：❌ 没有（只有方向）**

```python
# 代码 B
result = controller.update(t, position, velocity, attitude, trajectory)
velocity_error = result['velocity_error']
```
**答：✅ 有（计算了速度误差）**

```python
# 代码 C
current_speed = np.linalg.norm(velocity)
desired_speed = 2.0
speed_error = current_speed - desired_speed
```
**答：⚠️ 部分（只跟踪速度大小，不跟踪方向）**

```python
# 代码 D
vx_error = current_vx - desired_vx
vy_error = current_vy - desired_vy
vz_error = current_vz - desired_vz
```
**答：✅ 有（完整的 3D 速度跟踪）**

---

希望这能澄清混淆！

**PathFollower 中的 `desired_heading/pitch` 是期望的**方向**，不是期望的**速度**。**

**要有真正的速度跟踪，需要计算 `velocity_error = current_velocity - desired_velocity`。**


