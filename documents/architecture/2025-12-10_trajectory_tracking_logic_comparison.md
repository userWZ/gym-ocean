# TrajectoryTracking 环境逻辑对比分析

**日期**: 2025-12-10
**任务**: 对比 gym-ocean 和 TT_OA 的轨迹跟踪环境逻辑，识别关键差异
**文件**:
- gym-ocean: `gym_ocean/envs/trajectory_tracking/env.py`, `trajectory_tracker.py`
- TT_OA: `/Users/wangzihao/Projects/TT_OA/env/auv_tracking_obstacle_avoidance_env.py`

---

## 🎯 核心差异总结

| 维度 | gym-ocean | TT_OA | 建议 |
|------|-----------|-------|------|
| **期望状态更新** | ✅ 插值 trajectory.position(t) | ❌ 数组索引 x_traj[count] | ✅ gym-ocean 更优 |
| **期望姿态计算** | ✅ 从速度自动推导 | ⚠️ LOS 制导算法 | ⚠️ 需要可选 LOS |
| **速度坐标系** | ✅ 世界坐标 (R @ body_vel) | ❌ 机体坐标 | ✅ gym-ocean 正确 |
| **观察空间** | ⚠️ 无位置误差 | ✅ 22维（含误差、角度） | ❌ 需要增强 |
| **终止条件** | ✅ trajectory_complete | ✅ max_steps | ✅ 一致 |
| **碰撞检测** | ✅ CollisionDetector | ⚠️ 手动计算 | ✅ gym-ocean 更优 |
| **时间管理** | ✅ current_time (浮点) | ⚠️ _count (整数索引) | ✅ gym-ocean 更优 |

---

## 📊 详细对比

### **1. 期望状态更新方式**

#### **gym-ocean** (`trajectory_tracker.py:72-117`)
```python
class TrajectoryTracker:
    def update(self, t, vehicle_position, vehicle_velocity, vehicle_attitude, trajectory):
        # ✅ 使用连续时间插值
        desired_position = trajectory.position(t)      # 三次样条插值
        desired_velocity = trajectory.velocity(t)      # 一阶导数
        desired_acceleration = trajectory.acceleration(t)  # 二阶导数
        desired_attitude = trajectory.attitude(t)      # 从速度推导

        # 计算误差
        self.position_error = vehicle_position - desired_position
        self.velocity_error = vehicle_velocity - desired_velocity
        self.attitude_error = ssa(vehicle_attitude - desired_attitude)
```

**优势**：
- ✅ **连续时间**：t 可以是任意浮点数，支持变步长
- ✅ **平滑插值**：三次样条保证 C² 连续性
- ✅ **微分计算**：自动提供速度和加速度
- ✅ **灵活性**：轨迹可以在任意时刻查询

---

#### **TT_OA** (`auv_tracking_obstacle_avoidance_env.py:441-484`)
```python
def _update_desired_states(self):
    # ❌ 使用离散数组索引
    self.desired_states['x'] = float(self.x_traj[self._count])
    self.desired_states['y'] = float(self.y_traj[self._count])
    self.desired_states['z'] = float(self.z_traj[self._count])

    # ⚠️ 使用 LOS 制导算法计算期望姿态
    # 1. 计算路径切向
    x_d = self.x_traj[self._count+1] - self.x_traj[self._count]
    y_d = self.y_traj[self._count+1] - self.y_traj[self._count]
    z_d = self.z_traj[self._count+1] - self.z_traj[self._count]

    # 2. 计算路径角度
    alpha_k = np.arctan2(y_d, x_d)  # 水平航向
    beta_k = np.arctan(-z_d/(np.sqrt(x_d**2 + y_d**2) + 1e-8))  # 俯仰角

    # 3. 计算误差
    R1 = [[cos(α), -sin(α), 0],
          [sin(α),  cos(α), 0],
          [0,       0,      1]]
    R2 = [[cos(β), 0, sin(β)],
          [0,      1, 0],
          [-sin(β), 0, cos(β)]]
    R = R1 @ R2^T

    P = [x - x_d, y - y_d, z - z_d]
    Pe = R @ P
    ye = Pe[1]  # 横向误差
    ze = Pe[2]  # 垂直误差

    # 4. LOS 制导
    delta1 = 2.38 * 2  # AUV长度的2倍作为前视距离
    delta2 = sqrt(ye² + delta1²)

    self.desired_states['yaw'] = alpha_k + arctan(-ye / delta1)
    self.desired_states['pitch'] = beta_k + arctan(ze / delta2)
```

**特点**：
- ❌ **离散索引**：_count 必须是整数，步长固定
- ⚠️ **LOS 制导**：类似路径跟踪的前视算法
- ⚠️ **横向误差**：考虑路径偏离，自动修正航向
- ⚠️ **前视距离**：delta1 = 4.76m（2倍AUV长度）

**问题**：
- 不适用于**轨迹跟踪**（trajectory tracking）任务
- LOS 是**路径跟踪**（path following）算法
- 轨迹跟踪应该直接跟踪 p_d(t), v_d(t)，不需要横向误差修正

---

### **2. 期望姿态计算方法**

#### **gym-ocean** (`trajectory_tracker.py:234-246`)
```python
def attitude(self, t: float) -> np.ndarray:
    """从速度向量推导期望姿态"""
    v = self.velocity(t)
    v_norm = np.linalg.norm(v)

    if v_norm < 1e-6:
        return np.array([0.0, 0.0, 0.0])

    yaw = np.arctan2(v[1], v[0])        # 水平方向
    pitch = np.arctan2(-v[2], np.sqrt(v[0]**2 + v[1]**2))  # 垂直方向
    roll = 0.0

    return np.array([roll, pitch, yaw])
```

**优势**：
- ✅ **几何推导**：从速度向量计算切线方向
- ✅ **无需前视**：直接基于当前时刻速度
- ✅ **标准做法**：符合轨迹跟踪理论

---

#### **TT_OA LOS 制导**
```python
# 路径切向
alpha_k = arctan2(y_d, x_d)
beta_k = arctan(-z_d / sqrt(x_d² + y_d²))

# 横向误差修正
yaw_desired = alpha_k + arctan(-ye / delta1)
pitch_desired = beta_k + arctan(ze / delta2)
```

**特点**：
- ⚠️ **前视算法**：基于前视距离修正航向
- ⚠️ **横向误差**：Pe[1] (ye) 和 Pe[2] (ze)
- ⚠️ **适合路径跟踪**：对于几何路径有效
- ❌ **不适合轨迹跟踪**：轨迹跟踪应该直接跟踪速度方向

---

### **3. 速度坐标系转换**

#### **gym-ocean** (`env.py:76-96`)
```python
def _task_step(self, state_dict):
    # ✅ 转换机体速度到世界坐标
    R = geomutils.Rzyx(*self.vehicle.attitude)
    velocity_world = R @ self.vehicle.relative_velocity[:3]

    # ✅ 使用世界坐标速度计算误差
    self.trajectory_tracker.update(
        t=self.current_time,
        vehicle_position=self.vehicle.position,
        vehicle_velocity=velocity_world,  # 世界坐标
        vehicle_attitude=self.vehicle.attitude,
        trajectory=self.trajectory
    )
```

**正确性**：
- ✅ `velocity_world = R @ body_velocity`
- ✅ 速度误差在同一坐标系（世界系）

---

#### **TT_OA**
```python
# ❌ 直接使用机体速度 self.u
obs[4] = float(self.u[0])  # surge
obs[5] = float(self.u[1])  # sway
obs[6] = float(self.u[2])  # heave

# ❌ 位置误差在世界系，速度在机体系
delta_x = self.x[0] - self.desired_states['x']  # 世界坐标
obs[0] = delta_x
```

**问题**：
- ❌ **混合坐标系**：位置误差（世界系） vs 速度（机体系）
- ❌ **不一致**：轨迹跟踪的速度误差应该在世界系计算

---

### **4. 观察空间设计**

#### **TT_OA** (22维)
```python
def _get_obs(self):
    obs = np.zeros(22)

    # [0-2]: 位置误差 (dx, dy, dz)
    obs[0] = x - x_desired
    obs[1] = y - y_desired
    obs[2] = z - z_desired

    # [3]: 路径误差范数 d_path = sqrt(dx² + dy² + dz²)
    obs[3] = self.d_path

    # [4-8]: 速度 (u, v, w, q, r)
    obs[4:9] = [u, v, w, q, r]  # 机体速度

    # [9-12]: 期望俯仰角和误差的三角函数
    obs[9] = cos(pitch_desired)
    obs[10] = sin(pitch_desired)
    obs[11] = cos(pitch_error)
    obs[12] = sin(pitch_error)

    # [13-16]: 期望偏航角和误差的三角函数
    obs[13] = cos(yaw_desired)
    obs[14] = sin(yaw_desired)
    obs[15] = cos(yaw_error)
    obs[16] = sin(yaw_error)

    # [17-19]: 障碍物相对位置
    obs[17:20] = obstacle_pos - current_pos

    # [20]: 到障碍物表面的距离
    obs[20] = obstacle.get_distance(current_pos)

    # [21]: 碰撞标志
    obs[21] = collision_occurred
```

**特点**：
- ✅ **位置误差**：直接提供 (dx, dy, dz)
- ✅ **角度编码**：sin/cos 避免周期性问题
- ✅ **障碍物信息**：相对位置 + 距离
- ⚠️ **混合坐标系**：位置误差（世界系） + 速度（机体系）

---

#### **gym-ocean** (ObservationManager)
```python
def observe(self, vessel, nu_c, chi_error, upsilon_error, sensor_readings, ...):
    obs = []

    # [0-8]: AUV状态 (9维)
    # 线速度 (归一化)
    obs += [u/2.0, v/0.3, w/0.3]

    # 角速度 (归一化)
    obs += [p/1.2, q/0.4, r/0.4]

    # 姿态角 (sin/cos编码)
    obs += [sin(roll), cos(roll), sin(pitch), cos(pitch)]

    # ❌ 缺少：位置误差
    # ❌ 缺少：速度误差

    # [9-10]: 误差观测 (2维) - PathFollowing用
    obs += [chi_error, upsilon_error]  # 航向误差、俯仰误差

    # [11-13]: 海流 (3维) - 可选
    if self.observe_current:
        obs += [u_c/1.0, v_c/1.0, w_c/1.0]

    # [14-238]: 声纳传感器 (225维 或 20维特征)
    if self.sonar_mode == 'raw':
        obs += sensor_readings.flatten()  # 15x15
    elif self.sonar_mode == 'features':
        obs += sonar_features  # 20维

    # [239-241]: 能量 (3维) - 可选
    if self.enable_energy_constraint:
        obs += [power/100, energy/10000, efficiency]
```

**问题**：
- ❌ **缺少位置误差**：TrajectoryTracking 需要 (dx, dy, dz)
- ❌ **缺少速度误差**：需要 (v_x_error, v_y_error, v_z_error)
- ❌ **PathFollowing 导向**：chi_error, upsilon_error 不适合轨迹跟踪
- ✅ **传感器丰富**：声纳网格或特征提取

---

### **5. 终止和截断条件**

#### **gym-ocean** (`env.py:164-176`)
```python
def _is_terminated(self, state_dict):
    # ✅ 轨迹完成
    return state_dict.get('trajectory_complete', False)

def _is_truncated(self, state_dict):
    # ✅ 碰撞
    if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
        return True

    # ✅ 位置误差过大
    error = state_dict.get('position_error', 0.0)
    if isinstance(error, np.ndarray):
        error = np.linalg.norm(error)
    if error > self._max_position_error:
        return True

    return self._check_base_truncation()
```

---

#### **TT_OA** (`auv_tracking_obstacle_avoidance_env.py:581-589`)
```python
def _check_terminated(self):
    # ✅ 碰撞终止
    if self.collision_occurred:
        return True

    # ✅ 达到最大步数
    if self._count >= self.config['max_steps']:
        return True

    return False
```

**对比**：
- ✅ 两者都检查碰撞
- ✅ gym-ocean 检查位置误差过大（更合理）
- ✅ TT_OA 检查最大步数（轨迹完成的隐式判断）

---

### **6. 时间管理机制**

#### **gym-ocean**
```python
# ✅ 连续时间
self.current_time: float = 0.0
dt = self.step_size  # 可变步长 (默认0.1s)

# 每步更新
self.current_time += dt

# 查询轨迹（支持任意时刻）
desired_pos = trajectory.position(self.current_time)
```

---

#### **TT_OA**
```python
# ❌ 离散步数索引
self._count: int = 0  # 当前步数
self.t: float = 0.0   # 时间（冗余）
dt = 0.1  # 固定步长

# 每步更新
self._count += 1
self.t += dt

# 查询轨迹（只能整数索引）
desired_x = self.x_traj[self._count]
```

**对比**：
- ✅ gym-ocean 支持变步长和连续时间查询
- ❌ TT_OA 依赖固定步长和数组索引

---

## 🚨 关键问题识别

### **问题 1：gym-ocean 缺少轨迹跟踪的观察空间**

**当前**：ObservationManager 为 PathFollowing 设计
- 提供 chi_error（航向误差）和 upsilon_error（俯仰误差）
- 这些是**路径跟踪**的误差指标

**需要**：TrajectoryTracking 需要不同的观察
- **位置误差**: `(dx, dy, dz)`
- **速度误差**: `(v_x_err, v_y_err, v_z_err)`
- **姿态误差**: `(roll_err, pitch_err, yaw_err)` 或 sin/cos 编码
- **时间进度**: `t / trajectory.duration`

**建议**：
1. 在 `TrajectoryTrackingEnv` 中覆盖 `_get_task_observation()`
2. 添加轨迹跟踪特定的观察维度

---

### **问题 2：LOS 制导 vs 姿态推导**

**TT_OA 使用 LOS**：
- 适合**路径跟踪**（path following）
- 考虑横向误差修正
- 有前视距离参数

**gym-ocean 使用姿态推导**：
- 适合**轨迹跟踪**（trajectory tracking）
- 直接从速度向量计算
- 无前视距离

**建议**：
- ✅ **保持当前姿态推导**：符合轨迹跟踪理论
- ⚠️ **可选 LOS 制导**：提供配置选项用于路径跟踪风格

---

### **问题 3：速度坐标系不一致**

**TT_OA 的问题**：
- 位置误差在世界坐标系
- 速度在机体坐标系
- 不一致导致学习困难

**gym-ocean 正确做法**：
- 位置误差在世界系
- 速度误差在世界系（通过旋转矩阵转换）

**建议**：
- ✅ 保持 gym-ocean 的做法
- ✅ 在观察空间文档中明确说明坐标系

---

## 🎯 改进建议

### **建议 1：扩展 TrajectoryTracking 观察空间**

```python
class TrajectoryTrackingEnv(BaseAUVEnv):
    def _get_task_observation(self) -> np.ndarray:
        """
        轨迹跟踪特定观察

        维度分配：
        [0-2]: 位置误差 (dx, dy, dz) - 世界坐标
        [3]: 位置误差范数 ||e_p||
        [4-6]: 速度误差 (v_x_err, v_y_err, v_z_err) - 世界坐标
        [7]: 速度误差范数 ||e_v||
        [8-13]: 姿态误差 sin/cos 编码
           [8-9]: roll_error (sin, cos)
           [10-11]: pitch_error (sin, cos)
           [12-13]: yaw_error (sin, cos)
        [14]: 时间进度 t/T ∈ [0, 1]
        [15-17]: 期望位置 (x_d, y_d, z_d) - 可选
        [18-20]: 期望速度 (v_xd, v_yd, v_zd) - 可选
        """
        if self.trajectory is None:
            return np.zeros(15)  # 或 21

        obs = []

        # 位置误差
        pos_err = self.trajectory_tracker.position_error
        obs.extend(pos_err)
        obs.append(np.linalg.norm(pos_err))

        # 速度误差
        vel_err = self.trajectory_tracker.velocity_error
        obs.extend(vel_err)
        obs.append(np.linalg.norm(vel_err))

        # 姿态误差 (sin/cos编码)
        att_err = self.trajectory_tracker.attitude_error
        obs.extend([
            np.sin(att_err[0]), np.cos(att_err[0]),  # roll
            np.sin(att_err[1]), np.cos(att_err[1]),  # pitch
            np.sin(att_err[2]), np.cos(att_err[2]),  # yaw
        ])

        # 时间进度
        t_progress = self.current_time / self.trajectory.duration
        obs.append(np.clip(t_progress, 0, 1))

        return np.array(obs, dtype=np.float32)
```

---

### **建议 2：可选 LOS 制导模式**

```python
@dataclass
class TrajectoryTrackingConfig:
    # 姿态计算模式
    attitude_mode: str = 'velocity'  # 'velocity' 或 'los'

    # LOS 制导参数（仅当 attitude_mode='los' 时使用）
    los_lookahead_distance: float = 5.0  # 前视距离
    los_use_crosstrack_error: bool = True  # 是否使用横向误差修正


class TrajectoryTracker:
    def __init__(self, ..., attitude_mode='velocity', los_config=None):
        self.attitude_mode = attitude_mode
        self.los_config = los_config

    def update(self, ...):
        if self.attitude_mode == 'velocity':
            # 当前做法：从速度推导
            desired_attitude = trajectory.attitude(t)
        elif self.attitude_mode == 'los':
            # TT_OA 风格：LOS 制导
            desired_attitude = self._compute_los_attitude(t, trajectory)
```

---

### **建议 3：观察空间配置化**

```yaml
# config/trajectory_tracking/default.yaml
observation:
  task_specific:
    include_position_error: true      # 位置误差 (3D)
    include_velocity_error: true      # 速度误差 (3D)
    include_attitude_error: true      # 姿态误差 (sin/cos 6D)
    include_time_progress: true       # 时间进度 (1D)
    include_desired_states: false     # 期望状态 (6D)

  # 通用观察（继承自 BaseAUVEnv）
  states: [surge, sway, heave, roll_rate, pitch_rate, yaw_rate, attitude]
  observe_current: true
  sonar_mode: 'features'  # 'raw' 或 'features'
```

---

## 📊 对比表格总结

| 特性 | gym-ocean | TT_OA | 最佳实践 | 需要改进？ |
|------|-----------|-------|---------|-----------|
| **期望状态更新** | 插值 trajectory.position(t) | 数组索引 x_traj[count] | gym-ocean | ❌ 无需改 |
| **期望姿态** | 速度推导 | LOS 制导 | 速度推导（可选LOS） | ⚠️ 添加可选LOS |
| **速度坐标系** | 世界系 | 机体系 | 世界系 | ❌ 无需改 |
| **位置误差观察** | ❌ 缺失 | ✅ (dx, dy, dz) | TT_OA | ✅ 需要添加 |
| **速度误差观察** | ❌ 缺失 | ❌ 缺失 | 都需要 | ✅ 需要添加 |
| **姿态误差观察** | ❌ 缺失 | ✅ sin/cos | TT_OA | ✅ 需要添加 |
| **障碍物观察** | ✅ 声纳 | ✅ 相对位置 | 各有优势 | ❌ 无需改 |
| **时间管理** | ✅ 连续浮点 | ❌ 离散索引 | gym-ocean | ❌ 无需改 |
| **碰撞检测** | ✅ CollisionDetector | ⚠️ 手动 | gym-ocean | ❌ 无需改 |
| **终止条件** | ✅ 完备 | ✅ 完备 | 两者一致 | ❌ 无需改 |

---

## ��� 最终建议

### **必须改进（高优先级）**

1. **扩展观察空间** - TrajectoryTracking 任务特定观察
   - 位置误差 (dx, dy, dz)
   - 速度误差 (v_x_err, v_y_err, v_z_err)
   - 姿态误差 sin/cos 编码
   - 时间进度 t/T

2. **实现 `_get_task_observation()`** - 在 `TrajectoryTrackingEnv`
   - 返回 15-21 维任务特定观察
   - 与基础观察拼接

---

### **可选改进（中优先级）**

3. **LOS 制导模式** - 提供配置选项
   - `attitude_mode: 'velocity'` (默认)
   - `attitude_mode: 'los'` (TT_OA 风格)

4. **观察空间配置** - YAML 配置文件
   - 控制哪些观察维度启用
   - 灵活适配不同训练需求

---

### **保持不变（无需改进）**

- ✅ 插值轨迹更新方式
- ✅ 世界坐标系速度计算
- ✅ 连续时间管理
- ✅ 碰撞检测系统
- ✅ 终止/截断逻辑

---

## 📝 代码实施优先级

### **阶段 1：观察空间扩展** (必须)
```
1. 在 TrajectoryTrackingEnv 实现 _get_task_observation()
2. 添加位置误差、速度误差、姿态误差、时间进度
3. 测试观察空间维度正确性
```

### **阶段 2：可选 LOS 模式** (可选)
```
1. 在 TrajectoryTracker 添加 attitude_mode 参数
2. 实现 _compute_los_attitude() 方法
3. 添加配置文件支持
```

### **阶段 3：观察配置化** (可选)
```
1. 扩展 PathConfig 或创建 ObservationConfig
2. 在配置文件中定义观察维度选项
3. 动态构建���察空间
```

---

## 🎓 理论对比

| 任务类型 | 期望状态 | 姿态计算 | 误差定义 | 适用场景 |
|---------|---------|---------|---------|---------|
| **Path Following** | 几何路径 p(s) | LOS 制导 | 横向误差 e_y | 路径巡航、巡检 |
| **Trajectory Tracking** | 时间轨迹 p(t), v(t) | 速度推导 | 位置+速度误差 | 精确跟踪、编队 |

**gym-ocean 当前实现**：正确的轨迹跟踪架构
**TT_OA 实现**：混合了路径跟踪和轨迹跟踪的特点

---

## 结论

✅ **gym-ocean 的轨迹跟踪逻辑核心正确**：
- 插值轨迹更新
- 世界坐标系速度
- 连续时间管理

❌ **主要缺失**：
- 轨迹跟踪特定的观察空间（位置/速度/姿态误差）

⚠️ **可选改进**：
- LOS 制导模式（适配 TT_OA 风格训练）

**优先实施**：阶段 1（观察空间扩展）必须完成才能开始训练。
