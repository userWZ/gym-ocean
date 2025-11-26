# 速度跟踪详解

## 1. 什么是速度跟踪？

### 直观理解

**位置跟踪**: 到达正确的位置  
**速度跟踪**: 以正确的速度运动

### 类比说明

想象你开车去机场：

```
只有位置跟踪（Path Following）:
- 目标：沿着正确的路线开
- 不管速度：可以开得很慢或很快
- 结果：可能会错过航班（时间不对）

位置 + 速度跟踪（Trajectory Tracking）:
- 目标：沿着正确的路线开 + 保持正确的速度
- 严格要求：必须在特定时间到达特定位置
- 结果：准点到达机场
```

---

## 2. 数学定义

### Trajectory（轨迹）的完整定义

轨迹是时间的函数：

```
p_d(t) = [x_d(t), y_d(t), z_d(t)]^T     位置（时间函数）
v_d(t) = dp_d/dt = [ẋ_d(t), ẏ_d(t), ż_d(t)]^T     速度（位置的导数）
a_d(t) = dv_d/dt = [ẍ_d(t), ÿ_d(t), z̈_d(t)]^T     加速度（速度的导数）
```

### 误差定义

```python
# 位置误差
e_p(t) = p(t) - p_d(t) = [
    x(t) - x_d(t),      # x 方向位置误差
    y(t) - y_d(t),      # y 方向位置误差
    z(t) - z_d(t)       # z 方向位置误差
]

# 速度误差（关键！）
e_v(t) = v(t) - v_d(t) = [
    vx(t) - vx_d(t),    # x 方向速度误差
    vy(t) - vy_d(t),    # y 方向速度误差
    vz(t) - vz_d(t)     # z 方向速度误差
]
```

---

## 3. 速度跟踪的计算

### 步骤 1: 获取期望速度

#### 方法 A: 从轨迹导数计算（推荐）

如果你有平滑的轨迹函数 `p_d(t)`：

```python
# 使用样条插值的导数
from scipy.interpolate import CubicSpline

# 轨迹
trajectory = CubicSpline(time_array, position_array)

# 速度（一阶导数）
desired_velocity = trajectory.derivative()(t)  # v_d(t) = dp_d/dt
```

#### 方法 B: 从相邻点的差分估计

如果你只有离散的轨迹点（像你的实现）：

```python
# 在你的 get_observe() 中
if self.step_counter < len(self.x_traj) - 1:
    # 位置差分
    dx = self.x_traj[self.step_counter+1] - self.x_traj[self.step_counter]
    dy = self.y_traj[self.step_counter+1] - self.y_traj[self.step_counter]
    dz = self.z_traj[self.step_counter+1] - self.z_traj[self.step_counter]
    
    # 期望速度 = 位置差 / 时间步长
    v_x_desired = dx / self.dt  # 世界坐标系 X 方向速度
    v_y_desired = dy / self.dt  # 世界坐标系 Y 方向速度
    v_z_desired = dz / self.dt  # 世界坐标系 Z 方向速度
    
    desired_velocity_world = np.array([v_x_desired, v_y_desired, v_z_desired])
```

### 步骤 2: 获取当前速度

#### 关键：坐标系转换

AUV 的速度通常在**体坐标系**（body frame）中定义：

```python
# 你的代码中
self.u = [u, v, w, p, q, r]  # 体坐标系下的速度

# 其中：
# u: 前向速度 (surge)
# v: 横向速度 (sway)
# w: 垂向速度 (heave)
```

但期望速度通常在**世界坐标系**（world frame）中定义：

```python
v_desired = [vx, vy, vz]  # 世界坐标系
```

**需要坐标转换！**

```python
# 体坐标系 → 世界坐标系
def body_to_world(u_body, attitude):
    """
    将体坐标系速度转换到世界坐标系
    
    Args:
        u_body: [u, v, w] 体坐标系速度
        attitude: [phi, theta, psi] 姿态角 (roll, pitch, yaw)
    
    Returns:
        v_world: [vx, vy, vz] 世界坐标系速度
    """
    phi, theta, psi = attitude
    
    # 旋转矩阵（ZYX 欧拉角）
    R = np.array([
        [np.cos(psi)*np.cos(theta), 
         np.cos(psi)*np.sin(theta)*np.sin(phi) - np.sin(psi)*np.cos(phi),
         np.cos(psi)*np.sin(theta)*np.cos(phi) + np.sin(psi)*np.sin(phi)],
        
        [np.sin(psi)*np.cos(theta),
         np.sin(psi)*np.sin(theta)*np.sin(phi) + np.cos(psi)*np.cos(phi),
         np.sin(psi)*np.sin(theta)*np.cos(phi) - np.cos(psi)*np.sin(phi)],
        
        [-np.sin(theta),
         np.cos(theta)*np.sin(phi),
         np.cos(theta)*np.cos(phi)]
    ])
    
    v_world = R @ u_body
    return v_world

# 使用
u_body = self.u[:3]  # [u, v, w]
attitude = self.x[3:6]  # [phi, theta, psi]
v_world = body_to_world(u_body, attitude)
```

### 步骤 3: 计算速度误差

```python
# 世界坐标系中的速度误差
velocity_error = v_world - v_desired

# 或者转换到体坐标系（更常用于控制）
velocity_error_body = world_to_body(velocity_error, attitude)
```

---

## 4. 在你的代码中实现

### 完整示例：修改 get_observe()

```python
def get_observe(self):
    obs = np.zeros((20,1))  # 增加 3 维速度误差
    
    # ========== 现有代码：位置误差 ==========
    self.x_desire = self.x_traj[self.step_counter]
    self.y_desire = self.y_traj[self.step_counter]
    self.z_desire = self.z_traj[self.step_counter]
    
    delta_x = self.x[0] - self.x_desire
    delta_y = self.x[1] - self.y_desire
    delta_z = self.x[2] - self.z_desire
    self.d_path = (delta_x**2 + delta_y**2 + delta_z**2)**0.5
    
    # ========== 新增：计算期望速度 ==========
    if self.step_counter < len(self.x_traj) - 1:
        # 期望位置增量
        dx_d = self.x_traj[self.step_counter+1] - self.x_traj[self.step_counter]
        dy_d = self.y_traj[self.step_counter+1] - self.y_traj[self.step_counter]
        dz_d = self.z_traj[self.step_counter+1] - self.z_traj[self.step_counter]
        
        # 期望速度（世界坐标系）
        self.vx_desired = dx_d / self.dt
        self.vy_desired = dy_d / self.dt
        self.vz_desired = dz_d / self.dt
    else:
        # 最后一步，期望速度为 0
        self.vx_desired = 0.0
        self.vy_desired = 0.0
        self.vz_desired = 0.0
    
    # ========== 新增：转换当前速度到世界坐标系 ==========
    # 当前速度（体坐标系）
    u_body = self.u[0]  # surge
    v_body = self.u[1]  # sway
    w_body = self.u[2]  # heave
    
    # 姿态角
    phi = self.x[3]    # roll
    theta = self.x[4]  # pitch
    psi = self.x[5]    # yaw
    
    # 转换到世界坐标系
    # 简化版本（假设 roll=0, pitch≈0）
    vx_world = u_body * np.cos(psi) - v_body * np.sin(psi)
    vy_world = u_body * np.sin(psi) + v_body * np.cos(psi)
    vz_world = w_body
    
    # 完整版本（考虑所有角度）
    # R = rotation_matrix_zyx(phi, theta, psi)
    # v_world = R @ np.array([u_body, v_body, w_body])
    
    # ========== 新增：计算速度误差 ==========
    self.vx_error = vx_world - self.vx_desired
    self.vy_error = vy_world - self.vy_desired
    self.vz_error = vz_world - self.vz_desired
    
    # 速度误差的范数（总误差）
    self.velocity_error_norm = np.sqrt(
        self.vx_error**2 + self.vy_error**2 + self.vz_error**2
    )
    
    # ========== 现有代码：LOS 制导 ==========
    # ... (保持不变)
    
    # ========== 构建观测 ==========
    obs[0] = delta_x
    obs[1] = delta_y
    obs[2] = delta_z
    obs[3] = self.d_path
    
    # 当前速度（体坐标系）
    obs[4] = self.u[0]
    obs[5] = self.u[1]
    obs[6] = self.u[2]
    obs[7] = self.u[4]  # q
    obs[8] = self.u[5]  # r
    
    # 姿态相关
    obs[9] = np.cos(self.desired_pitch)
    obs[10] = np.sin(self.desired_pitch)
    obs[11] = np.cos(self.desired_pitch - self.x[-2])
    obs[12] = np.sin(self.desired_pitch - self.x[-2])
    obs[13] = np.cos(self.desired_yaw)
    obs[14] = np.sin(self.desired_yaw)
    obs[15] = np.cos(self.desired_yaw - self.x[-1])
    obs[16] = np.sin(self.desired_yaw - self.x[-1])
    
    # ========== 新增：速度误差观测 ==========
    obs[17] = self.vx_error
    obs[18] = self.vy_error
    obs[19] = self.vz_error
    
    return obs.squeeze()
```

---

## 5. 在奖励函数中使用速度误差

### 修改 step_reward()

```python
def step_reward(self):
    step_reward = 0
    
    # ========== 位置误差惩罚（现有） ==========
    d_path = np.sqrt(
        (self.x_desire - self.x[0])**2 +
        (self.y_desire - self.x[1])**2 +
        (self.z_desire - self.x[2])**2
    )
    step_reward -= np.clip(np.log2(d_path + 1e-20), -1, 1)
    
    # ========== 姿态误差惩罚（现有） ==========
    d_pitch = radlimit(self.desired_pitch - self.x[4])
    step_reward += np.cos(d_pitch)
    
    d_yaw = radlimit(self.desired_yaw - self.x[5])
    step_reward += np.cos(d_yaw)
    
    # ========== 新增：速度误差惩罚 ==========
    # 惩罚速度偏差（这是关键！）
    velocity_error_penalty = -0.5 * self.velocity_error_norm
    step_reward += velocity_error_penalty
    
    # 或者分别惩罚各方向
    # step_reward -= 0.3 * (self.vx_error**2 + self.vy_error**2 + self.vz_error**2)
    
    return step_reward, d_path
```

---

## 6. 为什么需要速度跟踪？

### 场景对比

#### 场景 1: 只有位置跟踪

```python
# AUV 在某一时刻
当前位置 = [10, 5, -15]
期望位置 = [10, 5, -15]  ✅ 位置正确

当前速度 = [0, 0, 0]      # 停下来了！
期望速度 = [2, 0, 0]      # 应该以 2 m/s 前进

# 没有速度跟踪 → 不惩罚速度偏差
# 结果：AUV 会停在这里，导致后续所有点都错过
```

#### 场景 2: 位置 + 速度跟踪

```python
# AUV 在某一时刻
当前位置 = [10, 5, -15]
期望位置 = [10, 5, -15]  ✅ 位置正确

当前速度 = [0, 0, 0]
期望速度 = [2, 0, 0]
速度误差 = [-2, 0, 0]    ❌ 速度错误！

# 有速度跟踪 → 惩罚速度偏差
reward -= velocity_error^2  # 获得负奖励
# 结果：AUV 被迫加速，保持正确速度
```

### 数值示例

假设轨迹要求在 10 秒内走 20 米：

```
t=0s:  p_d=[0,0,0],   v_d=[2,0,0]
t=5s:  p_d=[10,0,0],  v_d=[2,0,0]
t=10s: p_d=[20,0,0],  v_d=[2,0,0]
```

**情况 A: 只有位置跟踪（你的现有实现）**

```python
# AUV 以 1 m/s 移动（比期望慢）
t=5s:  p=[5,0,0], v=[1,0,0]
       位置误差 = 5m  ❌
       速度误差 = -1 m/s  （但不惩罚！）

# 持续落后
t=10s: p=[10,0,0], v=[1,0,0]
       位置误差 = 10m  ❌❌
```

**情况 B: 位置 + 速度跟踪**

```python
# AUV 以 1 m/s 移动
t=1s:  p=[1,0,0], v=[1,0,0]
       位置误差 = 1m
       速度误差 = -1 m/s  ❌ 被惩罚！
       → 智能体学到：需要加速

# 智能体加速到 2 m/s
t=5s:  p=[10,0,0], v=[2,0,0]
       位置误差 = 0m  ✅
       速度误差 = 0 m/s  ✅
```

---

## 7. 实际例子：编队飞行

### 场景：两个 AUV 需要同时到达目标

```
AUV-1 和 AUV-2 需要在 t=10s 同时到达 [100, 0, -20]
```

**只有位置跟踪**:
```python
t=10s:
  AUV-1: position=[100,0,-20] ✅ 到达
  AUV-2: position=[80,0,-20]  ❌ 落后 20m

# 无法协同！
```

**位置 + 速度跟踪**:
```python
# 两个 AUV 都必须以相同的速度前进
t=5s:
  AUV-1: v=[10,0,0] ✅
  AUV-2: v=[10,0,0] ✅

t=10s:
  AUV-1: position=[100,0,-20] ✅ 到达
  AUV-2: position=[100,0,-20] ✅ 同时到达

# 完美协同！
```

---

## 8. 实现检查清单

在你的代码中添加速度跟踪需要：

- [ ] **计算期望速度** (从轨迹导数或差分)
- [ ] **获取当前速度** (可能需要坐标转换)
- [ ] **计算速度误差** (desired - current)
- [ ] **添加到观测空间** (让 RL 智能体看到速度误差)
- [ ] **在奖励中惩罚速度误差** (让智能体学会控制速度)

---

## 9. 简化版实现（快速开始）

如果你想快速测试，这里是最小修改：

```python
def get_observe(self):
    # ... 现有代码 ...
    
    # 添加这几行
    if self.step_counter < len(self.x_traj) - 1:
        # 期望速度（简化，忽略坐标转换）
        dx = (self.x_traj[self.step_counter+1] - self.x_traj[self.step_counter]) / self.dt
        dy = (self.y_traj[self.step_counter+1] - self.y_traj[self.step_counter]) / self.dt
        
        # 当前速度（粗略估计）
        current_vx = self.u[0] * np.cos(self.x[5])
        current_vy = self.u[0] * np.sin(self.x[5])
        
        # 速度误差
        self.vx_error = current_vx - dx
        self.vy_error = current_vy - dy
    
    # ... 返回 obs ...

def step_reward(self):
    # ... 现有代码 ...
    
    # 添加这一行
    step_reward -= 0.3 * (self.vx_error**2 + self.vy_error**2)
    
    return step_reward, d_path
```

---

## 10. 总结

### 速度跟踪的本质

```
位置跟踪: "去哪里"
速度跟踪: "以什么速度去"
```

### 关键公式

```python
# 期望速度（从轨迹导数）
v_d(t) = dp_d(t) / dt

# 速度误差
e_v = v_current - v_desired

# PD 控制
control = -K_p * e_p - K_d * e_v
```

### 为什么重要？

- ✅ 实现真正的时间同步
- ✅ 防止 AUV 提前或延迟
- ✅ 支持编队协同
- ✅ 更精确的轨迹跟踪

没有速度跟踪 = Path Following（路径跟随）  
有速度跟踪 = Trajectory Tracking（轨迹跟踪）


