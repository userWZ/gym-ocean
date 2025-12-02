# Path Following Problem Definition
# 路径跟随问题定义

## 📋 文档概述

本文档严格定义了 AUV (Autonomous Underwater Vehicle) 3D 路径跟随问题的数学模型、控制律和计算流程。

---

## 1. 问题定义 (Problem Statement)

### 1.1 目标
给定一条空间参数化路径 $\mathbf{p}(s)$，设计控制律使 AUV 收敛到该路径并沿路径运动，同时满足：
- **几何收敛**：横向误差 $e \to 0$，高度误差 $h \to 0$
- **方向对齐**：航向误差 $\tilde{\chi} \to 0$，俯仰误差 $\tilde{\upsilon} \to 0$
- **无时间约束**：不要求在特定时间到达特定点（Path Following，非 Path Tracking）

### 1.2 约束条件
- 执行器饱和：推力、舵角、升降舵角有物理限制
- 速度限制：$|\mathbf{v}| \leq v_{\max}$
- 姿态限制：横滚角、俯仰角有安全范围
- 避障要求：与障碍物保持安全距离

---

## 2. 坐标系定义 (Coordinate Frames)

### 2.1 北东地坐标系 (NED: North-East-Down)
**惯性坐标系**，固定在地球表面：
- $x$-轴：指向北（North）
- $y$-轴：指向东（East）
- $z$-轴：指向下（Down，深度为正）

### 2.2 体坐标系 (Body Frame)
**随动坐标系**，固定在 AUV 上：
- $x_b$-轴：沿 AUV 纵轴向前
- $y_b$-轴：指向右侧
- $z_b$-轴：指向下方

### 2.3 路径坐标系 (Path Frame / Serret-Frenet Frame)
**路径相关的正交坐标系**：
- $x_p$-轴：沿路径切线方向（along-track）
- $y_p$-轴：垂直于路径（cross-track）
- $z_p$-轴：垂直向下（altitude）

---

## 3. 状态变量 (State Variables)

### 3.1 位置和姿态 (Position and Attitude)

**惯性坐标系下的位置向量**：
$$
\boldsymbol{\eta}_1 = \begin{bmatrix} x \\ y \\ z \end{bmatrix} \in \mathbb{R}^3
$$

**欧拉角（ZYX顺序）**：
$$
\boldsymbol{\eta}_2 = \begin{bmatrix} \phi \\ \theta \\ \psi \end{bmatrix} = \begin{bmatrix} \text{roll} \\ \text{pitch} \\ \text{yaw} \end{bmatrix} \in \mathbb{R}^3
$$

**完整位姿向量**：
$$
\boldsymbol{\eta} = \begin{bmatrix} \boldsymbol{\eta}_1 \\ \boldsymbol{\eta}_2 \end{bmatrix} = \begin{bmatrix} x \\ y \\ z \\ \phi \\ \theta \\ \psi \end{bmatrix} \in \mathbb{R}^6
$$

### 3.2 速度 (Velocities)

**体坐标系下的线速度**：
$$
\mathbf{v} = \begin{bmatrix} u \\ v \\ w \end{bmatrix} \in \mathbb{R}^3
$$
- $u$：纵向速度（surge）
- $v$：横向速度（sway）
- $w$：垂向速度（heave）

**体坐标系下的角速度**：
$$
\boldsymbol{\omega} = \begin{bmatrix} p \\ q \\ r \end{bmatrix} \in \mathbb{R}^3
$$
- $p$：横滚角速度（roll rate）
- $q$：俯仰角速度（pitch rate）
- $r$：偏航角速度（yaw rate）

**完整速度向量**：
$$
\boldsymbol{\nu} = \begin{bmatrix} \mathbf{v} \\ \boldsymbol{\omega} \end{bmatrix} = \begin{bmatrix} u \\ v \\ w \\ p \\ q \\ r \end{bmatrix} \in \mathbb{R}^6
$$

### 3.3 航向角和俯仰角 (Course and Pitch Angles)

**航向角（水平面内的速度方向）**：
$$
\chi = \arctan2(v, u)
$$

**俯仰角（相对水平面的速度方向）**：
$$
\upsilon = \arctan2(-w, \sqrt{u^2 + v^2})
$$

注意：$\chi$ 和 $\upsilon$ 是**速度方向角**，不同于欧拉角 $\psi$（yaw）和 $\theta$（pitch）。

---

## 4. 路径定义 (Path Definition)

### 4.1 空间参数化路径

路径由空间参数 $s \in [0, L]$ 参数化：
$$
\mathbf{p}(s) = \begin{bmatrix} p_x(s) \\ p_y(s) \\ p_z(s) \end{bmatrix} \in \mathbb{R}^3
$$

其中：
- $s$：路径进度参数（arc length 或任意单调参数）
- $L$：路径总长度
- $\mathbf{p}(s)$：路径上 $s$ 位置处的坐标

### 4.2 路径方向角

**路径切线向量**：
$$
\mathbf{t}(s) = \frac{d\mathbf{p}}{ds} = \begin{bmatrix} \frac{dp_x}{ds} \\ \frac{dp_y}{ds} \\ \frac{dp_z}{ds} \end{bmatrix}
$$

**路径航向角**（水平面投影方向）：
$$
\chi_p(s) = \arctan2\left(\frac{dp_y}{ds}, \frac{dp_x}{ds}\right)
$$

**路径俯仰角**（相对水平面倾角）：
$$
\upsilon_p(s) = \arctan2\left(-\frac{dp_z}{ds}, \sqrt{\left(\frac{dp_x}{ds}\right)^2 + \left(\frac{dp_y}{ds}\right)^2}\right)
$$

---

## 5. 坐标变换 (Coordinate Transformations)

### 5.1 旋转矩阵 (Rotation Matrix)

**从体坐标系到惯性坐标系的旋转矩阵（ZYX 欧拉角）**：
$$
\mathbf{R}(\phi, \theta, \psi) = \mathbf{R}_z(\psi) \mathbf{R}_y(\theta) \mathbf{R}_x(\phi)
$$

展开为：
$$
\mathbf{R} = \begin{bmatrix}
c\psi c\theta & c\psi s\theta s\phi - s\psi c\phi & c\psi s\theta c\phi + s\psi s\phi \\
s\psi c\theta & s\psi s\theta s\phi + c\psi c\phi & s\psi s\theta c\phi - c\psi s\phi \\
-s\theta & c\theta s\phi & c\theta c\phi
\end{bmatrix}
$$

其中 $c\alpha = \cos\alpha$，$s\alpha = \sin\alpha$。

### 5.2 路径坐标系旋转矩阵

**路径坐标系到惯性坐标系的旋转矩阵**（假设 roll = 0）：
$$
\mathbf{R}_p(\chi_p, \upsilon_p) = \mathbf{R}(0, \upsilon_p, \chi_p)
$$

简化为：
$$
\mathbf{R}_p = \begin{bmatrix}
c\chi_p c\upsilon_p & -s\chi_p & c\chi_p s\upsilon_p \\
s\chi_p c\upsilon_p & c\chi_p & s\chi_p s\upsilon_p \\
-s\upsilon_p & 0 & c\upsilon_p
\end{bmatrix}
$$

### 5.3 最小有符号角 (Smallest Signed Angle)

将角度 $\alpha$ 标准化到 $[-\pi, \pi]$：
$$
\text{ssa}(\alpha) = \left(\alpha + \pi\right) \mod 2\pi - \pi
$$

---

## 6. 路径跟踪误差 (Path Following Errors)

### 6.1 位置误差向量

**惯性坐标系下的位置误差**：
$$
\boldsymbol{\epsilon}_{\text{NED}} = \boldsymbol{\eta}_1 - \mathbf{p}(s) = \begin{bmatrix} x - p_x(s) \\ y - p_y(s) \\ z - p_z(s) \end{bmatrix}
$$

### 6.2 路径坐标系下的误差

**坐标变换到路径坐标系**：
$$
\boldsymbol{\epsilon}_p = \mathbf{R}_p^T(\chi_p, \upsilon_p) \cdot \boldsymbol{\epsilon}_{\text{NED}}
$$

**误差分量**：
$$
\boldsymbol{\epsilon}_p = \begin{bmatrix} \epsilon_{\parallel} \\ e \\ h \end{bmatrix}
$$

其中：
- $\epsilon_{\parallel}$：沿轨误差（along-track error）
- $e$：横向误差（cross-track error）
- $h$：高度误差（altitude error）

**物理含义**：
- $e > 0$：车辆在路径左侧
- $e < 0$：车辆在路径右侧
- $h > 0$：车辆在路径上方（更浅）
- $h < 0$：车辆在路径下方（更深）

---

## 7. 前视制导律 (Lookahead Guidance Law)

### 7.1 制导律原理

**Line-of-Sight (LOS) 制导**：使车辆朝向路径前方 $\Delta$ 距离处的点，而不是最近点。

**前视点（Lookahead Point）**：
$$
\mathbf{p}_{\text{LA}} = \mathbf{p}(s) + \Delta \cdot \mathbf{t}(s)
$$

其中 $\Delta > 0$ 是**前视距离（lookahead distance）**。

### 7.2 航向修正 (Heading Correction)

**期望航向修正角**：
$$
\chi_r = \arctan2(-e, \Delta)
$$

**期望航向角**：
$$
\chi_d = \chi_p + \chi_r
$$

**推导**：
在路径坐标系中，前视点的横向位置为 $-e$（负号使车辆转向路径），纵向位置为 $\Delta$，因此：
$$
\tan(\chi_r) = \frac{-e}{\Delta}
$$

### 7.3 俯仰修正 (Pitch Correction)

**考虑横向偏差的斜距**：
$$
\Delta_{\text{slant}} = \sqrt{e^2 + \Delta^2}
$$

**期望俯仰修正角**：
$$
\upsilon_r = \arctan2(h, \Delta_{\text{slant}})
$$

**期望俯仰角**：
$$
\upsilon_d = \upsilon_p + \upsilon_r
$$

**推导**：
在考虑横向偏差后，车辆到前视点的实际水平距离为 $\Delta_{\text{slant}}$，高度差为 $h$，因此：
$$
\tan(\upsilon_r) = \frac{h}{\sqrt{e^2 + \Delta^2}}
$$

### 7.4 几何图解

**俯视图（Horizontal Plane）**：
```
        路径
         |
         * p(s)
         |
         |  前视点
         |    *
         |   /|
         |  / |
         | /  | Δ
         |/   |
        车辆  |
         *    |
         ↑    |
         |    |
         e    |
         
chi_r = arctan2(-e, Δ)
```

**侧视图（Vertical Plane）**：
```
           前视点
             *
            /|
           / |h
          /  |
         /   |
        *────┴──
       车辆    Δ_slant = √(e² + Δ²)
       
upsilon_r = arctan2(h, √(e² + Δ²))
```

---

## 8. 姿态误差 (Attitude Errors)

### 8.1 航向误差

**航向误差**（车辆航向相对期望航向）：
$$
\tilde{\chi} = \text{ssa}(\chi - \chi_d)
$$

其中：
- $\chi$：车辆当前航向角
- $\chi_d = \chi_p + \chi_r$：期望航向角
- $\text{ssa}(\cdot)$：角度标准化到 $[-\pi, \pi]$

**归一化航向误差**（用于强化学习观测）：
$$
\tilde{\chi}_{\text{norm}} = \text{clip}\left(\frac{\tilde{\chi}}{\pi}, -1, 1\right)
$$

### 8.2 俯仰误差

**俯仰误差**（车辆俯仰相对期望俯仰）：
$$
\tilde{\upsilon} = \text{ssa}(\upsilon - \upsilon_d)
$$

其中：
- $\upsilon$：车辆当前俯仰角
- $\upsilon_d = \upsilon_p + \upsilon_r$：期望俯仰角

**归一化俯仰误差**：
$$
\tilde{\upsilon}_{\text{norm}} = \text{clip}\left(\frac{\tilde{\upsilon}}{\pi}, -1, 1\right)
$$

---

## 9. 完整算法流程 (Complete Algorithm)

### 9.1 输入 (Input)
1. AUV 当前状态：$\boldsymbol{\eta} = [x, y, z, \phi, \theta, \psi]^T$
2. AUV 当前速度：$\boldsymbol{\nu} = [u, v, w, p, q, r]^T$
3. 路径对象：$\mathbf{p}(s)$
4. 当前路径进度：$s$

### 9.2 步骤 1：获取路径信息

**路径位置**：
$$
\mathbf{p}(s) = [p_x(s), p_y(s), p_z(s)]^T
$$

**路径方向角**：
$$
\chi_p = \arctan2\left(\frac{dp_y}{ds}, \frac{dp_x}{ds}\right)
$$
$$
\upsilon_p = \arctan2\left(-\frac{dp_z}{ds}, \sqrt{\left(\frac{dp_x}{ds}\right)^2 + \left(\frac{dp_y}{ds}\right)^2}\right)
$$

### 9.3 步骤 2：计算位置误差（路径坐标系）

**构建旋转矩阵**（roll = 0）：
$$
\mathbf{R}_p = \mathbf{R}(0, \upsilon_p, \chi_p)
$$

**惯性坐标系下的位置误差**：
$$
\boldsymbol{\epsilon}_{\text{NED}} = \begin{bmatrix} x \\ y \\ z \end{bmatrix} - \begin{bmatrix} p_x(s) \\ p_y(s) \\ p_z(s) \end{bmatrix}
$$

**变换到路径坐标系**：
$$
\begin{bmatrix} \epsilon_{\parallel} \\ e \\ h \end{bmatrix} = \mathbf{R}_p^T \cdot \boldsymbol{\epsilon}_{\text{NED}}
$$

**提取跟踪误差**：
- 横向误差：$e = (\mathbf{R}_p^T \cdot \boldsymbol{\epsilon}_{\text{NED}})_2$
- 高度误差：$h = (\mathbf{R}_p^T \cdot \boldsymbol{\epsilon}_{\text{NED}})_3$

### 9.4 步骤 3：计算制导命令（前视律）

**航向修正**：
$$
\chi_r = \arctan2(-e, \Delta)
$$

**期望航向**：
$$
\chi_d = \chi_p + \chi_r
$$

**斜距计算**：
$$
\Delta_{\text{slant}} = \sqrt{e^2 + \Delta^2}
$$

**俯仰修正**：
$$
\upsilon_r = \arctan2(h, \Delta_{\text{slant}})
$$

**期望俯仰**：
$$
\upsilon_d = \upsilon_p + \upsilon_r
$$

### 9.5 步骤 4：计算姿态误差

**航向角计算**（从速度）：
$$
\chi = \arctan2(v, u)
$$

**俯仰角计算**（从速度）：
$$
\upsilon = \arctan2(-w, \sqrt{u^2 + v^2})
$$

**航向误差**：
$$
\tilde{\chi} = \text{ssa}(\chi - \chi_d)
$$

**俯仰误差**：
$$
\tilde{\upsilon} = \text{ssa}(\upsilon - \upsilon_d)
$$

### 9.6 输出 (Output)
返回跟踪状态信息：
$$
\begin{cases}
e & \text{横向误差（cross-track error）} \\
h & \text{高度误差（altitude error）} \\
\tilde{\chi} & \text{航向误差（heading error）} \\
\tilde{\upsilon} & \text{俯仰误差（pitch error）} \\
\chi_d & \text{期望航向（desired heading）} \\
\upsilon_d & \text{期望俯仰（desired pitch）} \\
\chi_p & \text{路径航向（path heading）} \\
\upsilon_p & \text{路径俯仰（path pitch）}
\end{cases}
$$

---

## 10. 参数说明 (Parameter Specifications)

### 10.1 核心参数

| 符号 | 名称 | 典型值 | 单位 | 说明 |
|------|------|--------|------|------|
| $\Delta$ | 前视距离 | 10.0 | m | lookahead distance，控制收敛速度 |
| $L$ | 路径长度 | 变化 | m | 总路径长度 |
| $s$ | 路径进度 | $[0, L]$ | m | 当前沿路径的位置 |
| $v_{\text{cruise}}$ | 巡航速度 | 1.0 | m/s | 期望前进速度 |
| $r_{\text{accept}}$ | 接受半径 | 5.0 | m | 到达目标的判定距离 |

### 10.2 前视距离选择准则

**前视距离 $\Delta$ 的影响**：

1. **大前视距离**（$\Delta \gg e_{\max}$）：
   - ✅ 轨迹平滑
   - ✅ 稳定性高
   - ❌ 收敛慢
   - ❌ 转弯响应慢
   
2. **小前视距离**（$\Delta \approx e_{\max}$）：
   - ✅ 收敛快
   - ✅ 转弯灵敏
   - ❌ 可能振荡
   - ❌ 对噪声敏感

**推荐选择**：
$$
\Delta \in [2R_{\text{min}}, 5R_{\text{min}}]
$$
其中 $R_{\text{min}}$ 是车辆的最小转弯半径。

**典型值**：
- 慢速 AUV：$\Delta = 5 \sim 10$ m
- 快速 AUV：$\Delta = 10 \sim 20$ m
- 高机动性：$\Delta = 2 \sim 5$ m

---

## 11. 收敛性分析 (Convergence Analysis)

### 11.1 Lyapunov 函数

定义 Lyapunov 候选函数：
$$
V = \frac{1}{2}(e^2 + h^2)
$$

### 11.2 Lyapunov 导数

沿着闭环系统的轨迹：
$$
\dot{V} = e\dot{e} + h\dot{h}
$$

**关键性质**：
- 如果 $\chi \to \chi_d$ 且 $\upsilon \to \upsilon_d$
- 则 $\dot{V} < 0$ 当 $e \neq 0$ 或 $h \neq 0$
- 因此 $V \to 0$，即 $e \to 0$ 且 $h \to 0$

### 11.3 渐近稳定性

在以下条件下，系统渐近稳定：
1. 路径曲率有界：$|\kappa| < \kappa_{\max}$
2. 前视距离满足：$\Delta > \Delta_{\min}$
3. 速度恒定：$u = v_{\text{cruise}} > 0$

**结论**：车辆将收敛到路径并沿路径稳定运动。

---

## 12. 实现细节 (Implementation Details)

### 12.1 数值稳定性

**除零保护**：
$$
\chi_r = \arctan2(-e, \max(\Delta, \epsilon))
$$
其中 $\epsilon = 10^{-6}$ 是小的正数。

**角度连续性**：
使用 `ssa()` 函数确保角度在 $[-\pi, \pi]$ 范围内，避免跳变。

### 12.2 路径进度更新

**寻找最近点**（优化问题）：
$$
s^* = \arg\min_{s \in [0, L]} \|\boldsymbol{\eta}_1 - \mathbf{p}(s)\|_2
$$

**数值方法**：
- 使用局部搜索（从上一时刻的 $s$ 开始）
- 避免全局搜索以提高效率

### 12.3 奇异点处理

**俯仰角奇异点**（$u = v = 0$）：
$$
\upsilon = \begin{cases}
\arctan2(-w, \sqrt{u^2 + v^2}) & \text{if } u^2 + v^2 > \epsilon \\
0 & \text{otherwise}
\end{cases}
$$

---

## 13. 代码映射 (Code Mapping)

### 13.1 原始代码对应

```python
# 步骤2：计算位置误差
SF_rotation = geom.Rzyx(0, upsilon_p, chi_p)  # 对应 R_p
epsilon = SF_rotation.T @ (vessel.position - path(s))  # 对应 R_p^T · ε_NED
e = epsilon[1]  # 对应 e
h = epsilon[2]  # 对应 h

# 步骤3：前视制导律
chi_r = np.arctan2(-e, self.la_dist)  # 对应 χ_r
upsilon_r = np.arctan2(h, np.sqrt(e**2 + self.la_dist**2))  # 对应 υ_r
chi_d = chi_p + chi_r  # 对应 χ_d
upsilon_d = upsilon_p + upsilon_r  # 对应 υ_d

# 步骤4：计算姿态误差
chi_error = geom.ssa(vessel.chi - chi_d)  # 对应 χ̃
upsilon_error = geom.ssa(vessel.upsilon - upsilon_d)  # 对应 υ̃
```

### 13.2 新代码对应

```python
# PathFollower._compute_position_errors()
R_path = geomutils.Rzyx(0, path_pitch, path_heading)  # 对应 R_p
error_path_frame = R_path.T @ position_error  # 对应 R_p^T · ε_NED
cross_track_error = error_path_frame[1]  # 对应 e
altitude_error = error_path_frame[2]  # 对应 h

# PathFollower._compute_guidance()
chi_correction = np.arctan2(-cross_track_error, self.lookahead_distance)  # 对应 χ_r
desired_heading = path_heading + chi_correction  # 对应 χ_d
lateral_distance = np.sqrt(cross_track_error**2 + self.lookahead_distance**2)  # 对应 Δ_slant
upsilon_correction = np.arctan2(altitude_error, lateral_distance)  # 对应 υ_r
desired_pitch = path_pitch + upsilon_correction  # 对应 υ_d

# PathFollower.update()
self.heading_error = geomutils.ssa(vehicle_yaw - desired_heading)  # 对应 χ̃
self.pitch_error = geomutils.ssa(vehicle_pitch - desired_pitch)  # 对应 υ̃
```

---

## 14. 参考文献 (References)

### 14.1 核心文献

1. **Fossen, T. I. (2011)**. *Handbook of Marine Craft Hydrodynamics and Motion Control*. 
   - Chapter 10: Guidance Systems
   - Chapter 14: Path Following

2. **Breivik, M., & Fossen, T. I. (2009)**. 
   *Guidance Laws for Autonomous Underwater Vehicles*. 
   In Underwater Vehicles (pp. 51-76).
   - 提出 LOS 制导律和收敛性证明

3. **Aguiar, A. P., & Hespanha, J. P. (2007)**. 
   *Trajectory-Tracking and Path-Following of Underactuated Autonomous Vehicles with Parametric Modeling Uncertainty*. 
   IEEE Transactions on Automatic Control, 52(8), 1362-1379.
   - 区分 path following 和 trajectory tracking

### 14.2 相关理论

4. **Encarnação, P., & Pascoal, A. (2001)**. 
   *Combined trajectory tracking and path following for underwater vehicles*. 
   - 3D path following 控制设计

5. **Børhaug, E., Pavlov, A., & Pettersen, K. Y. (2008)**. 
   *Integral LOS control for path following of underactuated marine surface vessels*.
   - 积分 LOS 方法，处理海流扰动

---

## 15. 总结 (Summary)

### 15.1 关键公式汇总

**位置误差**：
$$
\begin{bmatrix} \epsilon_{\parallel} \\ e \\ h \end{bmatrix} = \mathbf{R}_p^T(\chi_p, \upsilon_p) \cdot (\boldsymbol{\eta}_1 - \mathbf{p}(s))
$$

**前视制导律**：
$$
\begin{aligned}
\chi_d &= \chi_p + \arctan2(-e, \Delta) \\
\upsilon_d &= \upsilon_p + \arctan2\left(h, \sqrt{e^2 + \Delta^2}\right)
\end{aligned}
$$

**姿态误差**：
$$
\begin{aligned}
\tilde{\chi} &= \text{ssa}(\chi - \chi_d) \\
\tilde{\upsilon} &= \text{ssa}(\upsilon - \upsilon_d)
\end{aligned}
$$

### 15.2 设计参数

**主要可调参数**：
- $\Delta$：前视距离（影响收敛速度和稳定性）
- $v_{\text{cruise}}$：巡航速度（影响路径跟踪精度）

**推荐值**：
- $\Delta = 10$ m（中等机动性 AUV）
- $v_{\text{cruise}} = 1.0$ m/s（标准巡航）

### 15.3 算法特点

**优点**：
- ✅ 计算简单高效
- ✅ 渐近稳定（理论保证）
- ✅ 无需时间同步
- ✅ 对路径形状鲁棒

**限制**：
- ⚠️ 要求路径曲率有界
- ⚠️ 假设速度恒定或慢变
- ⚠️ 不考虑执行器动态

---

## 附录 A: 符号表 (Notation Table)

| 符号 | 含义 | 维度 |
|------|------|------|
| $\boldsymbol{\eta}$ | 位姿向量 | $\mathbb{R}^6$ |
| $\boldsymbol{\nu}$ | 速度向量 | $\mathbb{R}^6$ |
| $\mathbf{p}(s)$ | 路径函数 | $\mathbb{R}^3$ |
| $s$ | 路径参数 | $\mathbb{R}$ |
| $\chi, \upsilon$ | 航向角、俯仰角 | rad |
| $\chi_p, \upsilon_p$ | 路径航向、俯仰 | rad |
| $\chi_d, \upsilon_d$ | 期望航向、俯仰 | rad |
| $e, h$ | 横向误差、高度误差 | m |
| $\Delta$ | 前视距离 | m |
| $\mathbf{R}_p$ | 路径旋转矩阵 | $SO(3)$ |
| $\tilde{\chi}, \tilde{\upsilon}$ | 航向误差、俯仰误差 | rad |

---

**文档版本**: v1.0  
**最后更新**: 2024-10-27  
**作者**: Gym-Ocean 项目组  
**状态**: 正式版本 ✅

