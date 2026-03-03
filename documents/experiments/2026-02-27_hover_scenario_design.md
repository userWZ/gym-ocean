---
title: Hover (Station-Keeping) 场景设计：文献调研与方案定义
version: 1.0.0
created: 2026-02-27
updated: 2026-02-27
author: Gym-Ocean Team
status: draft
---

# Hover (Station-Keeping) 场景设计

## 1. 文献调研

### 1.1 核心参考论文

| # | 论文 | 年份 | 平台/车辆 | 任务 | 关键贡献 |
|---|------|------|-----------|------|----------|
| **P1** | Tuncay et al., "Fast Policy Learning for 6-DOF Position Control of Underwater Vehicles" (arXiv:2512.13359) | 2025 | BlueROV2 Heavy / MJX-JAX | 6-DOF position control + disturbance rejection | 误差基观测、体坐标系力矩动作、<2min 训练、真实 AUV 零样本迁移 |
| **P2** | Cai, Chang & Girdhar, "Learning to Swim: RL for 6-DOF Control of Thruster-driven AUVs" (arXiv:2410.00120, ICRA 2025) | 2024 | CUREE / IsaacLab | Station-keeping + trajectory tracking | 指令条件化控制、域随机化、零样本 Sim2Real |
| **P3** | Chu et al., "MarineGym: A High-Performance RL Platform for Underwater Robotics" (arXiv:2503.09203) | 2025 | BlueROV2, BlueROV2 Heavy, HAUV, LAUV, iAUV / Isaac Sim | Station-keeping, tracking, docking | GPU 并行仿真 (250K FPS)、5 种 UUV 模型、基准任务集 |
| **P4** | Chu et al., "MarineGym: Accelerated Training for UVs with High-Fidelity RL Simulation" (arXiv:2410.14117) | 2024 | BlueROV2 Heavy / Isaac Sim | Station-keeping, circle/helix/lemniscate tracking | 10000x 实时加速、位置误差 <0.1m |
| **P5** | Walters et al., "Online Approximate Optimal Station Keeping of a Marine Craft in the Presence of an Irrotational Current" (IEEE Trans. Robotics, 2018) | 2018 | 水面/水下载具 | Station-keeping with ocean current | 在线最优控制、洋流扰动下的定点保持 |
| **P6** | Andersen et al., "Station-Keeping Control of a Hovering Over-Actuated AUV Under Ocean Current Effects" (IEEE J-OE, 2021) | 2021 | 过驱动 AUV | 水平面 station-keeping | 洋流效应、模型不确定性、水平面定位保持 |
| **P7** | Sufán & Troni, "Swim4Real: DRL-based Energy-Efficient and Agile 6-DOF Control for UVs" (IEEE RA-L, 2025) | 2025 | AUV | 6-DOF trajectory following | 端到端 DRL 控制、15h 训练、实水验证 |

### 1.2 Station-Keeping 任务的共性定义

通过文献分析，Station-Keeping（Hover/定点保持）任务在海洋机器人领域有一致的定义范式：

**问题定义**：给定一个目标姿态 $\eta_d = [x_d, y_d, z_d, \phi_d, \theta_d, \psi_d]^T$，控制 AUV 从任意初始状态 $\eta_0$ 调节到 $\eta_d$ 并持续维持，同时抵抗外部扰动（洋流、波浪）。

这本质上是一个 **调节问题 (regulation problem)**，与 tracking（跟踪问题）相对：

- **Regulation**：将状态从偏差调节到固定设定点
- **Tracking**：跟随时变参考轨迹

**关键区别**：regulation 需要处理的是 **稳态保持** 和 **扰动抑制**，而非路径规划。

### 1.3 各论文的环境设计要素对比

#### 1.3.1 观测空间

| 论文 | 观测维度 | 坐标系 | 组成 |
|------|---------|--------|------|
| **P1** (Tuncay) | **12D** | **体坐标系** | 位置误差 $(\Delta x, \Delta y, \Delta z)$ + 姿态误差(axis-angle 3D) + 线速度 $(u,v,w)$ + 角速度 $(p,q,r)$ |
| **P2** (Cai) | **17D** | 体坐标系 | 位置偏差 $\vec{x}_{offset}$ (3D) + 期望四元数 $\vec{q}_{des}$ (4D) + 当前四元数 $\vec{q}$ (4D) + 线速度 (3D) + 角速度 (3D) |
| **P3/P4** (MarineGym) | **12D** | 体坐标系 | 位置误差 $\eta^e$ (6D) + 速度 $\nu$ (6D) |
| **Gym-Ocean (当前)** | **243D** | 世界坐标系 | 载具状态 (9D) + 相对位置 (3D) + 海流 (3D) + 声纳 (225D) + 能量 (3D) |

**文献共识**：
1. **体坐标系误差**：所有论文均使用体坐标系 (body-frame) 表达位置误差，而非世界坐标系的绝对位置
2. **最小化维度**：12-17D 足以完成 6-DOF 控制，无需声纳等高维传感器
3. **误差基观测**：直接提供 "目标-当前" 的误差信号，降低网络学习负担

> **P1 原文 (Tuncay et al.)**: "For positions, we adopt an error-based observation space, where the policy directly receives the difference between the current state and the desired reference... such formulations increase the input dimensionality and place the burden of computing control errors on the neural network."

#### 1.3.2 动作空间

| 论文 | 动作维度 | 类型 | 说明 |
|------|---------|------|------|
| **P1** (Tuncay) | **6D** | 体坐标系力/力矩 | $(F_x, F_y, F_z, \tau_\phi, \tau_\theta, \tau_\psi)$, 归一化到 $[-1,1]$ |
| **P2** (Cai) | **6D** | 推进器转速 | 6 个推进器各自的转速命令 |
| **P3/P4** (MarineGym) | **N-D** | 推进器油门 | $N$ 个推进器油门 $f_i \in [-1, 1]$ |
| **Gym-Ocean (当前)** | **3D** | 舵/升降舵/推力 | $(thrust, rudder, elevator)$, 归一化到 $[-1,1]$ |

**分析**：
- 全驱动载具 (over-actuated, 如 BlueROV2 Heavy) 使用 6D 力矩或 N 推进器命令
- **欠驱动载具** (underactuated, 如 NTNU AUV) 只能通过 3 个控制输入 (推力+舵+升降舵) 间接控制 6-DOF
- Gym-Ocean 的 NTNU 载具是典型的鱼雷型欠驱动 AUV，3D 动作空间是合理的硬件限制

> **关键约束**：NTNU AUV 无法直接产生侧向力 (sway force) 和垂直力 (heave force)，必须通过改变航向和俯仰来间接实现位置控制。这使得 hover 任务比全驱动 ROV 困难得多。

#### 1.3.3 奖励函数

| 论文 | 奖励类型 | 组成 |
|------|---------|------|
| **P1** (Tuncay) | 惩罚型（负值） | $r_t = r_{pos} + r_{att} + r_{act} + r_{vel} + r_{act\_mavg}$；所有项为负的平方误差 |
| **P2** (Cai) | 奖励型（正值） | $r_t = \lambda_x e^{-\|\|x_{offset}\|\|^2} + \lambda_q e^{-\|angle\|} + \lambda_p r_p$；高斯指数形式 |
| **P3/P4** (MarineGym) | 距离型 | $-\sqrt{(\Delta x)^2 + (\Delta y)^2 + (\Delta z)^2}$；负欧氏距离 |
| **Gym-Ocean (当前)** | 混合型（正值为主） | 高斯位置 + 稳定区域奖励 + 条件化速度 + 姿态 + 能量 + 平滑度 + 碰撞 + 成功奖励 |

**文献共识**：
1. **位置误差**：$e^{-\|error\|^2/\sigma^2}$ (Gaussian) 或 $-\|error\|^2$ (quadratic penalty) 是两种主流形式
2. **动作惩罚**：$-w_{act}\|\tau\|^2$ 阻止激进控制
3. **速度/角速度惩罚**：$-w_{vel}\|\omega\|^2$ 阻止振荡
4. **平滑度惩罚**：$-w_{mavg}\|a_t - \bar{a}\|^2$ 促进 Sim2Real 迁移

> **P1 原文**: "To promote smoother controls, we penalize deviations of the current action from the moving average of past actions. This term is particularly important for sim-to-real transfer."

#### 1.3.4 初始条件与重置策略

| 论文 | 初始位置偏移 | 初始姿态 | 初始速度 | 回合时长 |
|------|------------|---------|---------|---------|
| **P1** (Tuncay) | 目标点 ±2m 随机 | ±60° 随机 | 零 | 512 步 |
| **P2** (Cai) | ±2m 随机 | 随机单位旋转 | 零 | 3 秒 (~150 步) |
| **P3/P4** (MarineGym) | 未明确 | 未明确 | 未明确 | ~1000 步 |
| **Gym-Ocean (当前)** | **0m (在目标点)** | 零 | 零 | 2000 步 |

**关键差异**：
- 文献中 station-keeping 任务**总是从目标点的随机偏移处开始**，而非从目标点本身开始
- 这是因为 regulation 问题的核心是 **从偏差状态调节回目标**，如果从目标开始，任务过于简单
- Gym-Ocean 当前从目标位置开始 → 在无洋流条件下零动作即最优 → 不能有效评估控制能力

#### 1.3.5 评估指标

| 指标 | 说明 | 文献来源 |
|------|------|---------|
| **Position RMSE** (m) | 全回合位置均方根误差 | P1, P4, P6 |
| **Attitude RMSE** (rad/deg) | 全回合姿态均方根误差 | P1 |
| **3D Position RMSE** | $\sqrt{RMSE_x^2 + RMSE_y^2 + RMSE_z^2}$ | P1 |
| **Settling Time** (s) | 误差首次进入且不再离开容差带的时间 | P6, 控制理论 |
| **Steady-State Error** | 最终稳态误差 | P1, P5, P6 |
| **Energy/Action Cost** | $\sum \|a_t\|^2$ 或 $\int \|\tau\|^2 dt$ | P1, P7 |
| **Disturbance Rejection** | 受扰后恢复到容差的时间与超调量 | P1 |

**Gym-Ocean 当前指标**：
- `hold_duration` 成功率（连续 N 步在容差内）
- Episode return
- Episode length

**文献推荐的改进**：使用 RMSE 作为主指标，supplemented by settling time 和 energy cost。

### 1.4 扰动模型

| 论文 | 扰动类型 | 建模方式 |
|------|---------|---------|
| **P1** (Tuncay) | 重力随机化 (近似浮力变化) | DR: 重力 ±10% |
| **P2** (Cai) | CoB-CoM 偏移、体积随机化 | DR: 球面均匀分布 |
| **P5** (Walters) | 不可旋洋流 | 低频恒定流 + 时变分量 |
| **P6** (Andersen) | 洋流 + 模型不确定性 | 水平面恒定流、水动力参数扰动 |
| **Gym-Ocean** | JONSWAP 波谱洋流 | 多尺度随机洋流模型 |

**分析**：Gym-Ocean 的 JONSWAP 洋流模型相比文献中的简单恒定流更加真实，这是一个优势。但文献中的 domain randomization（参数随机化）我们尚未使用。

---

## 2. 当前实现问题分析

基于文献调研，当前 Gym-Ocean HoverEnv 存在以下问题：

### 2.1 初始条件过于简单

**问题**：默认 `spawn_radius=0.0`，AUV 从目标位置启动。
**后果**：在无洋流条件下，零动作策略即最优 (Pure PPO 100% 成功率仅需学会"什么都不做")。
**文献对照**：所有论文均使用 ±2m 的随机初始偏移。

### 2.2 观测空间过大且不规范

**问题**：243D 观测，包含声纳 (225D)、能量 (3D) 等与 hover 无关的信息。
**后果**：增加学习难度，信噪比低。
**文献对照**：12-17D 足够，且应使用体坐标系误差。

### 2.3 缺少标准评估指标

**问题**：仅用 `hold_duration` 成功率和 episode return。
**后果**：无法与文献结果直接比较。
**文献对照**：Position RMSE、Settling Time、Energy Cost 是标准指标。

### 2.4 欠驱动约束未被充分考虑

**问题**：NTNU AUV 是鱼雷型欠驱动载具，不能产生侧向力/垂直力。
**后果**：hover 任务的难度远高于全驱动 ROV (BlueROV2 等)，需要更宽松的性能预期。
**文献对照**：几乎所有 hover/station-keeping 论文使用全驱动 ROV，NTNU 类欠驱动 AUV 的 hover 本身就是一个有挑战性的问题。

### 2.5 PID 基线存在结构性缺陷

**问题**：Hover PID 在目标点附近仍施加 0.1 最小推力，导致持续漂移。
**后果**：PID 在无洋流条件下反而不如零动作策略。
**文献对照**：PID/MPC 基线通常在误差为零时输出零控制量。

---

## 3. 最终 Hover 场景设计方案

### 3.1 场景定义

**任务名称**：AUV Station-Keeping (Hover)

**任务目标**：控制欠驱动 AUV (NTNU) 从随机初始偏差调节到目标位置，并在持续洋流扰动下维持定点。

**物理约束**：
- 载具类型：NTNU AUV (鱼雷型，欠驱动)
- 自由度：6-DOF 动力学，3-DOF 控制输入 (thrust, rudder, elevator)
- 不可直接产生侧向力 (sway) 和垂直力 (heave)
- 必须通过航向变化产生侧移、通过俯仰变化产生升降

### 3.2 场景难度分级

参照文献设计思路，结合 NTNU 欠驱动特性：

| 难度 | 配置名 | 初始偏移 | 初始航向偏差 | 洋流 | 目标 |
|------|--------|---------|------------|------|------|
| **Level 0** | `hover_regulation` | ±5m | ±30° | 无 | 验证基本调节能力 |
| **Level 1** | `hover_calm` | ±5m | ±30° | calm | 无扰动下的 regulation + 维持 |
| **Level 2** | `hover_moderate` | ±5m | ±45° | moderate | 核心评估场景：有扰动的 station-keeping |
| **Level 3** | `hover_strong` | ±8m | ±60° | strong | 压力测试：强洋流下的鲁棒性 |

### 3.3 观测空间设计

参照 P1 (Tuncay et al.) 的误差基观测，并适配 NTNU 欠驱动特性：

**核心观测 (15D)**：

| 分量 | 维度 | 说明 | 坐标系 |
|------|------|------|--------|
| 位置误差 | 3 | $R^T_{b/n} \cdot (\eta_d - \eta)$，目标在体坐标系中的偏差 | body |
| 姿态角 | 3 | $(roll, pitch, yaw)$，归一化到 $[-1, 1]$ | body |
| 线速度 | 3 | $(u, v, w)$，体坐标系线速度 | body |
| 角速度 | 3 | $(p, q, r)$，体坐标系角速度 | body |
| 上一步动作 | 3 | $(thrust, rudder, elevator)_{t-1}$ | — |

**可选扩展 (+3D)**：
- 洋流估计 (3D)：如果 `observe_current=True`，提供海流速度

**总计**：15D (核心) 或 18D (含洋流)

> 相比当前 243D，减少 **93.8%** 的观测维度，同时包含了更有效的信息。

### 3.4 动作空间

保持当前设计（适配 NTNU 硬件约束）：

| 分量 | 范围 | 说明 |
|------|------|------|
| thrust | $[-1, 1]$ | 纵向推力 |
| rudder | $[-1, 1]$ | 方向舵（控制航向） |
| elevator | $[-1, 1]$ | 升降舵（控制俯仰/深度） |

### 3.5 奖励函数设计

综合 P1 (惩罚型) 和 P2 (奖励型) 的优点，设计混合奖励：

$$r_t = w_{pos} \cdot r_{pos} + w_{att} \cdot r_{att} + w_{vel} \cdot r_{vel} + w_{act} \cdot r_{act} + w_{smooth} \cdot r_{smooth} + r_{bonus}$$

各分量定义：

**位置奖励 (Gaussian, 正值)**：
$$r_{pos} = \exp\left(-\frac{\|\Delta \mathbf{p}\|^2}{2\sigma_p^2}\right), \quad \sigma_p = 3.0\text{m}$$

**姿态奖励 (保持水平)**：
$$r_{att} = \exp\left(-\frac{roll^2 + pitch^2}{2\sigma_{att}^2}\right), \quad \sigma_{att} = 0.3\text{rad}$$

**速度惩罚 (条件化，仅在目标附近)**：
$$r_{vel} = \begin{cases} \exp(-\frac{\|\mathbf{v}\|^2}{2\sigma_v^2}) & \text{if } \|\Delta\mathbf{p}\| < 2\sigma_p \\ 0.5 & \text{otherwise} \end{cases}$$

**动作惩罚 (轻量)**：
$$r_{act} = -\|\mathbf{a}_t\|^2$$

**平滑度惩罚 (促进可部署性)**：
$$r_{smooth} = -\|\mathbf{a}_t - \bar{\mathbf{a}}\|^2$$

其中 $\bar{\mathbf{a}}$ 为最近 N 步的动作均值。

**成功/进度奖励**：
- 进入容差范围 ($\|\Delta\mathbf{p}\| < tolerance$) 时给予持续奖励
- 连续维持 `hold_duration` 步后给予终端奖励

**推荐权重**：

| 分量 | 权重 | 说明 |
|------|------|------|
| $w_{pos}$ | 1.0 | 主导信号 |
| $w_{att}$ | 0.2 | 辅助：保持稳定姿态 |
| $w_{vel}$ | 0.3 | 近目标区域才生效 |
| $w_{act}$ | 0.01 | 极轻：不阻碍必要控制 |
| $w_{smooth}$ | 0.01 | 极轻：促进平滑 |

### 3.6 初始条件与重置策略

**核心改进**：从目标位置的随机偏移处开始，而非从目标点本身。

```yaml
task_config:
  path:
    type: hover
    spawn_center: [0, 0, -10]      # 目标位置（也是生成中心）
    spawn_radius: 5.0               # ★ 关键：5m 初始偏移
    spawn_heading_range: [-0.5, 0.5] # ★ 新增：初始航向偏差 (rad)
```

**初始化流程**：
1. 目标位置固定为 `spawn_center`
2. AUV 初始位置 = 目标位置 + 随机偏移（球面均匀，半径 ≤ `spawn_radius`）
3. AUV 初始航向 = 目标航向 + 随机偏差
4. AUV 初始速度 = 零

### 3.7 终止条件

| 条件 | 类型 | 参数 | 说明 |
|------|------|------|------|
| 连续稳定 | terminated (成功) | `hold_duration` = 200 步 | 在容差内持续 200 步 |
| 达到步数上限 | truncated (超时) | `max_steps` = 2500 | 参照文献 episode length |
| 位置误差过大 | truncated (失败) | `max_position_error` = 30m | 不可恢复的偏离 |
| 姿态失控 | truncated (失败) | roll > 60° 或 pitch > 70° | 安全约束 |
| 累计奖励过低 | truncated (失败) | `min_reward` = -3000 | 防止无效 episode |

### 3.8 评估指标体系

**主指标**（用于论文表格）：

| 指标 | 定义 | 单位 |
|------|------|------|
| Position RMSE | $\sqrt{\frac{1}{T}\sum_{t=1}^T \|\Delta\mathbf{p}_t\|^2}$ | m |
| Settling Time | 误差首次进入且持续在 $2\sigma_p$ 内的时间步 | steps |
| Steady-State Error | 最后 200 步的平均位置误差 | m |
| Success Rate | `hold_duration` 步在容差内的回合比例 | % |
| Energy Cost | $\frac{1}{T}\sum_{t=1}^T \|\mathbf{a}_t\|^2$ | — |

**辅助指标**：

| 指标 | 说明 |
|------|------|
| Episode Return | 累计奖励 |
| Episode Length | 回合步数 |
| Max Position Error | 全回合最大偏差 |
| Time in Tolerance | 在容差范围内的步数比例 |

---

## 4. 与当前实现的差异总结

| 方面 | 当前实现 | 文献推荐 | 改进方案 |
|------|---------|---------|---------|
| 初始位置 | 在目标点 (0m offset) | ±2-5m 随机偏移 | ★ `spawn_radius=5.0` |
| 初始航向 | 固定 (heading=0) | 随机 ±30-60° | ★ `spawn_heading_range` |
| 观测维度 | 243D (含声纳) | 12-17D (误差基) | ★ 精简至 15-18D |
| 观测坐标系 | 世界坐标系 | 体坐标系误差 | ★ 使用 body-frame error |
| 评估指标 | hold_duration + return | RMSE + settling time | ★ 增加标准指标 |
| 奖励函数 | 基本合理 | 需增加 smoothness | 微调：增加动作平滑惩罚 |
| 动作空间 | 3D (合理) | 6D (全驱动) | 保持（NTNU 硬件约束） |
| PID 基线 | 有最小推力 bug | 误差为零时输出零 | ★ 修复 PID |

### 4.1 改进优先级

1. **P0 (必须)**：修改初始条件，增加随机偏移和航向偏差
2. **P0 (必须)**：修复 PID 基线的最小推力问题
3. **P1 (重要)**：精简观测空间，使用体坐标系误差
4. **P1 (重要)**：增加标准评估指标 (RMSE, settling time)
5. **P2 (建议)**：奖励函数微调（增强动作平滑惩罚）
6. **P2 (建议)**：域随机化支持（动力学参数扰动）

---

## 5. 对 Residual RL 研究的影响

### 5.1 核心价值场景

使用改进后的 hover 场景，Residual RL 的核心价值在于：

1. **调节阶段** (0 → settling)：PID 提供从偏移位置回到目标的基础控制能力，RL 残差优化调节过程（减少超调、加速收敛）
2. **维持阶段** (settling → ∞)：PID 在有洋流时存在稳态误差，RL 残差学习补偿洋流扰动
3. **鲁棒性**：PID 对参数变化敏感，RL 残差提供自适应调节能力

### 5.2 欠驱动的独特性

NTNU AUV 的欠驱动特性使得 hover 任务具有独特的研究价值：

- 全驱动 ROV 的 hover 已被充分研究 (P1-P4)
- **欠驱动 AUV 的 hover 仍是开放问题**：需要在有限的控制自由度下实现 6-DOF 位置保持
- Residual RL 在欠驱动场景的价值：PID 提供粗糙的航向/俯仰调节，RL 学习精细的协调控制

### 5.3 论文角度

改进后的实验设计支持以下论文叙事：

> "We demonstrate Residual RL for station-keeping of an underactuated AUV under ocean current disturbances. Unlike prior work that focuses on fully-actuated ROVs, our approach addresses the more challenging scenario where the vehicle cannot directly generate lateral forces. We show that combining a classical PID controller with a learned residual policy achieves X% lower RMSE and Y% faster settling time compared to PID alone, while requiring Z% fewer training steps than learning from scratch."
