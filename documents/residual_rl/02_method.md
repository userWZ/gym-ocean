---
title: 残差强化学习方法详解
version: 2.0.0
created: 2026-03-01
updated: 2026-04-19
author: Wang Zihao
status: draft
---

# 残差强化学习方法详解

## 一、方法概述

### 1.1 问题建模

AUV 多任务控制（PathFollowing / Hover / TrajectoryTracking / TerrainFollowing）建模为标准马尔可夫决策过程 (MDP) $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$。Docking 配置与适配器暂时保留，但不进入当前论文主实验：

- **状态空间** $\mathcal{S}$：包含载具状态（位置、姿态、速度）、导航信息（航向/俯仰误差）、环境感知（声纳、海流）、任务状态（地形净空误差）
- **动作空间** $\mathcal{A}$：舵面控制指令 $[rudder, elevator] \in [-1, 1]^2$（auto 推力模式）或 $[thrust, rudder, elevator] \in [0,1] \times [-1,1]^2$（manual 模式）
- **状态转移** $P$：由 6-DOF 非线性动力学、海流模型、地形交互决定
- **奖励函数** $R$：路径跟踪 + 高度保持 + 控制质量 + 安全约束的加权组合
- **折扣因子** $\gamma = 0.99$

### 1.2 残差策略分解

标准 RL 目标是直接学习策略 $\pi_\theta(a|s)$ 最大化累积回报。残差 RL 将策略分解为：

$$a_t = \text{clip}\Big(\pi_{\text{base}}(s_t) + \alpha \cdot (\mathbf{a}_{\text{high}} - \mathbf{a}_{\text{low}}) \odot \Delta\pi_\theta(s_t),\; \mathbf{a}_{\text{low}},\; \mathbf{a}_{\text{high}}\Big)$$

其中：
- $\pi_{\text{base}}(s_t)$：LOS+PID 控制器输出，在环境动作空间范围内
- $\Delta\pi_\theta(s_t) \in [-1, 1]^{|\mathcal{A}|}$：RL 策略网络输出的归一化残差
- $\alpha$：残差幅度系数（residual scale），控制 RL 修正的最大范围
- $\mathbf{a}_{\text{high}}, \mathbf{a}_{\text{low}}$：动作空间上下界
- $\odot$：逐元素乘法
- $\text{clip}$：裁剪到合法动作范围

**RL agent 只学习残差 $\Delta\pi_\theta$**，而非完整动作。

---

## 二、系统架构

### 2.1 整体数据流

```
 RL Agent (PPO/SAC)                    ResidualRLWrapper
      │                     ┌─────────────────────────────────────────┐
      │ Δu ∈ [-1,1]^d      │                                         │
      ▼                     │  ┌──────────────┐                       │
  ┌────────┐               │  │  Baseline     │  u_base              │
  │Residual│───────────────►│  │  Controller   ├────────┐             │
  │ Action │               │  │  (LOS+PID)    │        │             │
  └────────┘               │  └──────┬────────┘   ┌────▼────┐        │
                            │         │            │ Action  │ u_final│   ┌───────────┐
                            │         │            │ Combiner├───────►│──►│BaseAUVEnv │
                            │         │ obs        │ clip()  │        │   │ (6-DOF)   │
      ┌────────┐           │         ▼            └─────────┘        │   └─────┬─────┘
      │Augmented│◄──────────│  ┌────────────┐                         │         │
      │  Obs    │           │  │  Obs Space  │◄── env.obs + u_base    │         │
      └────────┘           │  │  Augmentor  │                         │    obs, r, done
                            │  └────────────┘                         │
                            └─────────────────────────────────────────┘
```

### 2.2 关键组件

#### 2.2.1 基线控制器 (Baseline Controller)

基线控制器通过统一的 `BaselineController` 接口封装，当前论文主线使用四类：

**PIDBaselineController** — 用于 PathFollowing 任务：
- 内部使用 `PIDController`（来自 `algorithms/baseline/classical/path_following/pid.py`）
- 通过环境的 `path_follower` 获取航向/俯仰/速度误差
- 输出：`[thrust, rudder, elevator]`（manual 模式）或 `[rudder, elevator]`（auto 模式）

**LOSPIDBaselineController** — 用于 TerrainFollowing 任务：
- 内部使用 `PIDController`（来自 `algorithms/baseline/classical/terrain_following/pid.py`）
- LOS 导引律计算期望航向，高度控制器计算期望俯仰，PID 跟踪两者
- 从环境中提取：载具位置/速度/姿态、离底高度、路径对象、路径进度
- 通过 `_QPMIPathAdapter` 桥接 QPMI 路径接口（`path(u)` / `calculate_gradient(u)`）与 LOSPIDController 期望的接口（`path.evaluate(u)` / `path.get_tangent(u)`）
- 输出顺序统一为 `[rudder, elevator]`（auto 模式）

**HoverPIDBaselineController** — 用于 Hover 任务：
- 内部使用 `PIDController`（来自 `algorithms/baseline/classical/hover/pid.py`）
- 位置 PID 控制水平距离 → thrust，航向 PID → rudder，深度 PID → elevator
- 输出：`[thrust, rudder, elevator]`（manual 模式）或 `[rudder, elevator]`（auto 模式）

**HoverLQRBaselineController** — 用于 Hover 任务（替代方案）：
- 内部使用 `LQRController`（来自 `algorithms/baseline/classical/hover/lqr.py`）
- 基于离散时间 Riccati 方程的最优反馈增益
- 8 维简化状态 → 3 维控制输出

**TrajectoryTrackingBaselineController** — 用于 TrajectoryTracking 任务：
- PD 控制器，从轨迹上提取当前参考点
- 计算航向/俯仰误差并施加比例-微分控制
- 自动处理轨迹时间参数化和航点跟踪

**DockingPIDBaselineController** — 用于后续 Docking 扩展（当前暂缓）：
- 两阶段策略：接近阶段（巡航速度对准）+ 精确阶段（减速精确对齐）
- PID 控制航向和深度，距离依赖的推力调节
- 在对接站附近自动减速

#### 2.2.2 ResidualRLWrapper

`ResidualRLWrapper` 继承 `gymnasium.Wrapper`，核心职责：

1. **动作空间重定义**：RL agent 的动作空间为 $[-1, 1]^d$（与原环境维度相同），语义变为"归一化残差"
2. **动作组合**：`u_final = clip(u_base + α × action_range × Δu, lo, hi)`
3. **观测增强**：可选地将基线动作 $u_{\text{base}}$ 拼接到观测向量中
4. **残差正则化**：可选地对残差施加 L2 惩罚 $r \leftarrow r - \lambda \|\Delta u\|_2$
5. **Episode 级统计**：记录残差范数均值/最大值/激活比例，用于分析和可视化

#### 2.2.3 观测空间增强

原始观测由环境提供，包含 243 维（TerrainFollowing 默认配置）：

| 组件 | 维度 | 描述 |
|------|------|------|
| 载具状态 | 9 | 归一化的位置/姿态/速度 |
| 海流速度 | 3 | 当前流速（如果启用） |
| 航向/俯仰误差 | 2 | 归一化的 LOS 导引误差 |
| 声纳观测 | ~225 | 15×15 的障碍物接近度矩阵 |
| 能量状态 | 3 | 能耗/功率/剩余能量 |
| 地形净空误差 | 1 | $(clearance - target) / 10$ |

增强后附加基线动作（2D 或 3D），总观测维度为 245（auto 模式）或 246（manual 模式）。

增强的意义：让 RL agent 知道"基线打算做什么"，从而学习更有针对性的修正。

---

## 三、训练管线

### 3.1 三阶段训练流程

```
Stage I:                  Stage II:              Stage III:
PID 数据收集              BC 预训练               Online 残差 RL 训练
─────────────            ──────────              ────────────────────
                                                 
PID Controller           BC Trainer              PPO/SAC + ResidualWrapper
    │                        │                       │
    ▼                        ▼                       ▼
┌─────────┐            ┌──────────┐            ┌──────────────┐
│ 运行 PID │            │ 训练策略  │            │ 环境交互训练  │
│ N回合    │───(s,a)──►│ 输出零   │──weights──►│ 从 BC 起点   │
│ 收集数据 │            │ 残差     │            │ 继续学习     │
└─────────┘            └──────────┘            └──────────────┘
                                                       │
                                                       ▼
                                                  评估 & 对比
```

### 3.2 Stage I: Offline 数据收集

使用 PID/LOS 控制器运行环境，收集转移数据集 $\mathcal{D} = \{(s_t, a_t^{\text{PID}}, r_t, s_{t+1}, d_t)\}$。

**关键参数**：
- 500 episodes × ~2000 步/episode = ~1M 转移对
- 覆盖 stage1_basic 到 stage3_rocky 不同难度
- 保存为压缩 `.npz` 格式（约 100 MB）

**数据用途**：
1. BC 预训练的输入（训练残差策略输出零）
2. PID 基线性能评估
3. 分析 PID 在不同场景下的表现（识别失效模式）

### 3.3 Stage II: 行为克隆预训练

核心洞察：PID 数据中"正确的残差"是零（因为数据本身就是 PID 控制的结果）。

BC 训练目标：
$$\min_\theta \mathbb{E}_{s \sim \mathcal{D}} \left[\|\Delta\pi_\theta(s) - \mathbf{0}\|^2\right]$$

这给了策略网络一个**安全的初始化**：在所有 PID 观测状态下输出接近零的残差，即"不干预"。

BC 预训练的实现（`pretrain_bc.py`）：
- 使用 PyTorch 手写，无需外部 BC 库
- MLP 策略网络：`[obs_dim] → [256] → [256] → [act_dim] → tanh`
- 训练后将权重注入 SB3 PPO 策略网络（`init_sb3_model` 方法）
- 典型配置：100 epochs，batch_size=256，lr=1e-3

### 3.4 Stage III: Online 残差 RL 训练

使用 PPO（或 SAC）在 `ResidualRLWrapper` 上进行在线训练。

**PPO 超参数（默认配置）**：

| 参数 | 值 | 说明 |
|------|-----|------|
| `learning_rate` | 3e-4 | Adam 优化器学习率 |
| `n_steps` | 2048 | 每次 rollout 的步数 |
| `batch_size` | 64 | PPO mini-batch 大小 |
| `n_epochs` | 10 | 每次更新的 epoch 数 |
| `gamma` | 0.99 | 折扣因子 |
| `gae_lambda` | 0.95 | GAE 参数 |
| `clip_range` | 0.2 | PPO 裁剪范围 |
| `ent_coef` | 0.01 | 熵正则系数 |
| `net_arch` | [256, 256] | 策略/值网络结构 |

**课程学习策略**：

复用环境已有的 5 阶段课程配置，每阶段训练 500K 步，使用上一阶段的最优模型作为下一阶段的初始化：

```
stage1_basic (平坦/无流) → stage2_slope (斜坡) → stage3_rocky (复杂地形)
    → stage4_complex (密集地形) → stage5_full (复杂 + 海流)
```

---

## 四、残差幅度系数 α 的分析

### 4.1 α 对系统行为的影响

$\alpha$ 是本方法最核心的超参数，它控制了 safety-performance trade-off：

| α 值 | 最大动作偏移 | 行为特征 | 适用场景 |
|------|------------|---------|---------|
| 0.0 | 0% | 纯 PID，无 RL | 基线测试 |
| 0.1 | ±10% | 微调模式，RL 做极小修正 | 高安全要求、PID 基本够用 |
| 0.2 | ±20% | 保守模式 | 中等安全要求 |
| **0.3** | **±30%** | **标准模式（默认推荐）** | **通用平衡点** |
| 0.5 | ±50% | 激进模式，RL 有较大修正空间 | PID 明显不足时 |
| 1.0 | ±100% | 等价于 PID + 全范围 RL | 消融对比 |

### 4.2 理论分析

设 PID 在某状态 $s$ 的动作为 $a_{\text{PID}}$，最优动作为 $a^*$。残差 RL 能达到的最优动作为：

$$a_{\text{res}}^* = \text{clip}(a_{\text{PID}} + \alpha \cdot \text{range} \cdot \Delta a^*, \; a_{\text{low}}, \; a_{\text{high}})$$

当 $\|a^* - a_{\text{PID}}\| \leq \alpha \cdot \text{range}$ 时，残差 RL 能完美逼近最优动作。否则，存在一个由 $\alpha$ 决定的逼近误差上界。

这意味着：
- **α 过小**：RL 无法修正 PID 在困难场景中的大偏差（欠修正）
- **α 过大**：RL 可能学到忽略 PID 的策略，退化为纯 RL（失去安全保证）
- **最优 α**：取决于 PID 与最优策略之间的"gap"大小

### 4.3 实验验证计划

通过 E2 消融实验（α = 0.1, 0.2, 0.3, 0.5, 1.0）绘制 Pareto 前沿，量化 safety-performance trade-off。

---

## 五、可选扩展：残差正则化

### 5.1 L2 残差惩罚

在奖励中添加残差范数惩罚项：

$$r_t' = r_t - \lambda_{\text{reg}} \|\Delta\pi_\theta(s_t)\|_2$$

鼓励策略在不必要时保持沉默（输出零残差），减少对 PID 基线的干扰。

- $\lambda_{\text{reg}} = 0$：默认设置，无正则化
- $\lambda_{\text{reg}} = 0.01$：轻度正则化，用于保守配置
- 正则化作为消融维度，不作为默认设置

### 5.2 与 SafeRLWrapper 的兼容性

`ResidualRLWrapper` 可以与 `SafeRLWrapper` 叠加使用：

```python
base_env = TerrainFollowingEnv(env_config=config)
residual_env = ResidualRLWrapper(base_env, baseline=los_pid, residual_scale=0.3)
safe_env = SafeRLWrapper(residual_env, cost_limit=25.0)  # 可选
```

`SafeRLWrapper` 在最外层看到的是组合后的动作效果，cost 计算不受 wrapper 叠加顺序影响。这提供了双重安全机制：残差约束（隐式）+ 约束 RL（显式）。

---

## 六、自适应融合模式（核心创新）

### 6.1 State-Conditioned Adaptive Blending

受 DR-MPC (Han et al., IEEE RA-L 2025) 启发，我们提出超越固定 α 加法残差的自适应融合机制。当前实现将 gate 作为策略动作的一部分输出，避免未训练 wrapper 内部网络造成的伪 gate 统计：

$$\tilde{a}_t = [u_{\text{RL},t}, z_t],\quad g_t=\sigma(k z_t + \beta),\quad a_t = g_t \cdot u_{\text{RL},t} + (1 - g_t) \cdot \pi_{\text{base}}(s_t)$$

- $z_t \in [-1,1]$：策略网络输出的 `gate_raw`
- $k$：gate slope，默认 `10.0`
- $\beta$：初始化偏置，默认 `-2.0`，使 `gate_raw=0` 时偏向基线控制器
- $\sigma$：Sigmoid 激活函数

### 6.2 与标准残差 RL 的关键区别

| 维度 | 标准残差 RL | Adaptive Blending (本文) |
|------|-----------|------------------------|
| 融合公式 | $u = u_{\text{PID}} + \alpha \cdot \Delta u$ | $u = g(s) \cdot u_{\text{RL}} + (1-g(s)) \cdot u_{\text{PID}}$ |
| α / g 来源 | 固定超参数 | 策略输出的状态条件 gate |
| 初始行为 | PID + 小扰动 | `gate_raw≈0` 时偏向 PID |
| 自适应性 | 无（同一 α 应用于所有状态） | 按状态动态调节（困难区域 g↑，简单区域 g↓） |
| RL 策略语义 | 输出残差修正 | 输出完整动作 |

### 6.3 与 DR-MPC 的差异

| 维度 | DR-MPC | 本文 |
|------|--------|------|
| 领域 | 地面社交导航（2D） | 水下 AUV（6-DOF，3D） |
| 任务数量 | 1 个 | **4 个** |
| 基线控制器 | MPC | **PID + MPC + LQR**（多种） |
| 融合方式 | 离散候选 + categorical 选择 | **连续** gating |
| 预训练 | 无 | **BC warm-start + Demo-Aug** |

### 6.4 GatingNetwork 实现

门控通过 `AdaptiveResidualRLWrapper` 集成到 SB3 训练流程中：

- `AdaptiveResidualRLWrapper`：将 action space 扩展为原环境动作 + 1 个 `gate_raw`，在 `step()` 中执行融合逻辑
- `GatingNetwork` / `AdaptiveResidualExtractor`：保留为解释性分析与后续特征提取器消融模块，不再作为默认 AR-PPO gate 来源
- 评估脚本记录 `gate_raw`、`gate_value`、`rl_action`、`baseline_action`、`combined_action` 和 `residual_norm`
