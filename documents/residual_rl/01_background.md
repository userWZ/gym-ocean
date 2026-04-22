---
title: 残差强化学习方法背景与文献综述
version: 2.0.0
created: 2026-03-01
updated: 2026-04-19
author: Wang Zihao
status: draft
---

# 残差强化学习方法背景与文献综述

## 一、问题背景

### 1.1 水下航行器控制的核心挑战

自主水下航行器 (AUV) 在海洋科学、资源勘探、水下基础设施检测等领域具有广泛应用。AUV 的运动控制面临以下独特挑战：

| 挑战 | 描述 | 对控制系统的影响 |
|------|------|----------------|
| **六自由度非线性动力学** | AUV 运动方程高度耦合、非线性，包含科里奥利力、水动力阻尼、浮力/重力恢复力 | 线性控制器（PID）在工作点附近有效，但在大偏差时性能退化 |
| **时变海洋环境** | 海流、涡旋、波浪等扰动随时空变化 | 固定增益控制器无法适应环境变化，需要自适应或鲁棒控制 |
| **复杂地形约束** | 海底地形起伏不平，AUV 需在安全高度内导航 | 控制器需同时处理路径跟踪和高度保持，多目标权衡 |
| **传感器限制** | 水下通信受限，GPS 不可用，依赖声纳和惯导 | 观测噪声大、局部可观测，增加控制难度 |
| **安全性要求** | 碰撞海底或障碍物导致设备损失 | 控制策略必须保证安全边际，尤其在训练/学习阶段 |

### 1.2 经典控制方法的局限性

PID + LOS（Line-of-Sight）导引律是当前 AUV 路径跟踪和地形跟踪的主流方法。其核心架构为：

```
路径规划 → LOS 导引 → 期望航向/俯仰 → PID 跟踪 → 舵角输出
```

**优势**：
- 理论成熟，参数含义明确
- 在设计工况内性能可靠
- 不依赖大量训练数据
- 实时性好，计算开销低

**局限性**：
- **增益固定**：PID 增益在调参时针对特定工况优化，当环境条件（流速、地形复杂度）变化时性能退化
- **无前馈能力**：纯反馈控制，无法提前响应即将到来的地形变化或流场扰动
- **线性假设**：建立在局部线性化基础上，对大偏差响应缓慢
- **多目标权衡困难**：同时优化路径跟踪、高度保持、能耗等多个目标时，PID 的线性叠加策略难以找到全局最优

### 1.3 纯强化学习方法的局限性

端到端的深度强化学习 (DRL) 方法试图从零学习控制策略 `u = π(s)`，直接从观测映射到控制动作。

**优势**：
- 能学到非线性、自适应的控制策略
- 天然支持多目标优化（通过奖励函数设计）
- 可利用丰富的传感器信息（声纳、流场估计等）

**局限性**：
- **样本效率低**：需要数百万步交互才能学到合理策略
- **训练不安全**：学习初期策略随机，频繁碰撞海底或失控
- **奖励工程复杂**：奖励函数设计不当导致策略不稳定或局部最优
- **可解释性差**：黑盒策略难以验证和认证，不利于实际部署
- **初始性能为零**：与 PID 的"开箱即用"相比，RL 策略在训练初期完全无用

---

## 二、残差强化学习

### 2.1 核心思想

残差强化学习 (Residual RL) 将控制策略分解为两部分：

$$u = \pi_{\text{base}}(s) + \alpha \cdot \Delta\pi_{\text{RL}}(s)$$

其中：
- $\pi_{\text{base}}(s)$：经典控制器（PID/LOS），提供可靠的基线动作
- $\Delta\pi_{\text{RL}}(s)$：神经网络策略学到的残差修正
- $\alpha \in (0, 1]$：残差幅度系数，限制 RL 的修正范围

**关键洞察**：RL agent 不再从零学习完整控制策略，而是学习"何时、如何修正经典控制器的不足"。这从根本上改变了学习问题的难度：

| 维度 | 纯 RL | 残差 RL |
|------|-------|---------|
| 初始策略性能 | 随机（零分） | 等于 PID 基线（合理分数） |
| 探索空间 | 完整动作空间 | 基线附近的小邻域 |
| 训练安全性 | 频繁碰撞 | PID 兜底，碰撞大幅减少 |
| 收敛速度 | 慢（百万步级） | 快（从合理起点出发） |
| 策略可解释性 | 黑盒 | 可分析残差的空间/时间分布 |

### 2.2 理论动机

从优化理论角度，残差 RL 等价于将优化起点从随机初始化移到 PID 解附近。设最优策略为 $\pi^*$，PID 策略为 $\pi_{\text{PID}}$：

- **纯 RL**：从 $\pi_0 \approx \mathcal{N}(0, I)$ 出发搜索 $\pi^*$
- **残差 RL**：从 $\pi_{\text{PID}}$ 出发，学习 $\Delta\pi$ 使得 $\pi_{\text{PID}} + \alpha\Delta\pi \to \pi^*$

当 $\pi_{\text{PID}}$ 已经是一个合理策略时，$\Delta\pi$ 的搜索空间远小于完整策略空间，且 $\alpha$ 的存在保证了优化过程中不会偏离基线太远。

### 2.3 安全性保证

残差幅度系数 $\alpha$ 提供了一种隐式安全机制：

- 当 $\alpha = 0$：完全使用 PID，最安全但无学习能力
- 当 $\alpha = 0.3$：RL 只能在每个动作维度上做 ±30% 的修正，PID 仍起主导作用
- 当 $\alpha = 1.0$：退化为"PID + RL"叠加，等价于用 PID 作初始化的纯 RL

即使 RL 策略完全失效（$\Delta\pi = 0$），系统仍由 PID 控制器正常运行。这是残差 RL 在安全关键系统中的核心价值。

---

## 三、文献综述

### 3.1 残差策略学习的开创性工作

| # | 论文 | 发表 | 核心贡献 |
|---|------|------|---------|
| 1 | Silver et al., *Residual Policy Learning* | arXiv 2018 | 首次提出残差策略学习框架：在预定义策略（手工策略或仿真器策略）上叠加可学习的残差。在 locomotion 和 manipulation 任务上验证了残差可以弥补基础策略与最优策略之间的差距 |
| 2 | Johannink et al., *Residual Reinforcement Learning for Robot Manipulation* | ICRA 2019 | 将残差 RL 用于真实机器人操作任务：将手工设计的抓取控制器与 RL 残差结合，在 sim-to-real 迁移中表现优于纯 RL。证明了残差框架在缩小 sim-to-real gap 方面的价值 |
| 3 | Alakuijala et al., *Residual Reinforcement Learning from Demonstrations* | CoRL 2021 | 将残差 RL 与示教学习结合：先用人类示教得到基础策略，再用 RL 学习残差修正。在 dexterous manipulation 任务上显著提升了样本效率和最终性能 |

### 3.2 PID + RL 混合控制

| # | 论文 | 发表 | 核心贡献 |
|---|------|------|---------|
| 4 | Li et al., *Data-Informed Residual RL for High-Dim Robotic Tracking* | IEEE/ASME Trans. Mech. 2025 | 在高维机器人轨迹跟踪中使用残差 RL，基线为 model-based 控制器。关键创新：用 offline 数据初始化残差策略，避免冷启动。验证了 12-DOF 机械臂上的有效性 |
| 5 | Ben Hazem et al., *Hybrid TD3+PID for 5-DOF Robotic Arm* | MDPI Automation 2025 | 将 TD3 (off-policy DRL) 与 PID 控制器结合用于工业机械臂控制。系统性对比了纯 PID、纯 RL、PID+RL 三种方案在轨迹跟踪精度、干扰抑制、能耗等指标上的表现。实验设计可直接参考 |

### 3.3 Offline RL 与 Online 微调

| # | 论文 | 发表 | 核心贡献 |
|---|------|------|---------|
| 6 | Nakamoto et al., *Cal-QL: Calibrated Offline RL Pre-Training for Efficient Online Fine-Tuning* | NeurIPS 2023 | 解决 offline-to-online RL 的关键问题：如何从 offline 数据集中预训练一个策略，使其能在少量 online 交互后快速提升。Cal-QL 通过校准 Q 值估计避免了 offline RL 常见的过度保守问题 |
| 7 | Zhou et al., *WSRL: Warm-Start RL with Offline Data* | ICLR 2025 | 提出通用的 offline 预训练 → online 微调框架。与 Cal-QL 互补：Cal-QL 侧重 Q 函数校准，WSRL 侧重策略初始化。对残差 RL 的 BC 预训练阶段有直接参考价值 |

### 3.4 AUV 领域的 RL 应用

| # | 论文 | 发表 | 核心贡献 |
|---|------|------|---------|
| 8 | Liu et al., *Offline RL for AUV Obstacle Avoidance* | Robotica 2024 | AUV 避障任务中使用 offline RL（CQL），从仿真器收集的数据中学习避障策略。验证了 offline RL 在水下场景中的可行性，但未涉及经典控制器的融合 |
| 9 | *Model-Based Offline RL for AUV Path-Following* | MDPI Drones 2025 | 在 AUV 路径跟踪任务中使用 model-based offline RL，结合学习的动力学模型进行规划。提供了 AUV 领域 offline RL 的实验设计参考 |
| 10 | Chaffre et al., *Sim-to-real Transfer for AUV Stabilisation* | 2025 | 在真实水下环境中验证了 DRL 策略的 sim-to-real 迁移。使用经典控制器辅助 RL 训练的策略值得参考，但架构与残差 RL 有本质区别 |

### 3.5 行为克隆与策略初始化

| # | 论文 | 发表 | 核心贡献 |
|---|------|------|---------|
| 11 | Rajeswaran et al., *Learning Complex Dexterous Manipulation with Deep RL and Demonstrations* | RSS 2018 | 提出 DAPG（Demo Augmented Policy Gradient）：用行为克隆预训练策略网络，再用 PPO/TRPO 微调。证明了"BC 预训练 + online RL"是一条高效路径 |
| 12 | Nair et al., *Overcoming Exploration in RL with Demonstrations* | ICRA 2018 | 系统性研究了如何将示教数据融入 RL 训练流程：replay buffer 注入、BC 预训练、辅助损失。对残差 RL 中利用 PID 数据的策略有直接指导 |

### 3.6 自适应控制融合 (Adaptive Controller Blending)

| # | 论文 | 发表 | 核心贡献 |
|---|------|------|---------|
| 13 | Han et al., *DR-MPC: Deep Residual Model Predictive Control for Real-World Social Navigation* | IEEE RA-L 2025 | 提出将 MPC 与 DRL 通过学习的融合权重 α 动态结合：`a = α·a_RL + (1-α)·a_MPC`。α 初始化偏向 MPC，逐渐学习何时让 RL 介入。在社交导航中显著优于标准残差 RL。本文将此思想迁移到水下领域 |
| 14 | HiLMa-Res, *Hierarchical Framework via Residual RL for Quadrupedal Loco-Manipulation* | arXiv 2024 | 四足机器人上使用分层残差 RL：高层轨迹规划 + 低层残差修正。验证了残差 RL 在移动操作中的多任务泛化能力 |
| 15 | RobotDancing, *Residual-Action RL for Humanoid Motion Tracking* | arXiv 2025 | 人形机器人使用残差动作 RL 跟踪复杂舞蹈动作，实现零样本 sim-to-real 迁移。证明残差 RL 在长视野任务中的鲁棒性 |

---

## 四、残差 RL 在 AUV 控制中的研究空白

### 4.1 现有工作的不足

通过文献调研，我们识别出以下研究空白：

1. **领域空白**：残差 RL 在机械臂和移动机器人领域已有成功案例，但在水下航行器控制中尚未有系统性研究
2. **安全机制**：现有 AUV RL 工作多采用 CMDP/Lagrangian 等显式安全约束，残差幅度约束作为隐式安全机制的有效性未被验证
3. **Offline-to-Online**：AUV 领域的 offline RL 工作未探索如何利用大量已有的 PID 运行数据进行预训练
4. **PID 失效场景分析**：缺乏对"PID 何时失效、RL 何时介入"的系统性分析

### 4.2 本研究的定位

本研究旨在填补以上空白，核心创新点：

1. **首次系统性研究**残差 RL 在多任务 AUV 控制中的应用（PathFollowing / Hover / TrajectoryTracking / TerrainFollowing；Docking 暂缓）
2. **残差幅度约束**作为隐式安全机制的有效性验证与理论分析
3. **PID 数据驱动**的 offline 预训练 + online 微调两阶段训练管线
4. **定量分析**残差策略的时空激活模式，揭示 RL 与 PID 的互补关系
5. **PID 失效场景设计**：构造 PID 明确失败的极端工况，展示残差修正的关键价值
6. **State-Conditioned Adaptive Blending**：受 DR-MPC (Han et al., IEEE RA-L 2025) 启发，提出学习状态条件融合权重 $g(s) \in [0,1]$，动态调节 RL 与 PID 的融合比例，超越固定 α 加法残差的局限
7. **Multi-Task Residual Transfer**：验证同一残差框架在 4 种活跃 AUV 任务上的 plug-and-play 泛化能力，只需更换基线控制器；Docking 保留为后续扩展任务

---

## 五、技术路线对比

### 5.1 与其他方法的对比

| 方法 | 架构 | 优势 | 劣势 | 适用场景 |
|------|------|------|------|---------|
| **纯 PID/LOS** | $u = \pi_{\text{PID}}(s)$ | 稳定、可靠、可解释 | 固定增益、无自适应 | 标准工况 |
| **纯 DRL (PPO/SAC)** | $u = \pi_{\text{RL}}(s)$ | 自适应、多目标优化 | 不安全、样本低效 | 仿真环境 |
| **Safe RL (CMDP)** | $\min_\pi J(\pi)$ s.t. $C(\pi) \le d$ | 显式安全约束 | 约束设计复杂、收敛慢 | 有明确安全边界时 |
| **Residual RL (加法)** | $u = \pi_{\text{PID}} + \alpha\Delta\pi_{\text{RL}}$ | 安全、高效、可解释 | 固定 α 无法自适应 | PID 可用但不够好 |
| **Adaptive Residual (本文)** | $u = g(s)\pi_{\text{RL}} + (1-g(s))\pi_{\text{PID}}$ | 自适应融合、多任务泛化 | 需要学习 gating | 多变环境、多任务 |
| **自适应 PID** | $u = \pi_{\text{PID}}(s; K(s))$ | 参数自适应 | 仅调增益、无结构变化 | 参数缓慢变化时 |

### 5.2 残差 RL 的独特价值

```
                    性能
                    ▲
                    │          ★ 残差 RL
                    │        ╱
                    │       ╱    ● 纯 RL (收敛后)
                    │      ╱
                    │─ ─ ─●─ ─ ─ ─ ─ ─ ─ PID 基线
                    │    ╱
                    │   ╱   ● 纯 RL (训练中)
                    │──╱──────────────────────▶ 训练安全性
                    低                         高
```

残差 RL 在**性能-安全性 Pareto 前沿**上占据纯 RL 和纯 PID 之间的有利位置：
- 性能上限可以超过 PID（通过学习非线性修正）
- 训练安全性远高于纯 RL（PID 兜底效应）
- 收敛速度快于纯 RL（从 PID 起点出发）
