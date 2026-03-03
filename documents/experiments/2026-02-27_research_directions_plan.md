---
title: Gym-Ocean 研究方向规划与执行计划
version: 1.2.0
created: 2026-02-27
updated: 2026-02-28
author: Wang Zihao
status: draft
---

# Gym-Ocean 研究方向规划与执行计划

## 一、当前研究状态

### 1.1 在研论文

| 论文 | 主题 | 状态 | 核心创新 | 目标期刊 |
|------|------|------|---------|---------|
| **论文 A** | Safe RL 地形跟踪 | 实验阶段 | CMDP 建模 + CACRL 双维度课程 | Ocean Engineering |
| **论文 B** | PINN-DRL 涡流导航 | 实验阶段 | 在线自适应 PINN + 仿生涡度感知 | Ocean Engineering |

### 1.2 平台能力

Gym-Ocean 平台已具备：
- 7 种任务环境（PathFollowing, Hover, TrajectoryTracking, Docking, DataCollection, TerrainFollowing, TidalNav）
- 3 种载具模型（NTNU 轻量 / Remus100 高保真 / TTAUV 重型）
- 多尺度海洋环境（平均流 + 涡旋场 + 湍流, JONSWAP 波谱）
- GEBCO 真实海底地形
- Safe RL 框架（SafeRLWrapper + ConstraintEvaluator）
- PINN 集成（FlowFieldPINN + PINNObservationWrapper）
- 课程学习框架（5 阶段地形跟踪课程）

### 1.3 竞争格局

| 竞品 | 发表 | 核心能力 | Gym-Ocean 差异化 |
|------|------|---------|-----------------|
| MarineGym | IROS 2025 | GPU 加速 250K fps | 更多任务(7 vs 3)、真实地形、Safe RL、PINN |
| Ocean Diviner | arXiv 2025 | Diffusion + RL AUV 控制 | 无安全约束、单任务、无流场感知 |
| Sim2Swim | arXiv 2025 | 3 分钟训练零样本 Sim-to-Real | 依赖 GPU 集群(2048 并行) |
| OceanChat | 2025 | LLM 任务规划 | 底层用 MPC/PID，非 RL |

---

## 二、候选研究方向总览

基于 2024-2026 最新文献调研，排除需要 LLM 资源的方向，筛选出以下候选方向。按"可直接启动"和"需要积累后启动"分两批。

### 2.1 第一批：近期可启动（与论文 A/B 并行）

#### 方向 ①：残差策略学习 + Offline 预训练

**一句话**: 不让 RL 从零学控制，而是在 PID 基线上学残差修正，再用 Offline 预训练加速。

**动机**: 工程师信任 PID，不信任黑箱 RL。残差 RL 输出 `u = PID(s) + Δu_RL(s)`，即使 RL 失效 PID 仍兜底。

**方法**:
- 实现 PID/LOS 基线控制器（terrain following + path following）
- RL 只学残差修正量 Δu，幅度限制在 ±30% 基线动作
- 用 PID 控制器数据做 Offline 预训练残差策略
- Online 阶段微调残差策略

**实验设计**:

| 实验 | 对比 | 核心指标 |
|------|------|---------|
| E1 | PID vs 纯 RL vs 残差 RL | 性能 + 安全性 |
| E2 | 残差幅度消融 (10%/20%/30%/50%) | 性能 vs 安全 trade-off |
| E3 | PID 失效场景（复杂地形/强洋流） | RL 修正的价值 |
| E4 | 训练碰撞次数对比 | 训练安全性 |
| E5 | Offline 预训练 + Online 微调 vs 纯 Online | 数据效率 |

**预期工期**: 2-3 周
**目标期刊**: Ocean Engineering / J. Marine Science and Engineering
**附加价值**: PID 基线数据可直接复用于论文 A 的传统方法对比实验

**主要参考文献**:

| # | 论文 | 发表 | 核心贡献 |
|---|------|------|---------|
| 1 | Johannink et al., *Residual Reinforcement Learning for Robot Control* | **ICRA 2019** | 残差 RL 开山之作，提出 π(s)=π_base(s)+Δπ_RL(s) 分解范式 |
| 2 | Silver et al., *Residual Policy Learning* | **arXiv 2018** | 残差策略学习理论分析，证明在基线策略上学残差的收敛性 |
| 3 | Li et al., *Data-Informed Residual RL for High-Dimensional Robotic Tracking Control* | **IEEE/ASME Trans. Mechatronics 2025** | 将高维机器人解耦为低维子系统 + 并行残差架构，含稳定性理论分析 |
| 4 | Ben Hazem et al., *A Hybrid RL Framework Combining TD3 and PID Control for 5-DOF Robotic Arm* | **MDPI Automation 2025** | PID 基线 + TD3 残差修正，抗内外扰动实验 |
| 5 | Nakamoto et al., *Cal-QL: Calibrated Offline RL Pre-Training for Efficient Online Fine-Tuning* | **NeurIPS 2023** | Offline 预训练→Online 微调范式，解决保守值函数导致的"遗忘"问题 |
| 6 | Zhou et al., *Efficient Online RL Fine-Tuning Need Not Retain Offline Data (WSRL)* | **ICLR 2025** | 提出 warmup 阶段替代 offline 数据保留，简化 offline→online 流程 |
| 7 | Liu et al., *Offline RL for Underactuated AUV Obstacle Avoidance* | **Robotica 2024** | **AUV 领域 Offline RL 基线**，本文需在此基础上展示残差架构的优势 |
| 8 | *Model-Based Offline RL for AUV Path-Following Under Unknown Ocean Currents* | **MDPI Drones 2025** | 有限数据下的 Model-Based Offline RL + AUV 路径跟踪 |
| 9 | Chaffre et al., *Sim-to-real Transfer of Adaptive Control Parameters for AUV Stabilisation* | **2025** | 深度 RL + 经典模型融合实现 AUV 稳定控制的 sim-to-real 迁移 |

---

#### 方向 ②：Test-Time Training (TTT) 部署自适应

**一句话**: 策略在部署时通过自监督任务自动适应当前未知海洋环境，无需重新训练。

**动机**: AUV 训练环境（仿真）与部署环境（真实海洋）总存在差距。传统域随机化只能"猜测"可能的变化，TTT 让模型在遇到新环境时**自动适应**。

**方法**:
- 训练阶段：PPO 策略 + 自监督辅助任务（流速预测 / 下一步状态预测）联合训练
- 部署阶段：冻结策略主体，TTT Layer 根据自监督损失在线更新（每步 1-5 次梯度）
- 自监督信号来自 DVL 实测流速，无需额外标签

**辅助任务设计**:

| 辅助任务 | 输入 | 预测目标 | 物理意义 |
|---------|------|---------|---------|
| 流速预测 | s_t, a_t | v_current,t+1 | 预测洋流变化 |
| 动力学一致性 | s_t, a_t | s_t+1 | 适应模型误差 |
| 声纳重建 | 部分声纳 | 完整声纳 | 理解地形结构 |

**实验设计**:

| 实验 | 设置 | 核心指标 |
|------|------|---------|
| E1 | Train: calm → Test: eddy_rich | 零样本 vs TTT 适应后性能 |
| E2 | Train: flat → Test: rocky | 地形变化适应 |
| E3 | Train: NTNU → Test: Remus100 | 模拟 sim-to-real |
| E4 | PPO vs DR vs MAML vs TTT | 全面对比 |
| E5 | 辅助任务消融 | 哪个辅助任务最有效 |
| E6 | TTT 更新步数 (1/3/5/10) | 适应速度 vs 计算开销 |

**预期工期**: 3-4 周
**目标期刊**: IEEE RA-L / ICRA
**文献空白**: TTT 在整个机器人领域极少应用，水下领域完全空白

**主要参考文献**:

| # | 论文 | 发表 | 核心贡献 |
|---|------|------|---------|
| 1 | Sun et al., *Test-Time Training with Self-Supervision for Generalization under Distribution Shifts* | **ICML 2020** | TTT 开山之作，提出测试时通过自监督辅助任务更新模型参数以适应分布偏移 |
| 2 | Zhu et al., *TTT-Parkour: Rapid Test-Time Training for Perceptive Robot Parkour* | **arXiv 2026** | TTT 在机器人运动中的首次大规模应用；real→sim→real 框架，<10min 适应新地形 |
| 3 | *TT-VLA: On-the-Fly VLA Adaptation via Test-Time Reinforcement Learning* | **arXiv 2025** | 测试时 RL 微调 VLA 模型，密集奖励信号驱动在线适应 |
| 4 | Bagatella et al., *Test-time Offline RL on Goal-related Experience (GC-TTT)* | **ICML 2025** | 离线 RL + TTT：测试时从 offline 数据中筛选相关经验做少步微调 |
| 5 | Hansen et al., *Self-Supervised Policy Adaptation during Deployment* | **ICLR 2021** | 部署时自监督适应的先驱工作，旋转预测 + 逆动力学预测辅助任务 |
| 6 | Finn et al., *Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks (MAML)* | **ICML 2017** | Meta-RL 经典方法，本文的核心对比基线（MAML vs TTT） |
| 7 | Duan et al., *RL²: Fast RL via Slow RL* | **arXiv 2016** | 基于记忆的 meta-RL，另一重要对比基线 |
| 8 | *Sim-to-real Transfer of Adaptive Control for AUV Stabilisation under Current Disturbance* | **2025** | AUV 领域 sim-to-real 自适应基线，域随机化 + 生物启发经验回放 |

---

#### 方向 ③：分布式风险敏感 RL (CVaR-PPO)

**一句话**: 不是约束"平均碰撞率"(Safe RL)，而是优化"最差 10% 情况也要好"(CVaR)。

**动机**: 论文 A 的 Safe RL 优化的是 E[cost] ≤ d（平均约束），但 AUV 真正致命的是**少数极端坏情况**。CVaR 直接优化回报分布的尾部，更符合安全的本质。

**与论文 A 的关系**: 互补而非竞争。Safe RL (CMDP) 是约束方法，CVaR 是目标方法，两者可以结合。

**方法**:
- Distributional Critic: 学习回报的完整分布（32 个分位数），而非标量期望值
- CVaR 策略优化: 策略梯度基于分布尾部（最差 α%）计算
- 单参数风险调节: α 从 0.05（极保守）到 1.0（风险中性），画出完整的风险-性能 Pareto 前沿

**关键可视化（论文核心图）**:

```
性能(平均奖励) ↑
    │         ★ α=1.0 (PPO, 风险中性)
    │        /
    │       / ★ α=0.3
    │      /
    │     / ★ α=0.1 (CVaR, 保守)
    │    /
    │   ★ α=0.05 (极度保守)
    └──────────────────────► 安全性(最差10%情况)
```

**实验设计**:

| 实验 | 对比 | 核心指标 |
|------|------|---------|
| E1 | CVaR-PPO vs PPO vs PPO-Lagrangian | 三种安全范式 |
| E2 | α = 0.05/0.1/0.2/0.5/1.0 | 风险-性能 Pareto 前沿 |
| E3 | 尾部事件分析 | 最差 5% episode 的碰撞率 |
| E4 | 极端环境鲁棒性 | Train moderate → Test extreme |
| E5 | CVaR + CMDP 结合 | 双重安全保障 |

**预期工期**: 3-4 周
**目标期刊**: Ocean Engineering / IEEE JOE
**理论深度**: 高（谱风险度量理论）

**主要参考文献**:

| # | 论文 | 发表 | 核心贡献 |
|---|------|------|---------|
| 1 | Bellemare et al., *A Distributional Perspective on Reinforcement Learning* | **ICML 2017** | 分布式 RL 开山之作 (C51)，学习完整回报分布而非期望值 |
| 2 | Dabney et al., *Distributional RL with Quantile Regression (QR-DQN)* | **AAAI 2018** | 分位数回归方法，无需参数化分布假设，直接学习分位数函数 |
| 3 | Moghimi & Ku, *Beyond CVaR: Leveraging Static Spectral Risk Measures for Enhanced Decision-Making in Distributional RL* | **ICML 2025** | 超越 CVaR 的谱风险度量，提供收敛保证，避免过度保守 |
| 4 | Keramati et al., *Being Optimistic to Be Conservative: Quickly Learning a CVaR Policy* | **AAAI 2020** | CVaR 约束下的安全 RL，乐观分布式 Bellman 算子 |
| 5 | Noorani & Mavridis, *Risk-Sensitive RL With Exponential Criteria* | **IEEE Trans. Cybernetics 2025** | 指数准则风险敏感 RL，对模型参数扰动鲁棒，提升样本效率 |
| 6 | Lin et al., *Robust USV Navigation with Distributional RL* | **IROS 2023** | 分布式 RL 应用于**水面无人船**导航，自适应风险调节，本文最直接的竞品/基线 |
| 7 | Chow et al., *Risk-Constrained RL with Percentile Risk Criteria* | **JMLR 2018 (vol 18)** | CVaR 约束 MDP 理论基础，提供 CVaR 策略优化的理论框架 |
| 8 | Tang et al., *Worst Cases Policy Gradients* | **CoRL 2019** | CVaR 策略梯度方法，直接优化尾部风险 |

---

### 2.2 第二批：中期启动（论文 A/B 完成后）

#### 方向 ④：流场拓扑感知导航 (Persistent Homology)

**一句话**: 用拓扑数据分析提取流场的"骨架结构"（涡旋数量、连接关系），作为 RL 的不变量特征，实现对涡旋平移/旋转的天然泛化。

**动机**: 传统方法将洋流描述为 (u,v,w) 速度向量，但涡旋平移后向量全变，策略失效。拓扑不变量（Betti 数、persistence diagram）对平移/旋转不变，天然支持泛化。

**方法**:
1. 从 DVL/声纳估计局部流场（AUV 周围网格）
2. 计算涡度场 ω = ∇×v
3. 对涡度场做 Persistent Homology（giotto-tda 库）
4. H0 = 涡旋中心数量，H1 = 涡旋环流结构
5. 通过 PersLay 映射为固定维度特征向量 z_topo
6. 拼接到 RL 观测空间: obs = [s_vehicle, s_sonar, z_topo]

**实验设计**:

| 实验 | 对比 | 核心指标 |
|------|------|---------|
| E1 | PPO(原始流速) vs PPO(拓扑特征) vs PPO(PINN特征) | 三方对比 |
| E2 | 训练 4 涡旋 → 测试 8/16 涡旋 | **零样本泛化**（关键实验） |
| E3 | 涡旋位置随机化测试 | 平移不变性验证 |
| E4 | 能耗对比 | 拓扑感知是否帮助利用洋流 |
| E5 | 拓扑特征维度消融 (8D/16D/32D) | 信息量分析 |

**预期工期**: 4-5 周
**目标期刊**: Ocean Engineering / IEEE JOE
**数学深度**: 极高（代数拓扑 + 强化学习交叉）

**主要参考文献**:

| # | 论文 | 发表 | 核心贡献 |
|---|------|------|---------|
| 1 | Edelsbrunner & Harer, *Computational Topology: An Introduction* | **Book, 2010** | Persistent Homology 经典教材，理论基础 |
| 2 | *Topological Flow Data Analysis for Transient Flow Patterns: A Graph-based Approach* | **arXiv 2025** | 最新：拓扑方法分析瞬态流场模式，流线→平面树→离散动力系统 |
| 3 | *Topological Analysis of Ensembles of Hydrodynamic Turbulent Flows* | **2022** | 用 persistence diagram + L2-Wasserstein 度量比较湍流场，优于传统方法 |
| 4 | *A Cyclic Perspective on Transient Gust Encounters through Persistent Homology* | **J. Fluid Mechanics** | Persistent Homology 分析阵风遭遇的周期性拓扑变化 |
| 5 | Carrière et al., *PersLay: A Neural Network Layer for Persistence Diagrams* | **AISTATS 2020** | 将 persistence diagram 映射为固定维度向量的可微层，可直接接入神经网络 |
| 6 | Tauzin et al., *giotto-tda: A Topological Data Analysis Toolkit for ML and Data Exploration* | **JMLR 2021** | Python TDA 工具库，本方向的核心计算工具 |
| 7 | Topology ToolKit (TTK), *Clustering Kelvin-Helmholtz Instabilities* | **开源工具** | TDA 聚类涡流不稳定性的实际演示，展示涡旋拓扑特征提取流程 |

---

#### 方向 ⑤：无监督技能发现 + 层级组合

**一句话**: 让 AUV 在无任务奖励的环境中自动发现运动原语（直行、转弯、下潜等），然后用高层策略组合这些技能完成任意任务。

**动机**: 7 种任务共享底层运动能力。与其每个任务单独训练，不如先发现通用技能，再组合。

**方法**:
- Phase 1（无监督）: CIC (Contrastive Intrinsic Control) 在空白环境中发现 K=8~16 个技能
- Phase 2（分析）: 可视化技能轨迹，验证是否涌现出有意义的运动原语
- Phase 3（组合）: 冻结底层技能，训练高层 PPO 选择技能序列完成下游任务

**平台独特优势**: 7 种任务作为技能质量的评估基准——发现的技能能否零样本组合完成全部任务？

**实验设计**:

| 实验 | 方法 |
|------|------|
| E1 | 技能发现 + 3D 轨迹可视化 |
| E2 | 下游任务: 端到端 PPO vs 技能组合 PPO | 
| E3 | 跨任务泛化: PathFollowing 技能 → TerrainFollowing |
| E4 | 技能数量消融 (4/8/16/32) |
| E5 | 洋流环境中的涌现行为分析（是否发现"顺流""逆流锚定"策略） |

**预期工期**: 4-5 周
**目标期刊**: ICRA / CoRL / IEEE RA-L

**主要参考文献**:

| # | 论文 | 发表 | 核心贡献 |
|---|------|------|---------|
| 1 | Laskin et al., *CIC: Contrastive Intrinsic Control for Unsupervised Skill Discovery* | **NeurIPS 2022** | 本方向核心方法；对比学习 + 状态熵最大化发现技能，URLB 基准 SOTA |
| 2 | Eysenbach et al., *Diversity Is All You Need (DIAYN)* | **ICLR 2019** | 无监督技能发现开山之作，最大化状态-技能互信息；对比基线 |
| 3 | Laskin et al., *URLB: Unsupervised RL Benchmark* | **NeurIPS 2021 Datasets & Benchmarks** | 统一评估无监督 RL 方法的基准，预训练→下游微调范式 |
| 4 | Nachum et al., *Data-Efficient Hierarchical RL (HIRO)* | **NeurIPS 2018** | 层次化 RL 框架，高层设定子目标 + 低层执行；本方向 Phase 3 参考 |
| 5 | Sharma et al., *Dynamics-Aware Unsupervised Discovery of Skills (DADS)* | **ICLR 2020** | 动力学感知的技能发现，学习可预测的技能原语，支持 model-based 规划 |
| 6 | Liu & Abbeel, *Behavior From the Void: Unsupervised Active Pre-Training* | **NeurIPS 2021** | 无监督主动预训练，探索+预训练联合优化 |
| 7 | Pertsch et al., *Accelerating RL with Learned Skill Priors (SPiRL)* | **CoRL 2020** | 技能库加速下游 RL，从离线数据提取技能原语 + 高层策略组合 |

---

#### 方向 ⑥：自监督表示预训练

**一句话**: 先用无奖励的随机探索数据学习一个好的状态编码器，再在编码空间上做 RL，将 243 维原始观测压缩到 64 维有意义的表示。

**方法**:
- 时序对比学习 (Temporal Contrastive): 近时刻状态表示相似，远时刻不同
- 前向动力学预测: 给定 (z_t, a_t) 预测 z_{t+1}
- 逆向动力学预测: 给定 (z_t, z_{t+1}) 预测 a_t

**核心价值**: 预训练编码器在一种任务上学习，所有 7 种任务上通用，加速 RL 训练 3-5 倍。

**预期工期**: 4-5 周
**目标期刊**: ICRA / IROS / RA-L

**主要参考文献**:

| # | 论文 | 发表 | 核心贡献 |
|---|------|------|---------|
| 1 | Laskin et al., *CURL: Contrastive Unsupervised Representations for RL* | **ICML 2020** | 对比学习 + 数据增强 + RL；DMC 上 1.9x 性能提升，Atari 上 1.2x |
| 2 | Schwarzer et al., *SPR: Data-Efficient RL with Self-Predictive Representations* | **ICLR 2021** | 自预测表示：预测多步未来潜在状态，Atari 100k SOTA（0.415 中位数） |
| 3 | *M2CURL: Sample-Efficient Multimodal RL via Self-Supervised Representation Learning for Robotic Manipulation* | **2024** | 多模态对比学习（视觉+触觉），跨模态 InfoNCE 损失 |
| 4 | Grill et al., *BYOL: Bootstrap Your Own Latent* | **NeurIPS 2020** | 无负样本的自监督学习，EMA 目标网络；SPR 的理论基础之一 |
| 5 | Pathak et al., *Curiosity-driven Exploration: Self-Supervised Prediction* | **ICML 2017** | 前向/逆向动力学预测做表示学习的先驱 |
| 6 | Stooke et al., *Decoupling Representation Learning from RL* | **ICML 2021** | 解耦表示学习与策略学习，独立预训练编码器再冻结 |

---

#### 方向 ⑦：FNO 闭环多尺度导航（论文 B 续作）

**一句话**: 用 Fourier Neural Operator 替代 PINN，实现多时间尺度流场预测（10s/1min/5min），支持层次化预见式规划。

**与论文 B 的关系**: 技术升级。PINN 回答"现在洋流是什么"，FNO 回答"未来洋流会怎样"。

**预期工期**: 5-6 周
**目标期刊**: Ocean Engineering / J. Computational Physics

**主要参考文献**:

| # | 论文 | 发表 | 核心贡献 |
|---|------|------|---------|
| 1 | Li et al., *Fourier Neural Operator for Parametric PDEs* | **ICLR 2021** | FNO 开山之作，傅里叶层学习算子映射，比传统求解器快 1000x |
| 2 | *OceanNet: A Principled Neural Operator-based Digital Twin for Regional Oceans* | **Scientific Reports 2024** | FNO 海洋数字孪生，预测海面高度/涡旋，计算量降低 50 万倍 |
| 3 | *Applications of the FNO in Regional Ocean Modeling and Prediction* | **Frontiers in Marine Science 2024** | FNO 预测区域海面流速，5 天预报 RMSE 5-9 cm/s |
| 4 | *Long-term Predictions of Loop Current Eddy Evolutions using OceanNet* | **AMS 2024** | FNO 长期涡旋演化预测（120 天），实时推理（秒级） |
| 5 | Hafner et al., *Mastering Diverse Domains through World Models (DreamerV3)* | **Nature 2025** | World Model + 想象训练；150+ 任务通用，单一配置；FNO 可作为其环境模型组件 |
| 6 | Hansen et al., *TD-MPC2: Scalable, Robust World Models for Continuous Control* | **ICLR 2024** | 可扩展 world model + model predictive control；连续控制 SOTA |

---

### 2.3 远期目标

#### 方向 ⑧：多任务 Foundation Policy (AquaPolicy)

训练一个跨任务通用策略，用 task embedding 条件化，一个网络处理所有 7 种任务。

**前提**: 方向 ⑤（技能发现）和 ⑥（表示学习）的成果可以直接作为 Foundation Policy 的基础。

**预期工期**: 8-12 周
**目标**: ICRA / CoRL

**主要参考文献**:

| # | 论文 | 发表 | 核心贡献 |
|---|------|------|---------|
| 1 | Hafner et al., *Mastering Diverse Domains through World Models (DreamerV3)* | **Nature 2025** | 单一配置跨 150+ 任务的通用 RL 智能体 |
| 2 | *MLM: Learning Multi-task Loco-Manipulation Whole-Body Control for Quadruped Robot* | **2025** | 多任务全身控制，轨迹库 + 课程采样，仿真到真机零样本迁移 |
| 3 | *Efficient Multi-task RL with Cross-Task Policy Guidance (CTPG)* | **2025** | 跨任务策略引导，门控机制筛选有用行为，加速多任务学习 |
| 4 | Yu et al., *Meta-World: A Benchmark and Evaluation for Multi-Task and Meta RL* | **CoRL 2019** | 多任务 RL 基准（50 个机械臂任务），本方向的评估方法论参考 |
| 5 | Reed et al., *A Generalist Agent (Gato)* | **TMLR 2022** | 多任务多模态 generalist agent，序列化所有任务为 token 序列 |
| 6 | Yang et al., *QMP: Q-switch Mixture of Policies for Multi-Task Behavior Sharing* | **ICLR 2025** | Q 函数引导的策略混合，选择性跨任务行为共享 |

---

## 三、推荐执行顺序

### 3.1 核心原则

1. **与论文 A/B 互补**: 新方向的实验数据/基线应可复用于在研论文
2. **递增复杂度**: 从简单实现开始，逐步挑战高难度方向
3. **成果复利**: 前一个方向的产出（数据、模型、代码）加速后续方向

### 3.2 推荐路线图

```
2026年 3月              4月              5月              6月              7月+
  │                    │                │                │                │
  │ ← 论文 A/B 继续推进 ──────────────────────────────────>│
  │                                                       │
  │ ← 方向① 残差RL ──>│                                  │
  │   (2-3周)          │                                  │
  │   产出: PID基线     │                                  │
  │   复用→论文A基线    │                                  │
  │                    │                                  │
  │        ← 方向② TTT 或 ③ CVaR ──────>│               │
  │          (3-4周, 二选一)              │               │
  │          选择建议见下文               │               │
  │                                      │               │
  │                          ← 方向④ 拓扑 或 ⑤ 技能 ────>│
  │                            (4-5周, 二选一)            │
  │                                                       │
  │                                          ← 方向⑧ AquaPolicy ──>
  │                                            (需 ⑤/⑥ 成果)
```

### 3.3 方向 ② vs ③ 的选择建议

两个方向都适合在方向 ① 之后做，选择取决于你的优先目标：

| 选择依据 | 选 ② TTT | 选 ③ CVaR |
|---------|----------|-----------|
| 想投的期刊 | RA-L / ICRA（机器人顶刊会） | Ocean Engineering（工程期刊） |
| 方法新颖性 | 更高（TTT 2024 新方法） | 中高（CVaR-RL 成熟但水下空白） |
| 与论文 A 关系 | 独立（解决不同问题） | 互补（同为安全方向，不同范式） |
| 实现难度 | 略高（需设计辅助任务） | 略低（分布式 RL 有成熟库） |
| 对后续方向价值 | TTT 机制可复用于所有方向 | CVaR 可与 Safe RL 结合 |

**我的建议**: 如果时间充裕两个都做。如果只选一个，**选 ② TTT**——它解决的"部署适应"问题是所有方向都面临的通用挑战，TTT 机制一旦实现可以插入任何后续方向的策略中。

### 3.4 方向 ④ vs ⑤ 的选择建议

| 选择依据 | 选 ④ 流场拓扑 | 选 ⑤ 技能发现 |
|---------|-------------|-------------|
| 数学深度 | 极高（代数拓扑） | 中高（信息论） |
| 可视化效果 | 好（persistence diagram） | 极好（3D 技能轨迹） |
| 与 PINN 关系 | 替代方案（拓扑 vs 物理） | 正交（技能是任务无关的） |
| 平台优势利用 | 利用涡旋场多样性 | 利用 7 种任务 |
| 后续扩展 | 可延伸到能量最优导航 | 可延伸到 Foundation Policy |

**我的建议**: **选 ⑤ 技能发现**——它直接通向远期目标（Foundation Policy / 平台论文），且"AUV 自动发现游泳技能"的故事对 reviewer 有天然吸引力。④ 流场拓扑作为备选，适合对数学深度有更高追求时。

---

## 四、最推荐的执行方案

综合所有分析，我最推荐的 **4 步走方案**：

### Step 1（现在 → +3 周）: 方向 ① 残差 RL

**为什么第一个做它**:
- 实现最简单（在现有 PPO 上加 PID 基线 + 残差约束）
- 副产品（PID 控制器 + 离线数据集）直接服务论文 A 的基线对比
- 建立"经典方法 vs RL 方法"的完整实验基线

### Step 2（+3 周 → +7 周）: 方向 ② TTT 部署自适应

**为什么第二个做它**:
- 解决的问题（训练-部署差距）是所有方向的通用瓶颈
- TTT 机制一旦实现，可以作为"插件"增强后续所有方向
- 2024 NeurIPS 热点方法首次用于水下 = 强故事

### Step 3（+7 周 → +12 周）: 方向 ⑤ 无监督技能发现

**为什么第三个做它**:
- 充分利用 7 种任务的平台优势
- 技能发现的结果可以直接用于平台论文的"多任务基准"
- 为远期 Foundation Policy 打下基础

### Step 4（+12 周 →）: 方向 ③ CVaR-PPO 或 ⑥ 自监督表示预训练

**根据前三步的经验选择**:
- 若论文 A (Safe RL) 发表顺利 → 选 ③ CVaR-PPO，形成"Safe RL + 风险敏感 RL"的安全决策系列
- 若方向 ⑤ (技能发现) 成果好 → 选 ⑥ 自监督表示预训练，为远期 AquaPolicy 打基础

---

## 五、风险评估与对冲

| 方向 | 主要风险 | 对冲方案 |
|------|---------|---------|
| ① 残差 RL | 残差修正量太小无显著提升 | 增大残差范围，或在 PID 明显失效的场景下展示价值 |
| ② TTT | 辅助任务设计不当导致适应失败 | 多设计几种辅助任务做消融，至少流速预测应该有效 |
| ③ CVaR | 分布式 critic 训练不稳定 | 使用 Quantile Regression (QR-DQN 思路) 而非参数化分布 |
| ④ 拓扑 | 拓扑特征计算太慢 | 降低网格分辨率 / 用近似 PH 算法 |
| ⑤ 技能发现 | 发现的技能退化为无意义变体 | 用 CIC 而非 DIAYN，增加技能多样性约束 |

---

## 六、论文矩阵与协同关系

最终论文组合形成一个连贯的研究体系：

```
         ┌────────────────────────────────────────────────┐
         │                                                │
   ┌─────▼──────┐     ┌─────────────┐      ┌─────────────▼┐
   │ 环境感知    │     │ 安全决策     │      │ 高效学习      │
   │            │     │             │      │              │
   │ 论文B:PINN │     │ 论文A:SafeRL│      │ 方向①:残差RL  │
   │ 方向④:拓扑 │     │ 方向③:CVaR  │      │ 方向②:TTT    │
   │ 方向⑦:FNO  │     │             │      │ 方向⑥:表示学习│
   └────────────┘     └─────────────┘      └──────────────┘
         │                    │                      │
         └────────────────────┼─────────────────────┘
                              │
                   ┌──────────▼───────────────────┐
                   │ 方向⑤: 技能发现 → ⑧ AquaPolicy│
                   │ (多任务通用 AUV 控制)          │
                   └──────────────────────────────┘
```

每篇论文互相引用，形成"AUV 智能导航系统研究"的连贯学术叙事：环境感知→安全决策→高效学习→多任务通用。
