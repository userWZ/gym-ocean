---
title: 可参考方法库（跨顶会方法 × Gym-Ocean 迁移点）
version: 2.1.0
created: 2026-06-03
updated: 2026-06-03
author: Wang Zihao
status: draft
---

# 可参考方法库（跨顶会方法 × Gym-Ocean 迁移点）

> 配套 `2026-06-03_novel_direction_survey.md`。该调研的结论是 **AUV 专域已拥挤**，
> 真正的杠杆是**从顶会（RSS/ICRA/CoRL/L4DC/ICML/ICLR/NeurIPS）把成熟强方法迁移进
> AUV-洋流设定**。本文按方法族整理可借用的 canonical 工作，每条给：
> **核心机制 → 怎么迁进 gym_ocean → 服务你哪条线（safe / residual / PINN / 新方向 A-2）→ 诚实风险**。
>
> 检索覆盖 Semantic Scholar / OpenAlex / arXiv / 各顶会 proceedings。下方编号对应 §9 文献表。
>
> **v2.0 更新（2026-06-03）**：新增 Part II（§11–§16），来自自动驾驶 / 机器人 / RL
> 新子领域（robust RL、风险敏感/分布式 RL、offline RL、HRL、表征/样本效率）的二轮检索，
> 30 条新文献。**核心新发现**：robust RL（RARL/SA-MDP）和风险敏感 RL（CVaR/Spectral）
> 直接命中"洋流=最坏扰动 / 尾部风险"，给你 safe 线一个**理论保证更强的对抗训练版本**。
>
> **v2.1 更新（2026-06-03）**：新增 **Part III §19–§24 POMDP 专项**——水下天然 POMDP
> (无 GPS、USBL 间歇、DVL 漂移、洋流未观测)是用户明确的重点。覆盖 5 个 POMDP 子族:
> recurrent/transformer 记忆、belief state、asymmetric AC / teacher-student、POPGym 基准、
> 部分可观测导航。**关键新发现**: MEMBOT[51] 直接 claim "intermittent sensor failures",
> KF state-space layers[52] 在噪声观测下做概率滤波,DreamerNav[53] 把 DreamerV3 用作 POMDP
> 导航——都几乎为水下场景写的。

## 0. 一页速览：哪条线该拿哪些方法

| 你的线 | 首选可借方法 | 一句话用法 |
|---|---|---|
| **Residual（在做）** | Transic 门控残差[12]、Johannink RRL[10]、Cascaded Constrained RRL[13] | 你的门控 = Transic 的 learned gated residual；Constrained-RRL 把 residual 和约束接起来 |
| **Safe（在做）** | CBF-RL 训练期内化[16]、DOB-CBF-RL[18,21]、CPO/PPO-Lag[19]、V-OCBF[17]、DRCORL[20] | 从"运行时 QP 过滤"升级到"训练期内化约束"；DOB 把洋流当 lumped disturbance 估出来喂 CBF |
| **PINN（在做）** | Neural-Fly 残差气动 + 元学习[8]、DOB+残差模型学习[18] | PINN 流场预测 → 当 Neural-Fly 的"残差基函数 φ"，元学习快速适应系数 |
| **扰动条件化（你 residual 文档想要但没说清）** | **RMA[7] + Neural-Fly[8] + DOB[18,21,22]** | **给"门控输入 ξ = 洋流估计 v̂_c"一个可引用的标准实现**：privileged 训练 + 历史估 extrinsics |
| **泛化 / 自动课程 / A-2 benchmark** | PLR⊥/DCD[5,6]、PAIRED[4]、Domain Randomization | 用 UED 在你的洋流参数空间自动生成课程，替代手挑 calm/moderate/rough preset |
| **A-2 benchmark 工程** | Safety-Gym 三指标协议[23]、Safety-Gymnasium+SafePO[24]、D4RL 归一化/训练-评估分离[25] | 直接套它们的评测协议模板：reward/cost 分离、归一化分数、train/eval 任务分割、baseline 库 |
| **样本效率 / 部分可观测** | TD-MPC2[14]、DreamerV3 系[26]、RecurrentPPO | 水下部分可观测 + 提样本效率；TD-MPC2 单套超参跨任务，适合多任务 baseline |
| **对抗鲁棒（最坏洋流）** | RARL[27]、SA-MDP[29]、AD-RRL[30]、Variational Adv. Training[28] | 把对手训练成"造最坏洋流的策略"，得 H-∞ 风格的鲁棒控制；比手挑 rough preset 强 |
| **风险敏感（尾部风险）** | Spectral Risk DRL[31]、SRCPO[32]、CVaR-RL | 不再优化平均回报,优化下尾 5% 回报——适合"罕见强洋流不能崩"的场景 |
| **驾驶域世界模型 + RL** | SafeDreamer[39]、AdaWM[40]、Raw2Drive[41]、Think2Drive[42] | 自动驾驶最新成熟做法：用世界模型 + safe-RL/RFT 做端到端决策,直接可借给 PINN+RL 联动 |
| **Offline RL 新法** | IQL/CQL、PIQL[33]、C2IQL[34]、ILQ[35]、DRCORL[20] | 你 4 车辆 × 多任务的 logged 数据自然适合 offline；C2IQL 直接做 offline 安全分支 |
| **分层 / 技能 / 目标条件** | HIRO[36]、CoGHP[37]、DUSDi[38] | 你的 waypoint_nav / path_following 天然分层：高层选 subgoal、低层 residual+PID 跟踪 |
| **表征 / 样本效率** | TACO[43]、CURL/Curled-Dreamer[44]、Prioritized Generative Replay[45] | 给 RecurrentPPO/SAC 加 contrastive 辅助任务,水下高维观测下提样本效率 |
| **POMDP 记忆架构** | GRU(POPGym 推荐)、LSTM、GTrXL[47]、KF state-space layers[52] | 默认起点 GRU(POPGym 实证最优);记忆量大上 GTrXL;有噪观测专上 KF layer |
| **POMDP belief state** | DVRL[48]、SLAC[49] | actor/critic 显式吃 belief,适合"洋流未观测但要估"的场景;SLAC 更易训 |
| **POMDP privileged 训练** | CTS 同步师生[50]、L2T、DreamWaQ asymmetric critic | privileged 训练→真实部署的标准范式,**正是你结构化洋流真值的最佳用法** |
| **POMDP 评测** | POPGym[54](GRU/LSTM/GTrXL 13 baseline)、Memory-DMC | 直接套接评测协议;为 A-2 benchmark 增加"memory 难度轴" |
| **POMDP 导航 / 故障鲁棒** | MEMBOT 间歇 POMDP[51]、DreamerNav[53]、Hier-DTQN[55] | MEMBOT 专治传感器 dropout;DreamerNav 把 DreamerV3 用作 POMDP 导航 |

---

## 1. 扰动快速适应（adaptation / context）—— 最该优先借

> 直接对应"洋流是时变扰动"。这族给你**把洋流 context 估出来并条件化策略**的标准范式。

- **RMA: Rapid Motor Adaptation（RSS 2021）[7]** ⭐
  - **机制**：两阶段。① 仿真里用 privileged 环境参数 e_t（地形/负载…）经编码器 μ 得 extrinsics z_t，
    base policy π(s, z_t) 用 PPO 训练；② 冻结 μ/π，训一个 adaptation module φ，用**最近状态-动作历史**
    监督回归 ẑ_t（像 latent 空间的在线系统辨识）。部署时只用 φ。
  - **迁进 gym_ocean**：把 e_t 设为**洋流参数**（mean 强度/方向、eddy 强度/位置、turbulence 强度），
    z_t = 洋流 context；φ 从 **DVL/IMU 历史**估 ẑ_t（DVL 测对水速度，含洋流信息）。
  - **服务**：① 给你 residual 文档想要的"扰动条件化门控输入 ξ"一个**可引用、可训练**的实现；
    ② 也可独立做"current-context-conditioned policy"的应用研究。
  - **风险**：phase-2 需要 privileged 训练管线；但 gym_ocean 有 ground-truth 洋流，天然满足。

- **Neural-Fly（Science Robotics 2022）[8]** ⭐（最贴合水下流体扰动）
  - **机制**：用**元学习（DAIML）**离线学一组**风况无关的残差基函数 φ(x)**，在线只用自适应律
    快速估线性系数 a，补偿气动残差 f ≈ φ(x)·a。无人机强风下轨迹误差大降。
  - **迁进 gym_ocean**：风 → 洋流；φ 学"AUV-洋流耦合残差基"，在线估系数适应不同流况。
    **和你的 PINN 线天然合体**：PINN 给 φ 的物理先验。
  - **服务**：PINN / residual / 扰动条件化。
  - **风险**：需要可微残差表示 + 在线自适应律；中等。

- **PEARL / RL²（context meta-RL，ICML 2019 等）**：用上下文变量做 few-shot 适应；RMA 的"监督估 z"
  通常比 meta-RL 好训，AUV 上优先 RMA 范式。

---

## 2. 泛化 / 自动课程 / UED —— 服务训练鲁棒性 + A-2 benchmark

> 你现在用手挑的 calm/moderate/rough preset。这族让**洋流课程自动生成**，且有理论保证。

- **PAIRED（NeurIPS 2020）[4]**：protagonist-antagonist regret 驱动对手生成"可解但难"的环境，
  避免 domain randomization 无结构、minimax 不可解两个坑。
- **PLR / PLR⊥ / DCD（NeurIPS 2021）[5,6]** ⭐：把"优先回放高学习潜力的随机关卡"也纳入 UED，
  统一为 Dual Curriculum Design；PLR⊥（只在 curated 关卡更新）有 Nash 均衡鲁棒性保证，
  零样本 OOD 迁移更好。**实现简单、最值得先用。**
  - **迁进 gym_ocean**：把"关卡参数"= 洋流场参数（eddy 数/强度、mean 流速、turbulence）。
    PLR 按 TD-error/value-loss 选"最有学习价值的流场配置"重放 → 自动洋流课程。
  - **服务**：所有训练线的鲁棒性 + A-2 的"自动难度生成"卖点。
  - **风险**：UED 在连续参数空间需要定义采样/打分；中等。

---

## 3. POMDP / 记忆 / 世界模型 —— 服务部分可观测 + 样本效率

- **DreamerV3 系（含 PO-Dreamer / R2-Dreamer，ICLR 2024–2026）[26]**：RSSM 隐空间世界模型 +
  latent imagination 训练策略；POMDP 友好、样本效率高。
- **TD-MPC2（ICLR 2024）[14]** ⭐：decoder-free 隐世界模型 + 隐空间 MPC；**单套超参跨 104 任务、
  多 embodiment / 多动作空间**——这点对你"4 车辆动作维不齐"和"多任务 baseline"特别有用。
- **RecurrentPPO / R2D2**：最轻量的记忆方案（`sb3-contrib` 直接可用），关掉真值洋流即得部分可观测。
- **迁进 / 服务**：水下无 GPS / 关 `observe_current` 的部分可观测训练；TD-MPC2 可做 A-2 的强 baseline。
- **风险**：world model 调试成本高；先用 RecurrentPPO 兜底，TD-MPC2 当进阶 baseline。

---

## 4. Residual 方法族 —— 直接服务你 residual 线

- **Johannink RRL（ICRA 2019）[10]** / **RPL（Silver 2018）[11]**：加性残差开山，u = π_base + π_θ。
- **Transic: gated residual（CoRL 2024）[12]** ⭐：学一个门控 g_ψ（与残差共享编码器）决定**是否施加残差**，
  π_deployed = π_base ⊕ 𝟙_g·π_R。**这正是你 `gating.py` 在做的事的顶会版本**——直接对标写 related work，
  并说明你的差异（连续门 vs 二值门、扰动条件化输入）。
- **Cascaded Constrained Residual RL（Machines 2023）[13]**：把 residual 放进级联控制并加约束，
  讨论 residual 在分层结构里的非平稳性与稳定性——**residual 与 safe 的桥**，对你做"安全残差"有用。
- **服务**：residual 线的 related work / 方法对标；避免被审稿人说"这不就是 Transic 吗"。

---

## 5. Safe 方法族 —— 直接服务你 safe 线（含 2024–2025 顶会新法）

- **CPO（ICML 2017）/ PPO-Lag / TRPO-Lag（Safety-Gym, 2019）[19]**：约束 RL 经典 baseline。
- **CBF-RL（2025）[16]** ⭐：把 CBF **在训练期内化**进策略（不靠运行时 QP 过滤），证明连续时间安全
  滤波可在离散 rollout 上闭式实现，部署时**不再需要 online filter**。给你 safe 线一个"少保守、可部署"的新角度。
- **DOB-CBF-RL（Cheng, L4DC 2023）[18]** / **RES-DOB-CBF（2024）[21]** ⭐：用**扰动观测器**精确估
  lumped disturbance（含可算的误差界）喂进 robust CBF-QP，**不需要 model learning**。
  → 把"洋流"当 lumped disturbance，直接安全补偿，连通 safe + residual + 扰动估计三件事。
- **V-OCBF（offline CBF，2025）[17]** / **DRCORL（diffusion offline safe，NeurIPS 2025）[20]**：
  offline safe RL 的新法（价值引导 barrier / 扩散行为正则 + 双 critic + 梯度操控），若你想做 offline 分支可借。
- **服务**：safe 线 baseline 与新意来源。

---

## 6. Benchmark 设计方法论 —— 直接服务 A-2（survey 主推方向）

> 不要从零设计评测协议，照抄这些成熟模板，A-2 立刻显得专业。

- **Safety-Gym（Ray 2019）[23]** ⭐：每个环境 **reward 与 cost 分离**；评测三指标——
  最终策略任务性能、最终策略约束满足、训练全程**安全代价的平均 regret**。**直接照搬这套协议。**
- **Safety-Gymnasium + SafePO（NeurIPS D&B 2023）[24]** ⭐：统一接口 + 16 个 SafeRL 算法库；
  单/多智能体、向量/视觉输入。**A-2 的结构与命名规范范本**，且你 safe 线可直接接它的算法库。
- **D4RL（2020）[25]**：**归一化分数**（random=0, expert=100）、**训练/评估任务分离**防过拟合、
  清晰可复现协议。A-2 的"分数怎么报"照它。
- **GUARD（2023）**：指出 Safety-Gym 智能体类型少、接触动力学简化——**A-2 的差异化可对标这点**
  （你有 4 类真实 AUV 动力学 + 结构化洋流，正好补"agent 多样性 + 真实扰动"）。
- **迁进**：A-2 = "Safety-Gym 协议 × 结构化洋流 × 多 AUV × safe/residual 接口"。
- **风险**：benchmark 影响力靠采用率；用 Farama（Gymnasium/Minari）生态对齐可降低门槛。

---

## 7. 序列 / 扩散 / 世界模型控制 —— 备选（AUV 域已有 diffusion，慎入）

- **Diffusion Policy（IJRR 2024）**：去噪生成动作序列，处理多模态动作分布强；多用于 imitation。
- **Decision Transformer**：把 RL 当条件序列建模。
- **TD-MPC2[14]**：见 §3。
- **注意**：AUV 域已有 Ocean Diviner（diffusion + RL，2025），diffusion 路线在 AUV 已有人占；
  借用可，但**不要当主创新点**（与 survey §2.6 的"回避重型路线"判断一致）。

---

## 8. 扰动观测器 + RL（DOB-RL）—— 与你三条线都能接的"枢纽方法"

> 单列，因为它把 §1（适应）§4（residual）§5（safe）§PINN 串起来，且**直接就是"估洋流并补偿"**。

- **DCRL（Robust Quadrotor RL + Disturbance Compensation）[22]**：DOB 估三轴外力（风），
  补偿器并入端到端 RL，定位误差降 75%。→ 风 → 洋流的直接类比。
- **DOB-ACRL（Actuators 2026）**：DOB + actor-critic + **自适应多目标 reward**（跟踪/能耗/控制量）
  + Lyapunov 有界性。→ 对应你"能耗 + 跟踪"的多目标权衡。
- **DOB-CBF-RL[18] / RES-DOB-CBF[21]**：见 §5（safe 枢纽）。
- **统一用法**：加一个**洋流扰动观测器 v̂_c**（DVL/海流观测 → 短时滤波/状态预测器），它的输出可同时
  ① 作 residual 门控输入 ξ（§1/§4）、② 喂 robust CBF 做安全补偿（§5）、③ 作 PINN 的监督/对照（§PINN）。
  **这是把这轮检索落到你现有代码的最短路径。**

---

## 9. 文献表（venue / 年份 / 标识，真实可核验）

**适应 / context**
7. RMA: Rapid Motor Adaptation for Legged Robots. RSS 2021. arXiv 2107.04034.
8. Neural-Fly: Rapid Online Adaptation to Wind via Deep Meta-Learning. Science Robotics 2022.
9. PEARL: Efficient Off-Policy Meta-RL via Probabilistic Context Variables. ICML 2019.

**泛化 / UED**
4. PAIRED: Emergent Complexity & Zero-shot Transfer via Unsupervised Environment Design. NeurIPS 2020.
5. PLR⊥ / DCD: Replay-Guided Adversarial Environment Design. NeurIPS 2021 (OpenReview 5UZ-AcwFDKJ).
6. Prioritized Level Replay (PLR). ICML 2021.

**Residual**
10. Residual Reinforcement Learning for Robot Control. ICRA 2019. arXiv 1812.03201.
11. Residual Policy Learning (RPL). arXiv 1812.06298, 2018.
12. Transic: Sim-to-Real by Learning from Online Correction (gated residual). CoRL 2024. arXiv 2405.10315.
13. Cascaded Constrained Residual RL for Mechatronic Systems. Machines 11(3):402, 2023.

**Safe**
16. CBF-RL: Safety Filtering RL in Training with Control Barrier Functions. arXiv 2510.14959, 2025.
17. V-OCBF: Value-Guided Offline Control Barrier Functions. arXiv 2512.10822, 2025.
18. Safe & Efficient RL Using DOB-based CBFs. Cheng et al., L4DC 2023 (PMLR v211).
19. Benchmarking Safe Exploration in Deep RL (Safety-Gym; CPO/PPO-Lag/TRPO-Lag). Ray et al., 2019.
20. DRCORL: Diffusion-Regularized Constrained Offline RL. NeurIPS 2025.
21. RES-DOB-CBF: DOB-based CBFs with Residual Model Learning for Safe RL. arXiv 2410.06570, 2024.

**扰动观测器 + RL**
22. Robust Quadrotor Control through RL with Disturbance Compensation (DCRL). Appl. Sci. 11:3257, 2021.
（DOB-ACRL: Actuators 15(3):167, 2026；Neural-Fly[8] 亦属此族）

**Benchmark 方法论**
23. Benchmarking Safe Exploration in Deep RL (Safety-Gym, 三指标协议). 2019.
24. Safety-Gymnasium: A Unified Safe RL Benchmark (+ SafePO 16 算法). NeurIPS D&B 2023.
25. D4RL: Datasets for Deep Data-Driven RL（归一化分数 / 训练-评估分离）. arXiv 2004.07219, 2020.
（GUARD: A Safe RL Benchmark. arXiv 2305.13681, 2023）

**世界模型 / 序列控制**
14. TD-MPC2: Scalable, Robust World Models for Continuous Control. ICLR 2024. arXiv 2310.16828.
26. Dreamer / DreamerV3（+ PO-Dreamer, R2-Dreamer ICLR 2026）. arXiv 1912.01603 等.
（Diffusion Policy. IJRR 2024. arXiv 2303.04137）

---

# Part II —— 跨领域方法族（v2.0 新增）

> 本部分来自第二轮检索，覆盖 **自动驾驶 / 通用机器人 / RL 新子领域**（robust RL、
> 风险敏感/分布式 RL、offline RL、HRL、表征/样本效率）。Part I 偏"扰动适应 + 安全
> + benchmark + residual"；Part II 偏"对抗鲁棒 + 长程结构 + 数据效率"。

## 11. Robust RL（对抗 / 最坏扰动 / SA-MDP）—— 直接对应"洋流是最坏扰动"

> 这一族在 AUV-RL 论文里**几乎没人正经用**，是给你 safe 线和 residual 线**直接换叙事**
> 的金矿：从"约束违反率"换成"H-∞ 风格的最坏情况鲁棒性"。

- **RARL（Pinto, ICML 2017）[27]** ⭐：两玩家零和 minimax——保护者最大化回报，对手学一个
  "施加最坏破坏力"的策略。**直接迁移**：让对手学一个"造最坏洋流参数（mean 方向/强度、
  涡旋位置）"的策略，自动找到能让 RL 崩的洋流配置；远比手挑 rough preset 强。
- **Variational Adversarial Training（PMLR 2025）[28]**：传统 RARL 的两个坑——over-optimism
  (对手太弱)和 over-pessimism(对手考虑不可能场景)。本工作改成 **对最坏扰动分布做变分优化 +
  优化累积回报下分位数**。给你"洋流扰动不能太保守也不能太乐观"一个干净答案。
- **SA-MDP（Zhang et al., NeurIPS 2020）[29]**：把"状态观测扰动"建成 SA-MDP，证明 SA-MDP
  下平稳 Markov 最优策略可能不存在；导出**理论原则的鲁棒策略正则化器**(KL/TV 距离正则),
  可加进 PPO/DDPG/DQN。**对应你水下传感器有噪/部分可观测**：state 加噪即触发 SA-MDP。
- **AD-RRL（Adversarial Diffusion for Robust RL，arXiv 2509.23846, 2025）[30]**：
  扩散模型生成对抗轨迹 + CVaR 目标。如果想加 diffusion 又不想撞 Ocean Diviner，这里有空间。
- **迁移点 / 服务**：① 给 safe 线一个 H-∞ 风格的"对抗洋流"叙事，跟现有 CBF/CPO 互补；
  ② 给 residual 一个"在最坏洋流下学修正量"的训练范式。
- **风险**：minimax 训练不稳定（这是已知坑），需要好对手设计；建议用 [28] 的变分版起步。

## 12. 风险敏感 / 分布式 RL —— 给"罕见强洋流不能崩"一个数学语言

- **Distributional RL（C51/QR-DQN/IQN）** 基础：估回报分布而非期望。AUV 圈极少用。
- **Beyond CVaR / Spectral Risk DRL（PMLR 2025 + arXiv 2501.02087）[31]** ⭐：CVaR 太单一,
  扩展到**Spectral Risk Measures (SRM)**, 涵盖 Mean-CVaR、Exponential Risk 等; 提供
  收敛保证 + 学到策略的可解释性。
- **SRCPO（NeurIPS 2024，spectral-risk safe RL）[32]**：把 spectral risk 当**约束**而非目标,
  bilevel 优化解非线性,首次给 risk-constrained RL 一个全局收敛保证。
- **迁移点 / 服务**：safe 线的**新约束语义**——"洋流 OU 跳变下的下尾 5% 回报不能崩",
  比"约束违反率 <5%"在水下场景更物理；CVaR/SRM 的 distortion 也能解释"为什么 AUV 偶尔会撞"。
- **风险**：分布式 critic 调参敏感；建议先用 IQN-CVaR 简单版做 PoC。

## 13. 自动驾驶 RL —— 世界模型 + RFT + safe-driving 的成熟做法

> 自动驾驶圈在 2024–2026 把"世界模型 + RL fine-tuning"做成了主流范式,
> **几乎可以一对一迁到 AUV** (城市道路 → 复杂洋流 + 障碍, 都是高维多智能体 / 多扰动)。

- **SafeDreamer（ICLR 2024）[39]** ⭐⭐：世界模型 + safe RL,Dreamer 系的 safe 版本; PKU
  Alignment 团队,开源。对你 PINN(可看作物理世界模型) + safe 两条线**几乎是直接桥**。
- **AdaWM（ICLR 2025）[40]**：Adaptive World Model based Planning,世界模型按场景自适应,
  适合处理"calm/moderate/rough 洋流的分布漂移"。
- **Raw2Drive（arXiv 2505.16394, 2025）[41]**：raw-sensor 端到端 RL 的世界模型方案,
  双流(privileged vs raw)对齐 — 这就是 RMA 范式在世界模型层面的版本,给你"用 ground-truth 洋流
  训 privileged 策略 + 部署时只用传感器"的标准管线。
- **Think2Drive（ECCV 2024）[42]**:"在 latent world model 里思考"做高效 RL,准实时驾驶。
- **WorldRFT（AAAI 2026，arXiv 2512.19133）[46]**:用 **GRPO**(LLM 圈火过来的策略优化)
  做世界模型 fine-tuning,把"被动 imitation"变"主动避碰";nuScenes 上碰撞率降 83%。
  GRPO 思路: 一组采样轨迹的相对回报做优势归一化,无 critic, 简洁稳定。
- **迁移点 / 服务**：① **SafeDreamer/AdaWM**: PINN+safe 联动一条现成路；② Raw2Drive 的双流对齐
  就是 RMA 的世界模型版,给你"privileged 训练 → 真实传感部署"一个升级答案;
  ③ GRPO 可考虑作 PPO 替代,尤其在你想做"基于洋流回报相对排序而非绝对值"的奖励工程时。
- **风险**：世界模型 RL 训练慢、调参敏感;别一上来就铺,先用 RecurrentPPO 兜底,再上 SafeDreamer。

## 14. Offline RL 新法 —— 你 4 车辆 × 多任务的 logged 数据天然适合

- **CQL（NeurIPS 2020）/ IQL（ICLR 2022）**：基础。
- **PIQL（arXiv 2501.08907, 2025）[33]**：IQL 的 multi-step + 投影版,放开固定 expectile,
  D4RL/NeoRL2 SOTA。
- **C2IQL（ICML 2025）[34]** ⭐：**Constraint-Conditioned IQL = safe offline RL**,显式 cost 重建
  避免 OOD,支持**动态阈值**——你可以训一个策略,部署时根据"今天洋流强不强"调安全阈值。
- **ILQ（IJCAI 2025）[35]**：用 dynamics model 想象 OOD 动作值并 cap,治 over-optimism。
- **迁移点 / 服务**：你 safe 线可分一个**offline 安全 RL 分支**(用历史 run 训); C2IQL 是直接的选项。
- **风险**：offline RL 对数据覆盖率敏感;你 logged 数据要先确保多样性(多种洋流配置)。

## 15. 分层 / 技能 / 目标条件 RL —— 给你 waypoint/path 任务天然分层

- **HIRO（NeurIPS 2018）[36]**：经典 off-policy 分层,高层提 subgoal、低层达成;sample-efficient。
- **CoGHP（arXiv 2602.03389, 2026）[37]**：Chain-of-Goals,把分层重写成**自回归序列建模**,
  长程 offline GCRL,**stitching 能力强** — 适合"航点序列 + 洋流"。
- **DUSDi（NeurIPS 2024）[38]**：Disentangled Unsupervised Skill Discovery,用互信息把技能分解
  成"每个技能只影响一个状态因子",可重组复用。
- **Probabilistic Subgoal Representations（ICML 2024）**：用 GP 做 subgoal 表征,适合随机扰动。
- **迁移点 / 服务**：你的 `waypoint_nav` / `path_following` 天然分层:**高层 RL 选 subgoal,
  低层 residual+PID 跟踪** — 这正好把你 residual 线放在低层、上面再加一个分层 RL。
  这种结构在 AUV 域比较少见,有差异化空间。
- **风险**:HRL 调试以"假分层、真单层"告终是常见坑;先确认任务真有时间尺度差异再上。

## 16. 表征 / 样本效率 RL —— 给底层训练加 "辅助任务" 提速

- **CURL / Curled-Dreamer**[44]：对比学习辅助任务,DreamerV3 + CURL contrastive loss。
- **TACO（NeurIPS 2023）[43]**：同时学状态和动作表征的时序对比 loss,持续控制 +40% 性能,
  可即插即用进 online/offline。
- **Prioritized Generative Replay（ICLR 2025）[45]** ⭐：用**条件扩散**生成"对学习更相关"的合成
  transitions,显著提样本效率;curiosity-conditioned 版本最有效。比朴素 PER 强。
- **Equivariant Goal-Conditioned Contrastive RL（arXiv 2507.16139, 2025）**：对操作任务用旋转
  对称做归纳偏置。AUV 的水平面也有部分旋转对称性,可考虑。
- **迁移点 / 服务**：当你"训练慢、样本不够"时(本地 sanity 之外的多 seed 长训),这族里
  TACO 最易加;PGR 当 advanced 选项。
- **风险**:辅助任务有时不收敛、互相干扰;每加一个都要 ablation。

---

## 17. v2.0 文献追加（编号 27–46）

**Robust RL / 对抗 RL**
27. Pinto et al. Robust Adversarial Reinforcement Learning (RARL). ICML 2017.
28. Variational Adversarial Training Towards Policies with Improved Robustness. PMLR v258, 2025 (Dong et al.).
29. Zhang et al. Robust Deep RL against Adversarial Perturbations on State Observations (SA-MDP). NeurIPS 2020.
30. Adversarial Diffusion for Robust Reinforcement Learning (AD-RRL). arXiv 2509.23846, 2025.

**Risk-sensitive / Distributional RL**
31. Beyond CVaR: Spectral Risk Measures in Distributional RL. arXiv 2501.02087, 2025 (PMLR v267).
32. SRCPO: Spectral-Risk Safe RL with Convergence Guarantees. arXiv 2405.18698, NeurIPS 2024.

**Offline RL（新法）**
33. PIQL: Projective Implicit Q-Learning with Support Constraint. arXiv 2501.08907, 2025.
34. C2IQL: Constraint-Conditioned IQL for Safe Offline RL. ICML 2025.
35. ILQ: Imagination-Limited Q-Learning. IJCAI 2025.

**HRL / Skill / Goal-Conditioned**
36. HIRO: Data-Efficient Hierarchical RL. NeurIPS 2018.
37. CoGHP: Chain-of-Goals Hierarchical Policy for Long-Horizon Offline GCRL. arXiv 2602.03389, 2026.
38. DUSDi: Disentangled Unsupervised Skill Discovery. NeurIPS 2024.
（Probabilistic Subgoal Representations. ICML 2024）

**自动驾驶 RL（世界模型 + RL）**
39. SafeDreamer: Safe RL with World Models. ICLR 2024 (OpenReview tsE5HLYtYg).
40. AdaWM: Adaptive World Model based Planning for Autonomous Driving. ICLR 2025. arXiv 2501.13072.
41. Raw2Drive: RL with Aligned World Models for End-to-End Driving. arXiv 2505.16394, 2025.
42. Think2Drive: Efficient RL by Thinking in Latent World Model. ECCV 2024. arXiv 2402.16720.
46. WorldRFT: Latent World Model Planning with RL Fine-Tuning (GRPO). AAAI 2026. arXiv 2512.19133.
（LAW, Latent CoT World Modeling for E2E Driving 等见 Awesome-World-Model 表）

**表征 / 样本效率**
43. TACO: Temporal Latent Action-Driven Contrastive Loss. NeurIPS 2023. arXiv 2306.13229.
44. Curled-Dreamer (DreamerV3 + CURL contrastive). arXiv 2408.05781, 2024.
45. Prioritized Generative Replay (curiosity-conditioned diffusion). ICLR 2025. arXiv 2410.18082.
（Equivariant Goal-Conditioned Contrastive RL. arXiv 2507.16139, 2025）

---

# Part III —— POMDP 专项（v2.1 新增）

> 水下天然 POMDP：无 GPS、USBL 间歇丢失、DVL 漂移、洋流未直接观测、地形大部分时刻不可见。
> 上一轮 §3（POMDP/世界模型）只给了 Dreamer/TD-MPC2/RecurrentPPO 三句话；这里把 POMDP-RL
> 拆成 5 个子族,每族给 canonical + 2024-2025 最新进展。
>
> **核心一句话判断**：水下 POMDP-RL 的"正确做法"由三层构成——
> ① **底层记忆架构**(GRU/GTrXL/SSM-KF)解决"过去观测怎么整合"；
> ② **训练范式**(privileged teacher-student / asymmetric critic / belief state)解决"训练时用真值,
> 部署时只用传感器"——这恰好是 gym_ocean 结构化洋流真值的最佳用法；
> ③ **专项故障建模**(intermittent sensor / noisy obs)解决"USBL 间歇 + DVL 漂移"这类水下特有问题。

## 19. POMDP 记忆架构 —— "过去观测怎么整合" 三类选项

> POPGym[54] 的大规模 13-baseline 实证给了一个反直觉结论:**老 GRU 是最佳通用选项**,
> 比线性 transformer 和 modern memory model 更稳。这是选默认架构最权威的依据。

- **GRU / LSTM**：POPGym 推荐的"默认起点"；Elman net 在性能/效率上最优。**先用 sb3-contrib 的
  RecurrentPPO 跑 GRU,这是最便宜的 POMDP 起点。**
- **GTrXL（Parisotto et al., ICML 2020）[47]** ⭐：标准 transformer 不稳,加 GRU-style 门控 +
  reorder LayerNorm → 稳定收敛。**长记忆需求(20 步以上)上 GTrXL**;DMLab-30 超 LSTM 和 MERLIN。
- **State-Space Models with KF layers (arXiv 2409.16824, 2024)[52]** ⭐⭐：在状态空间层里嵌
  Kalman Filter 做概率滤波,**专门处理观测噪声**——这正是 USBL/DVL 高斯噪声场景。在 9 个加噪
  DMC 任务上,KF layer 优于 GRU/transformer/确定性 SSM。
- **DTQN(Decision Transformer for POMDP)**：把 transformer 用作 POMDP 价值网络;Hier-DTQN[55]
  把它放在分层结构里。
- **迁移点 / 服务**：
  - 默认:RecurrentPPO + GRU,关掉 `observe_current` 即触发 POMDP,作为所有 POMDP 实验的起点。
  - 进阶:KF state-space layer 处理 DVL/USBL 高斯噪声(其建模假设和你的噪声模型对齐)。
  - 长记忆任务:GTrXL,但调试成本高。
- **风险**：transformer 系 RL 训练不稳是已知坑;别从 GTrXL 起步,先 GRU 兜底。

## 20. Belief State / Variational POMDP RL —— 让 actor/critic 显式吃 belief

- **DVRL（Igl et al., ICML 2018）[48]**：用 particle filter 维护 belief,actor 和 critic 都
  条件化在 belief 上;生成模型联合优化 ELBO + RL loss。
- **SLAC（Lee et al., NeurIPS 2020）[49]** ⭐：随机潜变量 POMDP 模型;**critic 在 latent state 上
  训(MDP),actor 在 observation-action history 上训** —— 这个解耦让训练稳定很多。SAC + latent
  model 现在是 POMDP 的工程标配。
- **railway PMDP inference + RL（Springer ML 2024）**：把 POMDP belief 由 MCMC 推断算出来,
  喂进 feed-forward NN(belief-input policy);**实证比 LSTM 和 GTrXL 都更好**,且对模型不确定性鲁棒。
  对你"洋流参数有不确定"的应用,这条路有意思。
- **迁移点 / 服务**：当你想做"洋流估计 v̂_c 不是点估而是分布"的版本时(尾部风险 §12 联动),
  belief-based RL 是天然语言。
- **风险**：DVRL 训练比 SLAC 慢、resource 重;先用 SLAC 兜底。

## 21. Asymmetric Actor-Critic / Teacher-Student —— 充分利用 gym_ocean 的真值优势 ⭐⭐

> **这一族对你最关键**: gym_ocean 有 ground-truth 洋流场,2024-2025 整个机器人圈
> (legged locomotion 主流方案)都在用这套范式把"模拟器真值"转化为"部署时只用传感器"的策略。
> 这本质上是 RMA[7] 范式的现代化,和你的需求 1:1 对应。

- **Asymmetric AC（Pinto et al., 2017 起）**：critic 吃 privileged 全状态,actor 只吃部分观测;
  现在是 IsaacGym/IsaacLab 系训 legged 的标配。给你"训练时 actor 用 DVL/USBL,critic 用真值流"
  一个直接结构。**最低成本起点。**
- **Two-stage Teacher-Student**(RMA 的标准做法)：① teacher 用 privileged 训; ② frozen teacher
  通过 BC/DAgger 蒸馏到 student。
- **CTS: Concurrent Teacher-Student（Wang et al., 2024）[50]** ⭐：**单阶段同步训** teacher 和
  student,共享 policy + critic 网络,**消除两阶段蒸馏的 imitation gap**。teacher 用 privileged
  encoder, student 用 proprioceptive encoder, 后者 supervised 学重建 teacher 的 latent。
  → 给你"洋流真值 encoder + DVL 历史 encoder + 共享策略"一个干净结构。
- **L2T (Learn to Teach, arXiv 2402.06783, 2024)**：sample-mixing,student 样本注入 teacher buffer,
  + asymmetric critic。比标准 teacher-student 更 sample-efficient。
- **DreamWaQ**(asymmetric AC + 隐变量提身体感知,2023)：legged 的 baseline。
- **迁移点 / 服务**：
  - **最直接路径**：把你现在的 PPO 升级成 asymmetric PPO(critic 看真值流,actor 不看),
    几乎零代码改动,**立刻获得部分可观测训练的 sample 效率提升**。
  - **进阶**：上 CTS 或 RMA 范式,做"洋流 privileged + DVL 部署"。
  - **和 RMA[7] 的关系**：RMA 是 teacher-student 的一种(用 supervised 估 extrinsics);CTS 是它的
    "共享策略 + 单阶段"加强版,更现代,**建议直接用 CTS 而不是经典 RMA**。
- **风险**：低。asymmetric AC 是最稳的 POMDP 训练技巧之一,业界已工程化。

## 22. POMDP Benchmark —— 给 A-2 加 "记忆难度轴"

- **POPGym（Morad et al., ICLR 2023）[54]** ⭐：15 个 POMDP 环境 + 13 个记忆 baseline,
  Gymnasium 接口,laptop CPU 两小时内训完。**最权威的 POMDP-RL 评测平台。**
- **Memory-DMC**(加噪 DMC,9 任务)：观测加零均值高斯噪声测算法对噪声鲁棒性的标准协议。
- **迁移点 / 服务**：
  - **A-2 benchmark 直接加一个 "memory 难度轴"**: 全状态 / 隐藏洋流 / 隐藏洋流+DVL 间歇 三档,
    对标 POPGym 的难度分级。
  - 这给了 A-2 一个"比 Safety-Gym/GUARD 多一个评测维度"的明确差异化。
- **风险**: 无。直接照搬协议。

## 23. POMDP 导航 / 传感器故障鲁棒 —— 几乎为水下场景写的最新工作

- **MEMBOT: Memory-Based Robot in Intermittent POMDP（arXiv 2509.11225, 2025）[51]** ⭐⭐:
  专门处理 **intermittent sensor failures**(整个传感器模态在某段时间内丢失) —— 这就是 USBL!
  指出大多数 sequence model RL 假设连续传感,**MEMBOT 是少有的系统建模 sensor dropout 的工作**。
  对你"USBL 间歇 + DVL 漂移"是直接可借范式。
- **DreamerNav（Frontiers in Robotics 2025）[53]** ⭐：把 DreamerV3 用作 POMDP 导航,
  RSSM 学随机+确定性 latent dynamics,多模态(深度图 + 局部占据图)+ 课程训练。
  → "DreamerV3 当世界模型 + 部分可观测导航"在机器人圈刚开始,水下没人做。
- **Hierarchical Memory-Augmented Navigation (arXiv 2512.00592, 2025)[55]**：分层 + DTQN,
  显式建模 occlusion 和 visibility-constrained 场景。
- **KF state-space layers(arXiv 2409.16824)[52]**：见 §19,**专治高斯噪声观测**。
- **迁移点 / 服务**：
  - **MEMBOT 的 dropout 建模 → 直接迁** USBL 间歇丢失 + DVL 失效(survey 文档明确指出的 infra 缺口)。
  - **DreamerNav 范式 → 给 PINN 流场预测一个用作 world model 的工程模板**(和 §13 SafeDreamer 互补)。
- **风险**：最新工作不一定有可用代码,需要自己实现;但 idea 是 transferable 的。

---

## 24. v2.1 文献追加（编号 47–55）

**POMDP 记忆架构**
47. GTrXL: Stabilizing Transformers for RL. ICML 2020. arXiv 1910.06764.
52. Uncertainty Representations in State-Space Layers (KF) for RL under POMDPs. arXiv 2409.16824, 2024.

**Belief State POMDP RL**
48. DVRL: Deep Variational RL for POMDPs (particle filter belief). ICML 2018. arXiv 1806.02426.
49. SLAC: Stochastic Latent Actor-Critic. NeurIPS 2020. arXiv 1907.00953.
（POMDP inference + Deep RL with MCMC. Springer ML 2024. DOI 10.1007/s10994-024-06559-2）

**Asymmetric AC / Teacher-Student**
50. CTS: Concurrent Teacher-Student RL for Legged Locomotion. 2024. arXiv 2405.10830.
（L2T: Learn to Teach. arXiv 2402.06783, 2024）
（DreamWaQ: asymmetric AC for quadruped locomotion. 2023）

**POMDP Benchmark / 故障导航**
51. MEMBOT: Memory-Based Robot in Intermittent POMDP. arXiv 2509.11225, 2025.
53. DreamerNav: World-Model RL for POMDP Navigation. Frontiers Robot. AI 2025.
54. POPGym: Benchmarking Partially Observable RL. ICLR 2023 (OpenReview chDrutUTs0K).
55. Hierarchical Memory-Augmented Navigation under Partial Observability. arXiv 2512.00592, 2025.

---

## 25. v2.1 综合判断 —— POMDP 维度叠加

> POMDP 这一维加进来后,整合后的 top 推荐再次升级。

**最高 ROI(POMDP 维度新增)**:

1. **Asymmetric PPO + critic 用真值洋流 + actor 不用** ⭐⭐⭐：**几乎零代码改动**,
   把现在的 PPO 升级,立刻获得部分可观测训练的 sample 效率提升。这是 v2.1 给出的 **新增最高 ROI 推荐**,
   它跟 RMA[7] 是同一族但更轻,先做这个,再考虑升级到 CTS[50]。
2. **GRU + RecurrentPPO + 关 `observe_current` 真值** = POMDP 训练的默认起点(POPGym 实证最优)。
3. **MEMBOT[51] 的 intermittent sensor 建模** → 直接迁 USBL 间歇 + DVL 失效。

**整合后给三条线的"POMDP 升级版"路径**:

- **safe 线**: Part I §5 + Part II §11 RARL + §12 SRCPO + **Part III asymmetric critic**
  (critic 看真值洋流 + actor 不看 → safe 训练在 POMDP 下更稳)。
- **residual 线**: Part I §4 Transic + §1 RMA → **升级成 §21 CTS 同步师生**(单阶段更现代),
  privileged 训练 + DVL 历史估扰动条件 ξ。
- **PINN 线**: §1 Neural-Fly + **§23 DreamerNav 范式**(PINN 流场当 world model 一部分,
  和 SafeDreamer 互补) + §22 POPGym 协议评测。

**A-2 benchmark 升级**: 在原"扰动结构化"轴外, **新增"memory 难度轴"** (全状态 / 隐藏洋流 /
隐藏洋流+间歇传感) 对标 POPGym, 这是相对 GUARD/Safety-Gym 又一个明确差异化卖点。

立项前继续按 AGENTS.md §7 验证 + 独立查新。**特别地**,POMDP 这一族里同题工作密度大,
任何一个具体 idea 立项前必须再做一轮针对性查新(尤其 MEMBOT 这类 2025 新工作)。

---

## 18. v2.0 综合判断（叠加 Part I 的结论）

> ⚠️ **本节已被 §25 v2.1 综合判断（POMDP 维度叠加）扩展并部分覆盖**。
> 想看最新整合结论请直接读 §25; 本节保留以记录 v2.0 时点(POMDP 维度未引入)的判断,便于追溯。
>
> 两轮检索共 14 个方法族 / 46 条文献。给一个**整合后的优先级**:

**最高 ROI(都能直接服务现有 safe / residual / PINN 三条线)**:

1. **RMA[7] + DOB[18,22] + Neural-Fly[8]** 三件套 = "扰动观测器 v̂_c"枢纽模块。
   → 一次实现,同时喂 residual 门控、safe CBF、PINN 对照。**Part I 已结论,继续推荐。**
2. **SafeDreamer[39] + Raw2Drive[41] 的"privileged 双流对齐"范式** = PINN(物理) + RL(决策) 的标准
   桥梁,且开源。→ 给 PINN 线一个具体可借的工程模板。**Part II 新发现,价值高。**
3. **RARL[27] / Variational Adv. Training[28]** = 给 safe 线换叙事:从"约束违反率"换成
   "H-∞ 风格的最坏洋流鲁棒"。→ AUV 圈几乎没用过,差异化空间大。**Part II 新发现,价值高。**

**中等 ROI(在需要时再上)**:

4. **PLR⊥[5]** 自动洋流课程,替代手挑 preset(Part I)。
5. **C2IQL[34]** 给 safe 线开一个 offline 安全分支(Part II)。
6. **Spectral Risk[31] / SRCPO[32]** 给 safe 线一个 "罕见强洋流不能崩" 的新约束语义(Part II)。
7. **CoGHP[37] / HIRO[36]** 把 waypoint_nav 真分层化,高层选 subgoal、低层接 residual(Part II)。

**低优先级 / 备选(不要先碰)**:

- 自动驾驶端到端世界模型整套(WorldRFT 等):太重,先用 SafeDreamer 试水。
- 扩散 RL(AD-RRL、Diffusion Policy):AUV 域已有 Ocean Diviner 占,避免主创新点撞车。
- LLM 调参(略,Part I 已劝退)。

**整合后给三条线的具体最短路径**:

- **safe 线**:Part I §5 的 CBF-RL/DOB-CBF-RL + Part II §11 的 RARL(对抗扰动版)+ §12 的 SRCPO
  (Spectral risk 约束),三个角度互补,**写论文时可以"安全分析三视角"做一篇**。
- **residual 线**:Part I §4 的 Transic 门控 + §1 的 RMA 范式做扰动条件化输入,加 Part II §15
  的 CoGHP 把它放进分层(高层选 subgoal、低层 residual+PID),差异化清晰。
- **PINN 线**:Part I §1 Neural-Fly + Part II §13 SafeDreamer/Raw2Drive 双流对齐,
  把 PINN 流场预测当 privileged 信号,工程模板都现成。

立项前仍按 AGENTS.md §7 做最短可学性验证 + **每个具体子方向单独查新一轮**(吸取 survey
v1.0→v1.1 漏检 RiskRL 的教训)。

---

> **v2.0 注**：本节 §10 是 Part I 的结论，已被上方 §18 综合判断扩展并取代。保留供历史追溯。

## 10. 结论与最短落地路径（Part I，v1.0）

1. **对你三条现成线（safe/residual/PINN）**：§4/§5/§8 给了可直接对标的顶会工作，
   尤其 **Transic[12]（你的门控）**、**CBF-RL[16] / DOB-CBF-RL[18]（你的安全）**、
   **Neural-Fly[8]（你的 PINN/适应）**——写 related work 和找差异化时直接用。
2. **最高杠杆的一步**：实现一个**洋流扰动观测器 v̂_c**（§8），它同时喂 residual 门控、safe CBF、PINN 对照，
   并用 **RMA[7] 范式**（privileged 训练 + 历史估 context）把它做成可引用的标准模块。
   这把这轮检索直接落到你 `residual_rl/00` 已经想要、但没给实现路径的"扰动条件化输入 ξ"上。
3. **对 survey 主推的 A-2 benchmark**：照搬 **Safety-Gym 三指标[23] + Safety-Gymnasium 结构[24] +
   D4RL 归一化/划分[25]**，差异化对标 **GUARD** 的"agent 多样性 + 真实扰动"。
4. **对训练鲁棒性**：用 **PLR⊥[5]** 把手挑 preset 升级成洋流参数空间上的自动课程。
5. 立项前仍按 AGENTS.md §7 做最短可学性验证 + 独立查新（吸取 survey v1.0→v1.1 漏检 RiskRL 的教训）。
