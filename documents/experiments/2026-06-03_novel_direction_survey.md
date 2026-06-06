---
title: Gym-Ocean 新方向调研（排除 safe / residual / PINN）
version: 1.1.0
created: 2026-06-03
updated: 2026-06-03
author: Wang Zihao
status: draft
---

# Gym-Ocean 新方向调研（排除 safe / residual / PINN）

> 本文档是一份**完整调研**，不是替你拍方向。目标：基于 2025–2026 真实文献 +
> 仓库真实能力，系统地铺开"在 safe-RL / residual-RL / PINN 三条线之外，
> 还能做什么"，并对每个候选方向给**诚实的新颖性 / 可行性 / infra 缺口**判断。
> 风格对齐 `documents/residual_rl/00_research_planning.md`：可以 claim 什么、
> 不能 claim 什么，都写清楚。

> **v1.1 二次核验修正（2026-06-03）**：对 v1.0 头号推荐 A-1（主动定位 RL）做了
> 针对性查新，**结论被推翻**——"when to localize" 这个主动定位 RL 问题 2024 年已被
> RiskRL（arXiv 2411.02788，含开源代码）和 When-to-Localize POMDP（arXiv 2411.08281）做过，
> 且其 risk-constrained 形式本质就是 constrained RL（= 用户已在做的 safe-RL）。
> 因此 A-1 由"⭐最推荐"**降级**，A-2（benchmark）上升为主推；并新增一条**诚实的元判断**：
> AUV-RL 在 2025–2026 已高度拥挤，"单点奇招式新颖"很难，防御性产出靠 benchmark + "首个
> 系统性研究 X@洋流结构化设定"的应用稿框架。详见 §2.3、§3、§4 的修正标注。

## 0. 约束与方法

**硬约束（用户指定，已在做，本文不再考虑）**：

- Safe RL（多约束 / CBF / Lagrangian / 自研 SafePPO/HPSPPO/APPO/ASBAC）
- Residual RL（加性残差 + 门控，`envs/wrappers/residual/`）
- PINN（`algorithms/pinn`，含 PINN 流场建模 / 动力学）

**调研方法**：

1. 只读盘点 gym_ocean 真实能力（洋流场 / 传感器 / 能量 / 任务 / 车辆 / 缺口）。
2. 检索 6 个主题的 2025–2026 文献，区分"已饱和"与"真实空白"。
3. 交叉 "仓库护城河 × 文献空白"，排除三条已占用线，分层给候选方向。

**一句话结论（v1.1 修正后）**：经过两轮检索，**"借流 / 能量最优导航""羽流追踪"
"主动定位 RL"都比直觉上更卷**——分别被 glider 社区、plume 社区、以及 RiskRL/CC-POMCP
"when to localize" 工作占了。**AUV-RL 在 2025–2026 已高度拥挤，靠"单点奇招"博新颖很难。**
现实里最防御得住的两条路是：**(A) 一个轻量、洋流结构化的"扰动感知"AUV-RL benchmark**
（防御性来自"构造即贡献"，不靠新算法），以及 **(B) 把某个子问题做成"首个在 AUV 洋流
结构化设定下的系统性研究"**（应用稿框架，正是你 residual_rl/00 的定位方式）。
下文给逐条依据与被证伪的痕迹。

---

## 1. 仓库能力盘点摘要（可行性依据）

完整盘点见本次会话子代理输出，这里只留对"选方向"有决定性的结论。

### 1.1 真正的护城河（别人少有的）

| 资产 | 状态 | 关键证据 |
|---|---|---|
| 多尺度**解析**洋流场：mean(深度衰减+潮汐 M2+OU) + eddy(Rankine/Lamb-Oseen/Gaussian 多涡叠加) + turbulence(3D OU) | 已实现 | `environment/current/{current,components/*}.py` |
| 涡旋是**空间分布场**（随 x,y,z 变） | 已实现 | `eddy_field.py` `get_velocity()` |
| 4 款车辆动力学 + 统一工厂 | 已实现（接口部分统一） | `vehicles/__init__.py` create_vehicle |
| DVL / USBL / FLS 三传感器 + 噪声模型 | 已实现 | `envs/components/observation/{dvl,usbl,fls}.py` |
| 真值洋流可进 / 可关观测（`observe_current`） | 已实现 | `config/_core/config.py`、`observation_utils.py` |
| 能耗与相对速度耦合（顶流费能、顺流省能） | 部分实现（车辆层耦合，监视器层启发式） | `vehicles/ntnu/ntnu_actuators.py`、`envs/components/energy_monitor.py` |
| 程序化 + GEBCO 地形、FLS 与地形 ray cast | 已实现 | `environment/terrain/*`、`fls.py` |
| 10 个单 AUV 任务（含 tidal_nav 真用潮流、data_collection 信息采样、target_tracking 动目标） | 已实现 | `envs/*` |

### 1.2 决定性的能力缺口（做某些方向必须先补 infra）

| 缺口 | 影响哪些方向 |
|---|---|
| **标量 / 羽流 / 浓度场 + 平流输运 + 浓度传感器**：整条链缺失 | 羽流追踪 / 源头搜索 |
| **POMDP 完整链**：无传感器**延迟 / 随机丢包 / DVL 失效**；无"洋流估计器"（只有真值或关掉）；USBL 丢失只是几何超距 | 主动定位 / 部分可观测 |
| **无"感知动作"**：没有"上浮取 GPS / 触发 USBL beacon"这类主动获取信息的动作 | 主动定位 / 主动感知 |
| **多智能体**：纯单 AUV，无编队 / 通信 | 多 AUV 协同（本文判定不做） |
| **涡旋时变漂移**：`dynamic=True` 只有配置没实现 | 动态涡旋利用 |
| 车辆动作空间维数 / 语义差异大（3 vs 8 通道），跨车迁移需映射层 | 跨车辆迁移 |

---

## 2. 文献 landscape（2025–2026，按主题）

每个主题标注：**已饱和度** + "已做什么 / 没做什么"。

### 2.1 洋流扰动下的 AUV 控制 / 运动规划 —— 已高度饱和

- 综述两篇已系统覆盖 motion control / planning / multi-AUV：
  *RL Applications in UUVs: A Review*（JMSA 2025, DOI 10.1007/s11804-025-00723-3）；
  *RL approaches in the motion systems of AUVs*（Ocean Engineering 2025, S014111872500269X）。
- 把"实时洋流信息喂进 state / value 网络"已有：RLBMPA-COI（Remote Sensing 15(12):3077）。
- 洋流扰动下 DRL 路径规划：Chu et al.（IEEE T-IV 8(1):108-120, 2023）。
- **判断**：纯"PPO/TD3/SAC 在洋流下做 path following / planning"已经没有新意，
  这正是用户旧 spectrum 文档"不够新颖"的根因。**不要再进这个主题。**

### 2.2 借流 / 能量最优路径规划 —— 比直觉更卷（主要在 glider 社区）

- *RL-OCF-PP*（Ocean Engineering 2026, S0029801826005706）：明确 claim
  "proactive exploitation of favorable currents"，用 SAC + 洋流预报做长航程节能规划。
- GALE（arXiv 2602.19315, 2026）：glider 在每次上浮时用 MCTS 在线重规划，强调洋流预报不确定性。
- Subramani et al.（arXiv 2109.00857）：随机动态流场里的最优路径（含 net energy with harvesting）。
- 能量感知反馈规划 LRAUV（NSF par 10282236）：belief space + 洋流预报模型。
- UG 轨迹跟踪 experience-breeding actor-critic（S0019057821006467）。
- **判断**：**"利用洋流省能"这个 narrative 已被 claim 多次**，尤其在 glider（浮力驱动、
  低速、全局预报、上浮式 MDP）。gym_ocean 想进必须**锐化差异**：推进式 AUV、**局部
  传感无全局预报**、**中尺度涡旋**结构、end-to-end。差异存在但不大，**中等新颖、偏卷**。

### 2.3 部分可观测 / 声学导航 / 主动定位 —— ⚠️ v1.0 误判为空白，二次核验已推翻

> **v1.1 修正**：v1.0 在此处 claim "end-to-end RL 主动定位是真空白"，并据此把 A-1 列为
> 头号推荐。针对性查新后**该 claim 被推翻**，证据如下。

- **RiskRL（arXiv 2411.02788, 2024，"When to Localize? A Risk-Constrained RL Approach"）**：
  这正是"主动定位即 RL"——水下机器人在"上浮定位 vs 继续搜索"间权衡，用
  **particle filter + recurrent SAC + move/localize 动作 + 失败概率约束**学策略，
  **且开源**（github raaslab/when-to-localize-riskrl）。**与 v1.0 设想的 A-1 高度同题。**
- **When to Localize?: A POMDP Approach（arXiv 2411.08281, SSRR 2024）**：同一问题的
  CC-POMCP 版本，明确是 AUV 上浮取 GPS、dead-reckoning 漂移、surfacing 有碰撞风险的场景。
- **Beacon Selection MARL（JMSE 14(3):262, 2026）**：RL（TD3/SAC/MADDPG）做水下定位的
  beacon 选择 + 发射功率分配，MDP，多目标 reward（定位误差 + 能耗 + CRLB），含声速梯度。
- **FIM + RL USV-AUV（arXiv 2504.14894, 2025）**：信息感知（Fisher 信息矩阵）路径规划
  降低 AUV 定位误差，RL + FIM 联合。
- GE-D3QN（JMSE 13(5):865, 2025）：多 AUV 自适应观测 POMDP（GRU + D3QN）。
- 通用主动感知 RL 是成熟领域：APPLE（arXiv 2505.06182, 2025）等把 active perception
  统一建成 POMDP + RL（SAC/PPO）。
- **修正后判断**：**"主动定位 / sensing-as-action 的 RL 版本并非空白，2024 年已被 RiskRL
  做过同题。** 而且 RiskRL 的 risk-constrained 形式本质是 **constrained RL = 用户已在做的
  safe-RL**——A-1 会一半撞 RiskRL、一半塌回 safe 线。gym_ocean 仅剩的差异化空间很窄
  （连续 6-DOF 控制 + 真实声学量测 USBL range/bearing + **洋流导致 DVL 对水速度↔对地位移
  偏差的 dead-reckoning 物理耦合**），**只够支撑"应用/场景特化"叙事，不够支撑"方法空白"叙事**。

### 2.4 羽流追踪 / 源头搜索 —— 已饱和 + 需要新 infra

- CPT 化学羽流追踪 DDQN/DDPG（JMSE 11(2):366, 2023，含层流/湍流）。
- 地下油羽流源头搜索 DDQN（Robotics 13(9):132, 2024，对比 lawnmower）。
- Douro 河口羽流长期测绘 MARL（arXiv 2510.03534, 2025，GPR + 多头 DQN，能量感知）。
- **判断**：单体 DRL 羽流追踪**已做透**；多体也有。且 gym_ocean **完全没有标量场**
  （要新建 `environment/scalar/` + 平流扩散 + 浓度传感器 + 新任务）。
  差异点只剩"羽流被结构化中尺度涡旋平流"——有点意思但 **infra 成本高 + 基础题已卷**，
  **优先级低**，除非想要一个"好看的任务 demo"。

### 2.5 AUV-RL benchmark / 仿真平台 —— 有明确空白，但高保真侧竞争激烈 ⭐(差异化)

- URoBench / 水下仿真综述（arXiv 2504.06245, 2025）明确写：
  "the absence of a standardized simulation framework for underwater RL hampers
  reproducibility and benchmarking"。
- 但高保真侧已经很挤：**HoloOcean**（UE，pip 装，真实声呐/传感）、
  **OceanGym**（arXiv 2509.26536, UE5.3, embodied agent benchmark, 2025-12 才加洋流）、
  **MarineGym**（arXiv 2503.09203, GPU 加速 + DR toolkit + baselines, 2025）、
  Project DAVE / Stonefish / UNav-Sim。
- **判断**：**不能在"保真度 / 画面 / 感知"上拼**——拼不过 UE 系。但这些平台的洋流要么
  没有要么是后加的、非结构化的，且偏 perception/vision。gym_ocean 的**差异化生态位很清晰**：
  **CPU 快、解析多尺度结构化洋流、多车辆、自带 safe/residual 接口、面向"扰动结构化控制"
  而非视觉感知**。可作为"轻量、扰动结构化的 AUV-RL benchmark"与 HoloOcean 系**互补而非竞争**。
  **最快出活、可成为你其它论文的自引地基**；风险是 benchmark 论文要有人用才有影响力。

### 2.6 环境感知 / 元学习 / 快速适应 —— 与 PINN/LLM 重叠，回避

- *Make Your AUV Adaptive*（arXiv 2506.15082, 2025）：用 **PINN** 流场网络把
  velocity/pressure 嵌进 state space + **LLM** 结构协同优化。
- LLM-Enhanced S-Surface 控制器（arXiv 2503.00527, 2025）：LLM 调控制器/奖励参数。
- **判断**：这条线一头撞 **PINN**（用户在做）、一头撞 LLM（卷且重）。**回避。**

---

## 3. moat × gap 交叉的候选方向（分层 + 诚实评估）

排除 safe / residual / PINN 后，按 (新颖度 × 可行度 × 与护城河契合度) 排序。

### Tier A —— 防御性最强（推荐重点考虑）

> **v1.1 修正**：原 A-1（主动定位 RL）因 §2.3 的查新被推翻，已降到 Tier B。
> 现 Tier A 只保留 A-2，因为它的贡献来自"构造即贡献"，不依赖"方法空白"这种易被证伪的前提。

#### A-2：轻量、洋流结构化的"扰动感知"AUV-RL benchmark ⭐ 现主推、最快出活

- **研究问题**：给社区一个**可复现、CPU 快、洋流物理结构化**的 AUV-RL 基准，
  填 URoBench 指出的"无标准 RL 基准"空白，定位与 HoloOcean/OceanGym/MarineGym **互补**。
- **为什么新颖（对照文献）**：高保真平台都偏 perception/vision，洋流要么无要么非结构化、后加；
  没有一个平台主打"**解析多尺度结构化洋流（mean+eddy+turbulence）+ 多车辆 + 自带
  safe/residual 接口 + 扰动分级 preset**"。差异化生态位清晰。
- **moat 怎么用**：几乎 100% 复用现有实现，主要工作是**标准化任务/接口 + 跑 baseline 分数
  + 扰动分级评测协议 + 文档**。
- **需要补的 infra**：低。统一观测/动作约定（4 车动作维不齐需映射层）、固定评测种子表、
  baseline 跑分（PPO/SAC/TD3）、可能补 leaderboard 脚本。
- **可行性 / 风险**：**最低 infra、最快出活**；风险是 benchmark 影响力依赖采用率。
- **目标 venue**：SoftwareX / Ocean Engineering(tools) / 会议 datasets&benchmarks track / workshop。
- **战略价值**：**成为 safe/residual/PINN 三条线的共同自引地基**，反过来加固其它论文。

### Tier B —— 可做但偏卷或 infra 偏重（次选）

#### B-0：洋流耦合 dead-reckoning 下的主动定位（原 A-1，已降级）

- **现状**：核心问题（"when to localize"）已被 RiskRL（arXiv 2411.02788）做过，
  且其 risk-constrained 形式 = constrained RL，与用户 safe 线重叠。**方法空白叙事不成立。**
- **仅剩的差异化（要做就只能这样定位）**：不强调"主动定位新方法"，而强调
  **"洋流导致 DVL 对水速度与对地位移系统性偏差 → dead-reckoning 漂移"这一水下特有耦合下，
  连续 6-DOF 控制 + 真实声学量测（USBL range/bearing）的 RL 场景特化研究**；
  且**绝不**用 risk-constrained 框，否则塌回 safe-RL。
- **infra**：传感器 delay/dropout/DVL 失效 + 感知动作维 + recurrent 策略；中等。
- **判断**：新颖度被砍到中低，infra 又不轻，**性价比低于 A-2**；除非你特别想要"声学导航"
  这个 application 标签，否则不优先。venue：Ocean Engineering / IEEE JOE。

#### B-1：局部中尺度涡旋利用的能量最优推进式 AUV 导航

- **差异点**：相对 glider 全局预报路由（RL-OCF-PP / GALE），强调**推进式 AUV + 仅局部
  洋流观测（无全局预报）+ 中尺度涡旋结构 + end-to-end**。需要补**涡旋时变漂移**（现在没实现）
  才能让"动态涡旋利用"成立。
- **风险**：narrative 已被 glider 社区 claim 多次，必须把差异写得很硬；中等新颖、偏卷。
- **venue**：Ocean Engineering / Applied Ocean Research。

#### B-2：结构化涡旋平流下的羽流追踪 / 源头搜索

- **差异点**：羽流被 gym_ocean 的中尺度涡旋平流（多数 plume 工作用简单 filament/Gaussian）。
- **风险**：单体 DRL 羽流追踪已饱和（2023 起）；且**需要新建整条标量场 infra**。
  infra 成本高 + 基础题卷，**优先级低**，适合作为"亮眼任务 demo"而非主攻。
- **venue**：JMSE / Ocean Engineering。

### Tier C —— 本次明确建议不做

| 方向 | 不做的理由 |
|---|---|
| 多 AUV / 协同 MARL | 无多体 infra；MARL 论文已多（ASMA arXiv 2404.13654、Douro arXiv 2510.03534） |
| 环境感知 flow-embedding / 元学习 / LLM 调参 | 撞 PINN（在做）+ 撞 LLM（卷、重）（arXiv 2506.15082、2503.00527） |
| 通用域随机化 / 泛化鲁棒 | 旧 spectrum A3，已饱和，"套已知方法" |
| 纯洋流下 path following / planning DRL | 综述已覆盖，零新意 |

---

## 4. 诚实判断与推荐排序（v1.1 修正后）

**先承认一个被验证打脸的事实**：v1.0 把"主动定位 RL"当成头号空白，二次查新发现 RiskRL
（2024）已做同题且开源。这件事本身给出最重要的元判断——

> **AUV-RL 2025–2026 已高度拥挤，"找一个还没人做的聪明方向"这条路本身风险很高：
> 你以为的空白，很可能只是没检索到。** 因此推荐策略从"赌新颖"转向"赌防御性"。

按"防御性 × 产出速度 × 与护城河契合"重排：

1. **A-2（benchmark）= 现第一推荐。** 贡献是"构造即贡献"，不依赖"方法没人做过"这种
   易被证伪的前提；最快出活；能当 safe/residual/PINN 三条线的共同自引地基。
   唯一风险是采用率（影响力慢热），但**对"本月要交付"的现实约束，这是最稳的一篇**。
2. **任一子问题，用"首个在 AUV 洋流结构化设定下的系统性研究"框架做**（正是你
   residual_rl/00 的定位）。不 claim 新算法，claim 系统性实证 + 水下特化。B-0 / B-1 都能套这个壳，
   但要先去重（B-0 对 RiskRL，B-1 对 glider 社区），把差异写到审稿人挑不出"这不就是 X 吗"。
3. **B-0（主动定位）/ B-1（涡旋借流）/ B-2（羽流）= 备选**，且都需要先做去重 + 补 infra：
   B-0 砍掉 risk-constrained 框以免塌回 safe；B-1 先实现涡旋漂移并锐化 vs glider；B-2 先建标量场。
4. **不要**再碰 Tier C。

> 注意纪律（AGENTS.md §7）：以上都还是**方向假设**，不是结论。任何一条真正动手前，
> 先按 `env-iteration` 做最短验证（能 step / 有学习信号 / 短训练出非零 success），
> 多 seed 起步，不要单 seed 下结论。**并且：正式立项前对目标方向再做一轮独立查新，
> 别重蹈 v1.0 把 RiskRL 漏检的覆辙。**

---

## 5. 参考文献（真实可核验）

**综述 / 控制 under current（饱和侧）**
1. RL Applications in UUVs: A Review. JMSA 2025. DOI 10.1007/s11804-025-00723-3.
2. RL approaches in the motion systems of AUVs (Review). Ocean Engineering 2025. PII S014111872500269X.
3. RLBMPA-COI: Comprehensive Ocean Information-Enabled AUV Motion Planning. Remote Sensing 15(12):3077.
4. Chu et al. Path Planning Based on DRL for AUVs Under Ocean Current Disturbance. IEEE T-IV 8(1):108-120, 2023.

**借流 / 能量最优（glider 为主，偏卷）**
5. RL-OCF-PP (SEN-SAC-LrD): RL path planning for UGs using ocean current forecasts. Ocean Engineering 2026. PII S0029801826005706.
6. GALE: Online Navigation Planning for Long-term Autonomous Operation of Underwater Gliders. arXiv 2602.19315, 2026.
7. Subramani et al. Optimal Path Planning of Marine Vehicles in Stochastic Dynamic Ocean Flows (GPU). arXiv 2109.00857.
8. Towards Energy-Aware Feedback Planning for Long-Range AUVs. NSF par 10282236.
9. UG linear trajectory tracking: experience breeding actor-critic. PII S0019057821006467.

**部分可观测 / 主动定位（v1.1 核验：非空白，已做同题）**
10. **RiskRL: When to Localize? A Risk-Constrained RL Approach. arXiv 2411.02788, 2024**（开源 github raaslab/when-to-localize-riskrl；与原 A-1 高度同题）。
11. When to Localize?: A POMDP Approach (CC-POMCP). arXiv 2411.08281, IEEE SSRR 2024.
12. Energy-Efficient MARL for Adaptive Beacon Selection in AUV Localization. JMSE 14(3):262, 2026.
13. FIM + RL-based USV-AUV Collaborative System (information-aware localization). arXiv 2504.14894, 2025.
14. APPLE: Toward General Active Perception via Reinforcement Learning. arXiv 2505.06182, 2025.
15. GE-D3QN: Adaptive Observation Strategies for Multi-AUVs (POMDP). JMSE 13(5):865, 2025.
16. Belief-state deep RL (decoupled belief modeling + VAE). OpenReview 4IzEmHLono.
17. ND ROAR Lab — Active perception POMDP in belief space (GPS surfacing + USBL energy, A*). sites.nd.edu/roarlab/underwater-vehicle-navigation, 2025.

**羽流 / 源头搜索（饱和侧）**
18. AUV Chemical Plume Tracing via DRL (DDQN/DDPG). JMSE 11(2):366, 2023.
19. Adaptive Path Planning for Subsurface Plume Tracing (DDQN). Robotics 13(9):132, 2024.
20. Long-Term Mapping of the Douro River Plume with MARL. arXiv 2510.03534, 2025.
21. Multi-AUV Cooperative Multi-Target Tracking (MARL, ASMA). arXiv 2404.13654, 2024.

**benchmark / 仿真平台（差异化侧）**
22. URoBench / underwater simulators review. arXiv 2504.06245, 2025.
23. MarineGym: GPU-accelerated underwater RL platform. arXiv 2503.09203, 2025.
24. OceanGym: Benchmark Environment for Underwater Embodied Agents. arXiv 2509.26536, 2025; github OceanGPT/OceanGym.
25. HoloOcean (high-fidelity marine sim). github byu-holoocean/HoloOcean.

**环境感知 / 元学习 / LLM（回避侧）**
26. Make Your AUV Adaptive: Environment-Aware RL (PINN flow embedding + LLM). arXiv 2506.15082, 2025.
27. Never too Prim to Swim: LLM-Enhanced RL Adaptive S-Surface Controller. arXiv 2503.00527, 2025.

**安全侧（与用户 safe 线相邻，记录备查）**
28. Autonomous Navigation via Safe RL + ADRC (TD3+CBF+QP). JMSE 14(5):425, 2026.

---

## 6. 后续衔接

- 本文件是方向调研入口（`documents/experiments/`，日期前缀，遵守 AGENTS.md §8）。
- 若锁定 A-2（主推）：先定标准化任务集 / 评测协议 / baseline 分数表，再补统一动作映射层；
  调研 OceanGym/MarineGym/HoloOcean 的接口与评测协议，把"差异化生态位"写进 related work。
- 若仍想做 B-0（主动定位）：**先精读 RiskRL（arXiv 2411.02788）及其代码**，明确划清差异，
  砍掉 risk-constrained 框（避免塌回 safe），再写 infra 增量清单。
- 落方法稿时，对标 §2/§3 中的具体文献写"可以 claim / 不能 claim"，沿用 residual_rl/00 的诚实风格。
- **教训留痕**：v1.0→v1.1 的推翻说明"凭印象判断空白"不可靠；任何方向立项前必须独立查新一轮。
