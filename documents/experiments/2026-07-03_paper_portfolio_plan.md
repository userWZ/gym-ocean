---
title: Gym-Ocean 论文群规划（核心三篇自引链 + 扩展方向）
version: 2.0.0
created: 2026-07-03
updated: 2026-07-03
author: Wang Zihao
status: draft
---

# Gym-Ocean 论文群规划（核心三篇自引链 + 扩展方向）

> **v2.0 修订说明（2026-07-03）**：合并三路并行查新的结论——
> ① AUV-RL 文献空白查新（确认饱和清单 + P2 防御性上升 + UED 确认空白 + AoI-MDP 占位声学延迟）；
> ② 跨领域方法迁移查新（方法库 v2.1 未覆盖的 HiP-MDP、in-context RL、现代 off-policy 三个新方向）；
> ③ 仓库能力挖掘（benchmark 就绪度远超 survey 预估，P1 工作量大幅下调；5 个"仓库已支持大半"
> 的低成本候选，经防御性判断部分归为 P1 章节而非独立论文）。
> 冲突处一律取更保守（更饱和）的判断。骨架不变：核心三篇自引链 P1/P2/P3 + 扩展方向，
> 每篇标"能 claim / 不能 claim / 立项前必查新"。新增 §7"明确不立项清单"。

> 本文是上游文档的**复合产物**，把方向调研收敛成可执行的论文组合：
>
> - `2026-06-03_novel_direction_survey.md`（新颖性判断、A-2 主推、"赌防御性不赌新颖"元判断）
> - `2026-06-03_referenceable_methods_library.md`（55 条顶会方法 × 迁移点，v2.1 含 POMDP 专项）
> - `2025-12-06_paper_direction_spectrum_evaluation.md`（旧方向谱，只当**基础设施可行性地图**用）
> - 本次三路并行查新（2026-07-03，结论已并入正文相应小节）
>
> **用户已拍板的约束**：
>
> 1. **scope = 协同复用**：论文群以新方向为主，模块 / 接口允许喂 safe / residual / PINN 三条已有线。
> 2. **核心第三篇 = 对抗最坏洋流鲁棒导航（RARL 路线）**。
> 3. **节奏 = 并行长线**，本文给依赖关系而非硬时间表。
> 4. **篇数放开**：核心链之外列扩展方向。
>
> 所有条目都是**方向假设**，不是结论（AGENTS.md §7：单 seed 不下结论、立项前独立查新）。

---

## 0. 一页总览

### 0.1 组合逻辑

AUV-RL 2025–2026 已高度拥挤（survey v1.1 元判断，本次查新再次确认），策略从"赌单点新颖"
转向"赌防御性"：

- **构造即贡献**（benchmark / dataset）：不依赖"没人做过"这种易被证伪的前提。
- **顶会方法 × 洋流结构化设定的首个系统性研究**（应用稿框架）：不 claim 新算法，
  claim 系统性实证 + 水下特化。
- **护城河复用**：解析多尺度结构化洋流（mean+eddy+turbulence）、ground-truth 洋流真值、
  天然 POMDP（无 GPS / USBL 间歇 / DVL 漂移 / 洋流未观测）、4 款车辆动力学。
- **v2.0 新增**：仓库就绪度本身就是护城河的一部分——10 任务 matrix、~97 个 YAML preset、
  多 seed 聚合（反 cherry-pick）、classical baseline、三节点远程 GPU，
  这些让"构造即贡献"类论文的边际成本远低于 survey 预估。

### 0.2 论文清单（v2.0 重排）

| 编号 | 题目方向 | 类型 | 防御性来源 | infra 增量 | 状态 |
|---|---|---|---|---|---|
| **P1** | 扰动结构 × 记忆双轴的轻量 AUV-RL benchmark | 核心·地基 | 构造即贡献 + 生态位查新确认未被侵占 | **极低**（v2.0 下调） | 主推·第一优先 |
| **P2** | 洋流真值 privileged 训练 → 传感部署的系统性研究 | 核心·方法 | 护城河独占 + 首个系统性 + ICML 2026 理论工具刚出 | 中（过渡实验可立即开跑） | 主推·防御性上升 |
| **P3** | 对抗最坏洋流的鲁棒导航（RARL 路线） | 核心·方法 | AUV 圈几乎无人用 | 中低 | 已拍板 |
| E1 | 现代 off-policy 实证：BRO/SimBa/TD7/CrossQ @ 结构化洋流 | 扩展·实证 | 首个系统性 + 成本最低 | 低 | **先做**（管线反哺全线） |
| E2 | 洋流参数空间的自动课程（UED / PLR⊥） | 扩展·方法 | **查新确认无人占位** | 低 | 候选·防御性上升 |
| E3 | HiP-MDP / 非平稳 RL @ 结构化时变洋流 | 扩展·方法 | 首个系统性（与 RMA 互补） | 中（需涡旋时变漂移） | 候选·新增 |
| E4 | In-context RL（AMAGO）："第四种适应范式" | 扩展·方法 | 与 P2 同台对决的增量 | 中（算力高） | 候选·新增 |
| E5 | 跨车辆 / 多 embodiment 的 AUV 策略迁移 | 扩展 | 4 车辆独占 | 中高（策略映射） | 候选 |
| E6 | 分层 waypoint 导航（高层 subgoal + 低层跟踪） | 扩展 | AUV 域少见 + 接 residual | 中 | 候选·最低优先 |
| N1 | AUV-Minari：结构化洋流下的 offline RL 数据集 | 净新·构造 | 构造即贡献 | 低（依赖 P1） | 候选 |
| N2 | 世界模型 RL @ 结构化洋流首个系统性评测 | 净新·实证 | 首个系统性 | 中低（依赖 P1） | 候选 |
| N3 | 涡旋借流·能量最优导航（原 B-1，含 tidal_nav ablation 低成本首阶段） | 备选 | 差异化 vs glider（查新维持"半空白可做"） | 分阶段 | 备选 |
| N4 | 水下数据采集调度 data mule（data_collection 任务） | 净新·应用 | 避开 plume 红海 + 环境已实现 | 低 | 候选·新增 |

**归入 P1 章节、不独立成文的仓库候选**（v2.0 判断）：USBL 动目标跟踪/软对接 × 洋流
（→ P1 任务集成员，结果突出可拆应用短文）、声呐地形跟踪 stress benchmark
（`stress_rough_clearance.yaml` → P1 的 paper-ready scenario）、声学延迟决策
（AoI-MDP 已占建模首发权 → 只当 P1 实验轴）、借流"知流 vs 不知流"对比
（→ P1 分析章节 + N3 的第一阶段证据）。

核心三篇（P1/P2/P3）构成**自引链**：P1 提供任务集 / 评测协议 / baseline 分数；
P2 / P3 在 P1 的轴上做方法研究并复用其评测协议；P2 的洋流估计模块和 P3 的对抗洋流
生成器反过来成为 P1 后续版本的组件，也能喂 safe / residual / PINN 三条已有线。
E1（off-policy 实证）升级的 baseline 库直接抬高 P1 和所有后续篇的对比基线。

### 0.3 与已有三条线的协同接口（scope=synergy 的具体化）

| 本文产物 | 喂给已有线的方式 |
|---|---|
| P1 的 reward/cost 分离协议 + safe 接口 | safe 线直接在 P1 上跑 SafePPO/HPSPPO/APPO/ASBAC，获得标准化对比场 |
| P2 的洋流估计模块 v̂_c（privileged 训练 + 历史估 context） | residual 线的门控输入 ξ；safe 线 DOB-CBF 的扰动估计；PINN 线的监督 / 对照 |
| P3 的对抗洋流生成器（对手策略） | safe 线的最坏情况压力测试；P1 的"adversarial 难度档" |
| P1 的统一动作映射层（4 车辆） | 所有线的跨车辆实验基础 |
| E1 升级的 off-policy baseline 库 | 全线（含 safe / residual）的对比基线换代 |

---

## 1. P1：扰动结构 × 记忆双轴的轻量 AUV-RL benchmark（核心·地基）

**来源**：survey A-2（现第一推荐）+ 方法库 §6（Safety-Gym 三指标 / Safety-Gymnasium /
D4RL 归一化）+ §22（POPGym 记忆难度轴）。吸收旧 spectrum 的 C2（多算法基准）、
A2（课程当难度档）、A3（域随机化当评测维度而非创新点）。

**v2.0 查新确认**：A-2 的互补生态位（轻量 / CPU / 扰动结构化 vs UE 系的保真 / 感知）
**未被侵占**，维持第一优先。

**研究问题**：给社区一个可复现、CPU 快、洋流物理结构化的 AUV-RL 基准，
填 URoBench 指出的"无标准水下 RL 基准"空白；与 HoloOcean / OceanGym / MarineGym
**互补而非竞争**（它们拼保真与感知，我们拼扰动结构与训练科学）。

**核心设计（难度轴，v2.0 依据仓库挖掘更新）**：

1. **扰动结构轴**：直接采用已实现的 6 档洋流 preset
   （calm / moderate / rough / rough_dynamic / eddy_rich / extreme_eddy）
   + `interpolate_difficulty` 连续插值；后续版本加 adversarial 档（P3 的对手生成）。
2. **可观测 / 感知退化轴**（对标 POPGym）：**仓库已可用**——
   `observe_components` / `observe_current` 开关 + DVL / USBL / FLS 噪声 preset
   直接构成"全状态 → 隐藏洋流 → 隐藏洋流 + 传感噪声"三档；
   第四档"USBL 间歇 / DVL dropout"依赖 P2 的 infra 增量（延迟 / 丢包注入仍缺失）。
3. **声学延迟实验轴**（v2.0 新增，降级使用）：AoI-MDP 已占"信息年龄 × 水声延迟"
   建模首发权，**不独立成文**，只作为 benchmark 的一个实验轴引用其建模。

**评测协议（照抄成熟模板，不自创）**：Safety-Gym 三指标（任务性能 / 约束满足 /
训练全程安全 regret）+ D4RL 归一化分数（random=0, expert=100）+ 训练/评估任务分离 +
固定评测种子表。

**baseline（v2.0 扩充）**：

- DRL：PPO / SAC / TD3 / RecurrentPPO（GRU），E1 完成后升级 BRO / SimBa / TD7 / CrossQ。
- **classical 对照**：`algorithms/baseline/classical/` 已有 PID / MPC / SMC / LQR——
  加"learning vs classical"对照轴，这是多数 RL benchmark 缺失、审稿人常要的维度。

**paper-ready 章节素材（v2.0 仓库挖掘归档）**：

- USBL 动目标跟踪 / 软对接 × 中尺度洋流：target_tracking + docking 环境和 robustness
  preset 已齐，作为任务集成员；若单独结果突出可拆一篇应用短文（Ocean Engineering）。
- 声呐地形跟踪 stress scenario：`stress_rough_clearance.yaml` 已是 paper-ready，
  作为"感知 × 地形"章节。
- 借流"知流 vs 不知流"ablation：tidal_nav 的 reward 层已显式编码 current-aligned
  efficiency，作为分析章节，同时给 N3 攒第一阶段证据。

**infra 增量（v2.0 大幅下调：极低）**：仓库挖掘确认 10 任务 matrix.yaml、~97 个 YAML
preset、`run_drl_benchmark.py`、`aggregate_seeds.py`（≥3 seed 聚合、反 cherry-pick）、
50 个测试文件、三节点远程 GPU 编排已全部就绪。**剩余工作 = 补跑 9 任务 matrix +
统一动作映射层（4 车动作维 3 vs 8）+ 任务集筛选冻结 + 写作**。
原估"3–4 周搭建"修正为"以补跑与写作为主"。

- **能 claim**：首个主打"解析结构化洋流 + 多车辆 + 扰动/感知退化双难度轴 +
  classical 对照 + safe/residual 接口"的轻量 AUV-RL 基准；CPU 可复现；
  与 GUARD 对标补"agent 多样性 + 真实扰动"。
- **不能 claim**：保真度 / 感知（拼不过 UE 系）；任何"新算法"；
  声学延迟的建模首发权（AoI-MDP 已占）。
- **立项前查新**：OceanGym / MarineGym 的后续版本是否加结构化洋流或 POMDP 轴
  （本次查新为否，投稿前再核验一轮）。
- **venue**：NeurIPS/ICLR D&B track、SoftwareX、Ocean Engineering (tools)。
- **风险**：影响力依赖采用率 → Gymnasium/Farama 生态对齐 + pip 安装降低门槛。

## 2. P2：洋流真值 privileged 训练 → 传感部署（核心·方法）

**来源**：方法库 §21（asymmetric AC / CTS[50] / RMA[7]）+ §19（GRU 默认、KF state-space
layers[52]）+ §23（MEMBOT[51] 间歇传感）。吸收旧 spectrum 的 P2（声呐导航 POMDP）、
E2（湍流鲁棒）并收敛：不做泛 POMDP，只做"洋流真值怎么用"这一问。

**v2.0 查新结论：防御性上升** ⭐——ICML 2026 刚出 **"Informed Asymmetric
Actor-Critic"**，为 privileged / asymmetric 训练补上了理论工具，但**水下 / 洋流设定的
系统性研究无人占位**，而这正中 `observe_current` + ground-truth 解析洋流场的护城河。
新理论工具的出现意味着：① 本篇可以直接引用其理论框架，把"系统性实证"架在更硬的
理论地基上；② 该领域热度在上升，占位窗口有限，P2 的优先级相应提高。

**研究问题**：**首个在结构化洋流 + 水下传感（DVL/USBL 噪声、间歇）设定下，系统比较
privileged-to-proprioceptive 训练范式的工作**。

**实验矩阵（系统性实证，应用稿框架）**：

- 范式轴：blind PPO（下界）→ RecurrentPPO+GRU → asymmetric PPO（critic 吃真值流，
  引用 Informed Asymmetric AC 的理论条件）→ 两阶段 RMA → 单阶段 CTS →
  oracle（actor 也吃真值，上界）。E4（AMAGO）立项后可加第七列 in-context 适应。
- 观测轴：复用 P1 的感知退化轴。**v2.0 更新**：仓库挖掘确认
  `observe_components` / 传感噪声 preset 已可用——**过渡性部分可观测实验
  （全状态 / 隐藏洋流 / +噪声三档）不必等新 infra，可立即开跑 pilot**；
  只有"间歇 / dropout"档需要先补传感器延迟 / 丢包注入。
- 分析轴：学出的 context ẑ_t 与真值洋流参数的对齐度（解析场独有的可解释性卖点）。

**infra 增量**（中，但可分期）：传感器 delay / dropout / DVL 失效注入
（survey §1.2 缺口，反哺 P1 第四档）；privileged 编码器 + 历史编码器管线；CTS 复现。

- **能 claim**：首个系统性研究；洋流估计模块 v̂_c 作为可复用组件
  （喂 residual 门控 / safe DOB-CBF / PINN 对照——协同接口的核心）。
- **不能 claim**：privileged 范式本身的新颖性（RMA/CTS/Informed Asymmetric AC
  是别人的）；sim-to-real。
- **立项前查新**：privileged RL + underwater / marine 关键词的增量核验
  （本次查新确认无人占位，动手前再验一轮）；Informed Asymmetric AC 的后续引用链。
- **venue**：IEEE JOE / Ocean Engineering / RA-L。
- **风险**：结论可能是"asymmetric 就够了，CTS 增益小"——仍是合法结论，
  系统性比较的价值不依赖哪个范式赢。

## 3. P3：对抗最坏洋流的鲁棒导航——RARL 路线（核心·方法，已拍板）

**来源**：方法库 §11（RARL[27]、Variational Adversarial Training[28]、SA-MDP[29]）。
旧 spectrum A3（域适应/鲁棒性）的顶会升级版。

**研究问题**：把对手训练成"在物理合法范围内调洋流参数（mean 方向/强度、涡旋位置/强度、
turbulence 强度）使 AUV 失败"的策略，得到 H-∞ 风格的最坏情况鲁棒导航策略。
**AUV 圈几乎没人正经用 RARL**，且解析洋流的参数化天然给对手一个
**物理结构化、有界的动作空间**——这是对 RARL 已知痛点（对手动作空间无结构导致
over-pessimism）的天然缓解，是本篇最独特的卖点。

**设计要点**：

- 对手动作空间 = 洋流场参数的有界扰动（物理合法：流速上限、涡旋强度上限），
  不是任意状态噪声。
- 用 Variational Adversarial Training[28] 的分布式对手起步（比原始 minimax 稳）。
- 评测：在 P1 的扰动结构轴上测零样本迁移 + 对手找到的失败模式分析。
- 对比：domain randomization、手挑 rough preset、PLR⊥ 课程（E2 先行时互为对照组）。

**明确的边界纪律**：**不用 risk-constrained / CVaR 框架**——那会塌回 safe 线。
本篇叙事是 minimax 鲁棒性，不是约束满足。

- **能 claim**：首个把对抗扰动训练用于结构化洋流场参数空间的 AUV 导航研究；
  最坏洋流配置的实证刻画；对手即"自动最难 preset 生成器"（喂 P1 adversarial 档）。
- **不能 claim**：RARL / SA-MDP 方法新颖性；理论保证（除非做了额外工作）。
- **立项前查新**：adversarial RL + AUV / marine / ocean current 2025–2026 增量核验。
- **venue**：Ocean Engineering / IEEE JOE / RA-L；理论加强可试 L4DC。
- **风险**：minimax 训练不稳定 → 变分版起步 + 对手动作空间有界化缓解；
  3 seeds 验证训练稳定性后再铺矩阵。

---

## 4. 扩展方向（E 系列，v2.0 重排优先级）

### E1：现代 off-policy 实证——BRO / SimBa / TD7 / CrossQ @ 结构化洋流（新增，先做）⭐

- **来源**：第二路查新 Top 3 之三（BRO NeurIPS 2024 arXiv 2405.16158、SimBa ICLR 2025、
  TD7、CrossQ）。方法库 v2.1 未覆盖的 2024–2025 off-policy 换代工作。
- **研究问题**：全线 baseline 升级一代 + **"高 UTD（update-to-data ratio）在强结构化
  扰动下是否退化"**的洋流轴系统评估——这个问题在既有 off-policy 文献里没有
  物理结构化扰动的证据。
- **定位**：实证 / benchmark 稿；**成本最低、建议最先做**——升级的算法管线直接反哺
  P1 baseline 库、P2/P3 的对比基线和 safe / residual 线。
- **能 claim**：首个现代 off-policy 算法族在结构化洋流扰动下的系统评估。
  **不能 claim**：算法新颖性。
- **立项前查新**：BRO / SimBa 的后续是否已测强扰动 / 机器人扰动设定。
- **venue**：会议（ICRA/IROS）或 Ocean Engineering；也可并入 P1 的扩展版。

### E2：洋流参数空间的自动课程（UED / PLR⊥）

- **来源**：方法库 §2；旧 spectrum A2 的顶会升级。
- **v2.0 查新确认：真空白**——PLR⊥ / PAIRED 在 AUV 洋流参数空间**无人做**，
  防御性上升。且仓库的 6 档 preset + `interpolate_difficulty` 连续插值
  直接给了 UED 一个现成的参数化关卡空间，infra 增量比原估更低。
- **定位**：与 P3 形成"课程 vs 对抗"的天然对照组（两篇互引；
  界限写清——PLR⊥ 回放已见配置，RARL 对手生成新配置）。
- **能 claim**：首个 UED @ AUV 洋流参数空间；**不能 claim** UED 方法新颖性。
- **venue**：会议（ICRA/IROS）或 Ocean Engineering。

### E3：HiP-MDP / 非平稳 RL @ 结构化时变洋流（新增）

- **来源**：第二路查新 Top 3 之一（FANS-RL NeurIPS 2022、LILAC arXiv 2006.10701、
  HiP-POMDP arXiv 2411.01342、COSPA arXiv 2405.14114）。
- **研究问题**：洋流三层参数（mean / eddy / turbulence）天然是**结构化隐参数漂移**——
  做"首个 AUV 结构化时变洋流的 HiP-MDP 系统性研究"。与 RMA / P2 **互补而非重叠**：
  RMA 假设 episode 内准平稳，HiP-MDP 处理 episode 内漂移。
- **infra 前置**：**需要先实现涡旋时变漂移**（`dynamic=True` 只有配置没实现，
  survey §1.2 缺口）——该 infra 同时解锁 N3。
- **能 claim**：首个系统性研究 + 与 P2 的范式互补性分析。
  **不能 claim**：HiP-MDP 框架新颖性。
- **风险**：审稿人可能要求真实洋流数据佐证时变模型的合理性；
  涡旋漂移的物理参数化要站得住。
- **venue**：IEEE JOE / RA-L；方法性强可试 L4DC。

### E4：In-context RL（AMAGO）——"第四种适应范式"（新增）

- **来源**：第二路查新 Top 3 之二（AMAGO ICLR 2024 arXiv 2310.09971、
  AMAGO-2 NeurIPS 2024）。
- **研究问题**：把洋流 preset 当**未标注任务分布**，测 in-context RL 零样本进新流况的
  context 内适应；与 P2 的 RMA / asymmetric AC 同台对决，构成
  "blind / recurrent / privileged / in-context 四种适应范式"的完整对比。
- **定位**：P2 的增量篇或合并进 P2 的扩展版（视 P2 篇幅而定）。
- **风险**：算力需求高（transformer 长上下文）；**MarineFormer（arXiv 2410.13973）
  需先做差异化查新**——若其已覆盖水下 in-context 适应，本方向降级为 P2 的一列。
- **venue**：会议；或并入 P2。

### E5：跨车辆 / 多 embodiment 的 AUV 策略迁移

- **来源**：旧 spectrum A5 改 sim-to-sim；方法库 TD-MPC2[14]。
- **v2.0 更新**：仓库挖掘确认 4 车工厂 + action_spec 就绪，但**策略映射层是真实的
  中高工作量**（动作维 3 vs 8 的语义映射要过审稿人）——维持候选、不提前。
- **能 claim**：首个系统研究 AUV 间策略迁移 / 多 embodiment 联训。
  **不能 claim**：sim-to-real。
- **立项前查新**：cross-embodiment RL 2026 增量。

### E6：分层 waypoint 导航（高层 subgoal RL + 低层跟踪）

- **来源**：方法库 §15（HIRO[36] / CoGHP[37]）。
- **定位**：与 residual 线协同最深（低层用 residual+PID）；维持**最低优先**——
  HRL "假分层"是常见坑，先确认 waypoint_nav 真有时间尺度分离，
  且建议 residual 线出结果后再启动。

### 储备（不立项，记录在案）

- **ASID 主动流场辨识**（ICLR 2024 arXiv 2404.12308）："先测流再干活"的主动辨识范式，
  AUV 无人做，但工程重；等 P2 / E3 的洋流估计生态成熟后再评估。

---

## 5. 净新方向（N 系列）

### N1：AUV-Minari——结构化洋流下的 offline RL 数据集 ⭐

- **想法**：P1 + E1 的 baseline 训练自然产出 logged 轨迹（多车辆 × 多任务 × 多扰动档 ×
  多策略水平）。按 D4RL / Minari 规范整理成**首个 AUV offline RL 数据集**，
  附 IQL / CQL / C2IQL 跑分。
- **为什么防御**：又一个"构造即贡献"；D4RL 之于 MuJoCo 的角色在水下空缺；
  边际成本极低（数据是 P1/E1 副产品）；给 safe 线的 offline 分支（C2IQL）直接供数据。
- **能 claim**：首个结构化扰动下的水下 offline RL 数据集 + 基准分数。
  **不能 claim**：offline 算法新颖性。
- **立项前查新**：underwater / marine offline RL dataset 核验。
- **venue**：NeurIPS D&B / DMLR / SoftwareX。**依赖**：P1 冻结后启动。

### N2：世界模型 RL @ 结构化洋流的首个系统性评测

- **想法**：TD-MPC2 / DreamerV3 系在"物理结构化随机扰动 + 部分可观测"下的系统证据
  空缺。评测"world-model RL 能否学到洋流结构"：隐空间是否编码涡旋位置 / 流速
  （真值可查——解析场独有的分析）。
- **定位**：与 P2 互补（privileged 范式比较 vs model-based/model-free）；
  与 PINN 线天然接口。
- **风险**：world model 调试成本高；P2 出结果后评估是否值得。
- **venue**：会议（CoRL/ICLR workshop 起步）。

### N3：涡旋借流·能量最优导航（原 B-1，分阶段）

- **v2.0 查新**：维持"半空白可做"判断（无全局预报的借流导航，差异化 vs glider 社区）。
- **v2.0 分阶段设计**（仓库挖掘启用低成本首阶段）：
  - **第一阶段（低成本，随 P1 走）**：tidal_nav 的 reward 层已显式编码 current-aligned
    efficiency——先做"知流 vs 不知流"ablation，作为 P1 的分析章节攒证据。
  - **第二阶段（独立成文）**：推进式 AUV + 仅局部观测 + 中尺度涡旋 + end-to-end；
    **前置**：涡旋时变漂移 infra（与 E3 共享）+ P2 的洋流估计模块成熟
    （"先估流再借流"的故事）+ 对 glider 社区（RL-OCF-PP / GALE）的差异锐化查新。
- **venue**：Ocean Engineering / Applied Ocean Research。

### N4：水下数据采集调度 data mule（新增）

- **来源**：第三路仓库挖掘候选 c。data_collection 环境已实现 Poisson 缓冲 + 优先级 +
  overflow，matrix 轴已设计。
- **为什么防御**：**避开 plume / 源搜索红海**（survey 判死的 B-2 主题），
  "传感网 data mule 调度 × 结构化洋流"是另一个语义清晰、环境已就绪的应用生态位；
  工作量低。
- **能 claim**：结构化洋流下 AUV 数据采集调度的 DRL 系统研究（对比 TSP / 贪心类
  classical 调度 baseline）。**不能 claim**：调度理论新颖性。
- **立项前查新**：underwater data muling / DTN + RL 2025–2026（此方向本次查新
  未单独覆盖，立项前必须补一轮）。
- **venue**：Ocean Engineering / JMSE / 会议。

---

## 6. 依赖关系与并行编排（horizon=parallel，v2.0 更新）

```text
E1 off-policy 实证（成本最低，先做）──> 升级 baseline 库 ──> P1 / P2 / P3 / safe / residual
P1 benchmark ──┬──> P2 privileged（复用感知退化轴；反哺 dropout infra 给 P1 第四档）
               ├──> P3 RARL（复用扰动轴；反哺 adversarial 档给 P1）
               ├──> E2 UED 课程（复用 6 档 preset + interpolate_difficulty；与 P3 互为对照组）
               ├──> E5 跨车辆（复用动作映射层）
               ├──> N1 数据集（复用 baseline 轨迹，P1 冻结后启动）
               └──> N3 第一阶段（tidal_nav ablation 作为 P1 分析章节）
涡旋时变漂移 infra（一次实现）──> E3 HiP-MDP + N3 第二阶段
P2 ──> E4 in-context（第四范式对比）/ N2 世界模型 / N3 第二阶段（估流→借流）
P2.v̂_c ──> residual 门控 ξ / safe DOB-CBF / PINN 对照（协同接口）
P3.对手 ──> safe 线压力测试
```

并行原则：

1. **E1 与 P1 可立即并行启动**：E1 是管线升级，P1 以补跑 matrix 和写作为主
   （v2.0 就绪度修正后两者都不再有重 infra 前置）。
2. **P1 的任务集 / 评测协议先冻结**（公共依赖；冻结前其他篇只做查新和 pilot）。
3. P2 的过渡性实验（三档感知退化）**可立即开跑 pilot**，不等 dropout infra。
4. **涡旋时变漂移 infra 单独立项一次实现**，同时解锁 E3 和 N3 第二阶段。
5. E/N 系列每篇启动前单独走一轮独立查新 + AGENTS.md §7 最短可学性验证
   （能 step / 有学习信号 / 短训练非零 success，3 seeds 起）。
6. 远程 GPU：pilot 单 seed 探索 → winner 3 seeds 确认 → 铺矩阵，
   按 `documents/guides/10_experiment_execution_standard.md` 留痕。

## 7. 明确不立项清单（v2.0 新增，三路查新合并）

> 以下方向经查新确认饱和、撞车或首发权已被占，**不因"篇数放开"复活**。
> 保留在此供追溯，避免未来重复评估。

**文献查新确认饱和（第一路）**：

| 方向 | 不立项理由 |
|---|---|
| sim-to-real 实艇部署 | 饱和 + 无实艇资源 |
| 水下 VLA / foundation model | 饱和 + 算力体量不匹配 |
| 多 AUV / MARL | 饱和 + 无多体 infra（survey Tier C 维持） |
| 能量收集 + RL | 饱和 |
| 羽流追踪 / 涡旋追踪 / 源搜索 | 饱和 + 需整条标量场 infra（survey B-2 维持判死） |
| 声学延迟决策独立成文 | AoI-MDP 已占建模首发权 → 降级为 P1 实验轴 |

**跨领域方法：撞已有线或已被占，只当工具不立项（第二路）**：

| 方法 | 处置 |
|---|---|
| Hamiltonian / 物理结构世界模型 | 撞 PINN 线 → 归 PINN 当工具 |
| Conformal prediction + RL | 撞 safe 线 → 归 safe 当工具 |
| Flow matching / diffusion 策略 | 撞 Ocean Diviner（AUV 域已占）→ 不当主创新点 |
| Eureka 类 LLM reward 设计 | 换域复现，无防御性 |
| FNO 流场预报 + RL | 归 PINN 线 |

**survey Tier C 原有判死项（维持）**：纯洋流 path following / planning DRL、
通用域随机化、LLM 调参。

**infra 诚实边界（仍缺失，涉及的方向立项前先补）**：标量羽流场（不补——对应方向已判死）、
传感器延迟 / 丢包注入（P2 补）、感知动作（"上浮取 GPS"类，暂无方向需要）、
多智能体（不补）、涡旋时变漂移（E3 / N3 前置，单独立项实现）。

## 8. 全局纪律（每篇通用）

- **立项前独立查新**：任何一篇动手前针对性检索一轮增量，记录进该篇立项文档；
  "以为的空白可能只是没检索到"（survey v1.0 漏检 RiskRL 教训；
  本次三路查新的结论也有时效，动手时再验）。
- **claim 边界先写后做**：立项文档先写"能 claim / 不能 claim"，实验设计对着 claim 走。
- **P3 不碰 risk-constrained 框**，E/N 系列不与 safe / residual / PINN 的主创新点撞车
  （协同 = 复用模块，不 = 共享 claim）。
- **不进 §7 清单**：判死项不复活。
- 写论文时才启用 claim 级产物（`verified_results.jsonl` / audit），
  daily / pilot 只留 `RUN_NOTE.md` + `metrics.json`。
