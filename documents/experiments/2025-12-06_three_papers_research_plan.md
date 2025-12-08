# 基于 Gym-Ocean 的多论文研究规划（更新版）

> **生成日期**: 2025-12-06（更新版）  
> **分类**: 研究计划 / 论文规划  
> **状态**: 规划中  
> **说明**: 结合已有算法仓库 `/Users/wangzihao/Projects/auv/algorithms`（自研 SafePPO / HPSPPO / APPO / ASBAC 等），外部基线为 FOCOPS、PPOLag（需封装对接）；目标 6 个月内完成 3–4+ 篇论文的压缩计划。

---

## 🧠 现有算法梳理（/Users/wangzihao/Projects/auv/algorithms + 文档）

- `safe_ppo.py`：SafePPO（拉格朗日 + 安全 critic + cost 回报/优势 + constraint_threshold），含 `SafetyMonitor`，从 `info["constraints"]` 读取 `total_cost/any_violation`。  
- `hpsppo.py`：Hierarchical Priority Safe PPO，分层约束（优先级/权重）、预测性安全模块（轨迹预测 + safety_evaluator）、动态权重、多时间尺度优化，适合高难场景消融。设计细节参见 `CUSTOM_SAFE_RL_ALGORITHM_DESIGN.md`。  
- `appo.py`：APPO 具多层级自适应投影、动态投影半径、约束感知核、预测性投影等创新（文档 `APPO_ALGORITHM_DESIGN.md`）。  
- `asbac.py`：ASBAC 基于控制屏障函数，包含自适应屏障、QP 动作过滤、风险感知策略、协同优化（文档 `ASBAC_ALGORITHM_DESIGN.md`）。  
- 其他：`safety.py`（约束工具）、`wrappers.py`、`registry.py`、`base.py`。  
- **外部基线**：FOCOPS、PPOLag 为对比方法（非自研），需在本目录或独立模块封装，接口对齐现有 BaseAlgorithm / registry。

---

## 🎯 论文轨道与定位

- **轨道A：多任务多场景安全鲁棒基线**  
  PathFollowing / TrajectoryTracking / Hovering；Docking 精挑 1–2 场景。场景含强/时变洋流 + 复杂地形/窄通道 + 噪声/延迟。核心指标：安全保持率、违规率、轨迹/对接误差、能耗。
- **轨道B：安全策略迁移/终身学习**  
  PathFollowing 预训练安全策略 → Hovering / TrajectoryTracking / Docking，零样本 vs 少步微调，衡量安全保持率与样本效率；可加任务嵌入或蒸馏的消融。
- **轨道C：算法新意（以自研 APPO / HPSPPO / ASBAC / SafePPO 为主，FOCOPS/PPOLag 作为外部对照）**  
  叠加风险 critic、自适应乘子、Shielding/动作滤波；突出约束收敛速度与容错性；在时变流/狭通道/Docking 高难场景做消融，可选 MPC/backup 仅在少量场景验证。
- **轨道D（可选）：覆盖/巡检任务**  
  覆盖/巡检在洋流+障碍下的 DRL vs 经典（Lawnmower/Spiral），可加能耗/时间约束，主打应用创新。

---

## 🧩 统一实验矩阵（复用以省时）

- **任务轴**：PathFollowing、TrajectoryTracking、Hovering；Docking 仅 1–2 高难场景；覆盖任务单列。  
- **场景轴**：洋流（无/中/强/时变） × 障碍/通道（低/中/高） × 噪声/延迟（低/中/高）；配置放 `configs/<task>/<difficulty>.yaml`，任务 ID 保持稳定。  
- **算法轴**：无安全（PPO/SAC 基线已有） → 安全基线（外部 FOCOPS、PPOLag 对照） + 自研主线（SafePPO / HPSPPO / APPO / ASBAC） → 增强（风险 critic、自适应乘子、Shielding/动作滤波；MPC/backup 仅在高难场景）。  
- **指标与可视化**：成功率、违规率（每步/每回合）、轨迹/对接误差、能耗、鲁棒保持率；图表含学习/违规曲线、轨迹+违规热力图、扰动分级对比、迁移前后曲线、消融柱状图。  
- **重复与种子**：每组 3 次（时间紧；高亮可 5 次），统一种子表。

---

## ⚙️ 算法适配与消融最小集

- **基线实现**：主线使用自研 SafePPO / HPSPPO / APPO / ASBAC；外部对照 FOCOPS、PPOLag 需封装成 BaseAlgorithm 风格，统一动作/观测/成本接口与日志格式。  
- **超参模板**：分别为自研算法和外部对照建立 YAML（学习率、KL/约束罚项、乘子/屏障/投影半径等），支持批量跑矩阵。  
- **消融最小集**：无安全 → 外部对照（FOCOPS/PPOLag） → 自研算法（SafePPO/HPSPPO/APPO/ASBAC） → +风险 critic → +自适应乘子；Shielding/动作滤波仅高难场景加入；MPC/backup 只在 1–2 场景验证。  
- **迁移复用**：用 PathFollowing 训练好的自研安全策略作为 Hovering/TrajectoryTracking/Docking 起点，节省算力，并形成迁移曲线。

---

## 🗂️ 配置与复现结构

- 配置：`configs/<task>/<difficulty>.yaml` 按场景分级（洋流强度/时变性、障碍密度/通道宽度、噪声/延迟等级、约束阈值），保持 Gymnasium ID 稳定。  
- 文档：本计划文件 + 具体实验笔记放 `documents/experiments/YYYY-MM-DD_<topic>.md`，记录参数、日志路径、异常与补救。  
- 脚本与日志：统一训练/评估/可视化流水线，固定输出目录结构，便于各论文共享数据和图表模板。

---

## ⏱️ 6 个月压缩时间线（重叠执行）

- **第1月**：定场景分级参数与约束阈值；确定风险 critic / Shielding 先后；梳理自研算法接口（SafePPO/HPSPPO/APPO/ASBAC）与外部 FOCOPS/PPOLag 的封装，打通统一日志与可视化。  
- **第2月**：中等场景跑共用基线（无安全 + FOCOPS + PPOLag + 自研 SafePPO/HPSPPO 起始版）；覆盖任务跑 DRL 与经典对照；完成图表模板。  
- **第3月**：强/时变流 + 高障碍场景；Docking 小样本；完成核心消融（风险 critic、自适应乘子、自研算法与外部对照的对比，Shielding 至少选一组）。  
- **第4月**：迁移实验（PathFollowing → Hovering/TrajectoryTracking/Docking，零样本/少步微调）；覆盖任务扩展强流/障碍。  
- **第5月**：高难场景算法新意强化（必要时在少数场景加 MPC/backup）；域随机化/课程学习抽样验证（供算法/泛化稿件使用）。  
- **第6月**：补缺表/图；3–4 篇论文并行撰写与润色；准备投稿包（代码+配置+日志+图表）。

---

## ✅ 需要拍板的关键参数（越快确定越能压缩周期）

1. **场景分级参数**：强/时变洋流的流速范围与变化率，障碍密度/通道宽度，噪声/延迟等级；Docking 是否仅限 1–2 代表场景。  
2. **增强优先级**：风险 critic vs Shielding（二选一做首批增强，另一种放高难场景消融）；MPC/backup 是否只在 1–2 场景验证。  
3. **论文轨道优先顺序**：建议先轨道A+D（安全鲁棒基线 + 覆盖应用），并行小规模跑轨道B（迁移），轨道C 的算法新意在第5月高难场景补强。

---

本计划聚焦高复用、低组合爆炸，以 FOCOPS 和 PPOLag 为主线，并参考现有 SafePPO/HPSPPO 结构，确保 6 个月内形成多篇可投稿稿件与可复现包。  
