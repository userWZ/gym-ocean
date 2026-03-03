---
title: TP-SPO 阶段性成果总报告
version: 1.0.0
created: 2026-02-28
updated: 2026-02-28
author: Copilot
status: published
---

# TP-SPO 阶段性成果总报告

## 1. 项目目标与背景

本阶段工作的核心目标是：在原有安全强化学习方案基础上，设计并验证一个具备论文创新性的安全方法（TP-SPO），并形成可复现的实验闭环（训练→评估→消融→可视化）。

已识别问题：原课程学习路径（E5_CACRL）存在明显退化，表现出灾难性遗忘风险，难以支撑主创新路线。

---

## 2. 阶段总览（按时间顺序）

| 阶段 | 目标 | 关键步骤 | 结果结论 |
|---|---|---|---|
| Phase A：问题诊断 | 判断课程学习有效性 | 对比 E4/E5 与 Phase1 结果，定位 λ 长期不激活问题 | E5 明显退化，课程方案不作为主创新 |
| Phase B：方法设计 | 提出新安全算法 | 设计 TP-SPO：前瞻代价 + 双Critic + 预测拉格朗日 + 自适应安全裕度 | 形成可实现的完整算法框架 |
| Phase C：算法实现 | 完成代码落地 | 新增 `safe_rl/algorithms/tp_spo.py`、训练脚本、评估兼容 | TP-SPO 可训练、可保存、可加载、可评估 |
| Phase D：参数扫描 | 找到可激活约束的参数区间 | 扫描 cost_limit / β / clearance / λ_lr | 找到有效区间，避免 λ 恒为0 |
| Phase E：长程训练验证 | 验证最佳配置上限 | E6d 进行 2M 步训练 | 取得当前全局最优 Reward |
| Phase F：主对比评估 | 与历史模型统一比较 | 7 模型统一 20 episodes 评估 | E6d_TPSPO_2M_best 排名第1 |
| Phase G：消融研究 | 验证组件必要性 | 4 个消融变体训练+评估 | 前瞻代价贡献最大 |
| Phase H：图表与机理分析 | 形成论文可视化证据 | 生成 Pareto、降幅图、λ/V_c/预测代价曲线 | 证据链完整 |

---

## 3. 各阶段详细记录

## Phase A：问题诊断（课程学习失效分析）

### 执行步骤
1. 复盘 E5_CACRL 与基线指标差异。
2. 检查安全约束是否真实介入（重点关注 λ、cost_violation）。
3. 分析课程顺序和迁移方向对 hard 场景性能影响。

### 阶段结果
- E5_CACRL 在 hard 场景上明显退化，Progress 仅约 69.1%。
- 课程路线未形成稳定增益，存在遗忘/错配现象。
- 决策：主线转向新方法创新（TP-SPO），课程路线作为对照而非主贡献。

---

## Phase B：TP-SPO 方法设计

### 核心机制
1. 前瞻性代价（Predictive Cost）：基于前视地形剖面预测未来风险。
2. 双Critic：奖励价值头 + 代价值值头 $V_c$。
3. 预测拉格朗日更新：$\lambda_{t+1}=\max(0,\lambda_t+\eta(J_c+\beta\bar V_c-d))$。
4. 自适应安全裕度：安全阈值随地形复杂度动态变化。

### 阶段结果
- 方法具备明确“机制创新点 + 可解释性 + 可消融验证”的论文结构。

---

## Phase C：工程实现与集成

### 关键步骤
1. 实现 TP-SPO 算法主文件：`safe_rl/algorithms/tp_spo.py`。
2. 实现训练脚本：`safe_rl/train_tp_spo.py`（支持 CLI 参数覆盖）。
3. 更新模型加载逻辑：`safe_rl/evaluate.py` 兼容 TPSPO 模型识别。
4. 配置与启动脚本：`safe_rl/configs/tp_spo_v2.yaml`、`safe_rl/run_e6.sh`。

### 阶段结果
- 完成端到端训练/评估链路。
- 修复了输出目录、配置保存与序列化等稳定性问题。

---

## Phase D：参数扫描（600k × 3）

### 执行策略
- E6a（偏保守）
- E6b（平衡）
- E6c（偏性能）

### 阶段结果
- 约束可激活区间确认。
- 得到后续长训候选配置（E6c 参数组）。

---

## Phase E：长程训练验证（2M）

### 执行步骤
1. 用最佳候选超参数启动 E6d（2M steps）。
2. 跟踪训练中 λ、平均代价、cost critic 收敛状态。

### 阶段结果
- E6d 成功训练完成并收敛。
- 形成主结果模型：`safe_rl/results/E6d_tp_spo_best2m/final_model.zip`。

---

## Phase F：主对比评估（7 模型统一）

### 评估对象
- PPO_Phase1
- E4_LagPPO
- E5_CACRL
- E6a / E6b / E6c（扫描模型）
- E6d（2M 最优模型）

### 关键结果（20 episodes）
- E6d_TPSPO_2M_best：Reward **6008.4**（全组最高）
- E6c_TPSPO_600k_perf：5945.4
- E4_LagPPO：5870.6
- PPO_Phase1：5781.0
- E5_CACRL：4893.4（显著落后）

### 阶段结论
- TP-SPO 在当前任务上取得最优综合表现。
- 新方法优于传统 LagPPO 与原课程路线。

---

## Phase G：消融研究（4 变体）

### 消融设置
1. No Predictive（移除前瞻代价）
2. No Dual-Critic（移除双Critic）
3. Fixed Clearance（移除自适应安全裕度）
4. No Gradient（移除梯度感知）

### 结果摘要（相对 TP-SPO Full）
- No Predictive：ΔReward = **-318.9**（降幅最大）
- No Dual-Critic：ΔReward = -232.5
- Fixed Clearance：ΔReward = -214.1
- No Gradient：ΔReward = -127.1

### 阶段结论
- 前瞻代价是最关键贡献项。
- 双Critic与自适应机制提供稳定且可量化增益。

---

## Phase H：可视化与机理证据

### 产出图表
- Pareto 图：`evaluation_plots/terrain_following/ablation/pareto_reward_safety.png`
- 消融降幅图：`evaluation_plots/terrain_following/ablation/ablation_reward_delta.png`
- 机理曲线（λ / V_c / 预测代价）：`evaluation_plots/terrain_following/ablation/mechanism_lambda_vc_cost.png`
- 汇总表：`evaluation_plots/terrain_following/ablation/ablation_summary.csv`

### 阶段结论
- 已形成“结果优于基线 + 消融证明必要性 + 机理可解释”的闭环证据链。

---

## 4. 当前状态与剩余工作

### 已完成
- 主方法实现与验证：完成
- 参数扫描与最优模型长训：完成
- 主对比评估：完成
- 消融研究与可视化：完成

### 待完成
- 鲁棒性测试（环境变异）：未开始
  - 建议范围：level1/level2/level4 + 多随机种子
  - 目标：验证跨难度泛化和稳定性

---

## 5. 关键脚本与文件索引

### 训练与算法
- `safe_rl/algorithms/tp_spo.py`
- `safe_rl/train_tp_spo.py`
- `safe_rl/train_tp_spo_ablation.py`

### 评估与绘图
- `safe_rl/evaluate.py`
- `evaluate_ablations.py`
- `safe_rl/plot_ablation_figures.py`

### 文档与记录
- `documents/experiments/2026-02-28_ablation_study_design.md`
- `documents/changelog/2026-02-28_session_summary.md`
- `documents/changelog/2026-02-28_tp_spo_phased_report.md`

---

## 6. 可直接用于论文的结论句（草案）

1. 在统一 20-episode 评估协议下，TP-SPO 最优模型在目标场景取得最高平均回报（6008.4），同时保持 0% 碰撞率。
2. 消融实验显示，移除前瞻性代价导致最大性能下降（-318.9），证明预测约束是性能提升的主要驱动力。
3. 双Critic与地形自适应安全裕度进一步提升策略稳定性与安全-性能平衡能力。

---

（本报告为阶段性总结，后续将根据鲁棒性测试结果更新版本。）
