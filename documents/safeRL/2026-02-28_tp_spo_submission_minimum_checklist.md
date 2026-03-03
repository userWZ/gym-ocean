---
title: TP-SPO 可投稿最小清单
version: 1.1.0
created: 2026-02-28
updated: 2026-02-28
author: Wang Zihao
status: draft
---

# TP-SPO 可投稿最小清单（MVP）

> 目标：以**最小额外工作量**达到“可投稿初稿”标准，优先保证论证闭环完整。

## 0. 一句话投稿目标（先锁定）

- 论文主张：TP-SPO 在复杂海底地形跟踪任务中，相比代表性基线实现更优的安全-性能权衡。
- 证据结构：主对比（3类基线）+ 消融（4组件）+ 机制解释（λ/Vc/predictive cost）+ 鲁棒性（跨环境与多种子）。

---

## 1. 必备对比实验（主文最小集）

### 1.1 对比组（必须）

- [x] PPO（无安全约束）
- [x] Lagrangian PPO / Safe RL 强基线（E4）
- [x] Curriculum RL 代表方法（含你参考路线）
- [x] TP-SPO（最终模型 E6d）

### 1.2 统一评测协议（必须）

- [x] 固定评测 episode 数（当前 20 episodes）
- [x] 多随机种子统计（建议 ≥ 5）
- [x] 报告均值 ± 标准差（至少 Reward、CSR、Collision、CTE）
- [x] 给出显著性检验或效应量（至少主指标 Reward/CSR）

---

## 2. 消融与机制验证（主文/附录）

### 2.1 消融（已完成）

- [x] No Predictive Cost
- [x] No Dual-Critic
- [x] Fixed Clearance（无自适应余度）
- [x] No Gradient-Aware
- [x] 消融结果表与 delta 结论（已生成 ablation_summary.csv）

### 2.2 机制解释（需补文字）

- [x] 机制图已生成（λ, Vc, predictive cost）
- [ ] 写出“机制因果链”段落：
  - [ ] 预测成本如何提前惩罚高风险状态
  - [ ] 双评论家如何稳定约束估计
  - [ ] 自适应余度如何在高坡度地形提升安全裕量
  - [ ] 三者耦合如何改善 Reward-CSR Pareto

---

## 3. 鲁棒性（当前最大缺口）

- [x] 跨环境泛化：level1 / level2 / level3 + stage4_obstacles（至少评 E6d + 2个关键基线）
- [x] 多种子复现实验：每环境每模型 ≥ 5 seeds
- [x] 输出跨环境汇总表（均值±方差）
- [x] 输出一张跨环境性能图（推荐雷达图或分组柱状图）

> 判定标准：若 TP-SPO 在多数环境中仍保持非劣/显著更优安全-性能权衡，即满足投稿最小鲁棒性要求。

---

## 4. 论文正文最小结构（必须补齐）

- [ ] 摘要（问题-方法-结果-贡献）
- [ ] 引言（研究动机、挑战、贡献列表）
- [ ] 相关工作（Curriculum RL / Safe RL / AUV terrain following）
- [ ] 方法（TP-SPO公式 + 伪代码）
- [ ] 实验设置（环境、指标、超参数、基线、公平性说明）
- [ ] 结果分析（主对比 + 消融 + 机制 + 鲁棒性）
- [ ] 局限性与未来工作
- [ ] 结论

---

## 5. 数学与可复现性（审稿高频检查项）

### 5.1 方法公式（必须）

- [ ] 目标函数与约束定义
- [ ] 预测成本项定义（含地形剖面/梯度输入）
- [ ] 自适应安全余度公式
- [ ] 预测拉格朗日更新公式

### 5.2 可复现性（必须）

- [ ] 提供关键超参数表（训练/评估分开）
- [ ] 说明硬件与训练时长
- [ ] 说明代码入口与配置路径（脚本 + yaml）
- [ ] 固定随机种子策略说明

---

## 6. 图表最小包（投稿可用）

- [x] 主结果对比表（可由现有评估汇总导出）
- [x] 消融结果表（ablation_summary.csv）
- [x] Pareto 图（reward-safety）
- [x] 消融 delta 图
- [x] 机制曲线图
- [ ] 图题与正文引用统一（Figure 1/2/3 与文中一致）
- [ ] 所有图加实验条件说明（episodes、seeds、env level）

---

## 7. 48小时冲刺版执行顺序（建议）

### Day 1（先补证据）

- [x] 执行 Phase I 鲁棒性（跨 level + 多 seed）
- [x] 生成鲁棒性汇总表 + 一张总图
- [x] 跑统计检验并写出显著性结论

### Day 2（形成论文初稿）

- [ ] 补方法公式与伪代码
- [ ] 写结果分析（主对比 + 消融 + 机制 + 鲁棒性）
- [ ] 完成摘要、引言、结论和局限
- [ ] 自检可复现性清单

---

## 8. “可投稿初稿完成”判定门槛

满足以下 6 条即视为达到最小投稿标准：

1. [ ] 主对比含 3 类基线（PPO / Safe RL / Curriculum RL）
2. [x] 消融完整且有定量解释
3. [x] 至少一组跨环境 + 多seed鲁棒性结果
4. [ ] 方法部分有完整数学定义
5. [x] 结果含统计信息（均值±方差，至少主指标显著性）
6. [ ] 正文结构完整（摘要到结论）

---

## 9. 你当前状态（2026-02-28）

- 已完成：主方法实现、主对比结果、消融结果、机制图、阶段总结文档、跨环境多seed鲁棒性评测。
- 关键缺口：**方法公式化写作 + 正文成稿（摘要/引言/相关工作/结果讨论）**。
- 结论：当前已从“接近可投稿初稿”进一步推进到“结果证据基本齐全、写作为主”的阶段。

---

## 10. 本轮新增实验结果（2026-02-28）

### 10.1 执行配置

- 评测脚本：`safe_rl/run_robustness_suite.py`
- 评测矩阵：4模型 × 4场景 × 20 episodes × 5 seeds
  - 模型：TP-SPO、LagrangianPPO、PPO、CurriculumRL
  - 场景：L1/L2/L3 + S4（`terrain_following/safe_rl/stage4_obstacles`）

### 10.2 输出文件

- 汇总表：`safe_rl/results/robustness/20260228_160321/robustness_summary.csv`
- 聚合表：`safe_rl/results/robustness/20260228_160321/robustness_model_aggregate.csv`
- 明细：同目录下 `detail_<model>_<scenario>.json`
- 总图：`evaluation_plots/terrain_following/robustness/robustness_reward_csr.png`
- 显著性：`safe_rl/results/robustness/20260228_160321/significance_summary.csv`
- 显著性解读：`safe_rl/results/robustness/20260228_160321/significance_summary.md`

### 10.3 关键观察（用于论文结果段落）

- TP-SPO 在 4 个场景中 Reward 均为最高（L1/L2/L3/S4 均第一）。
- 跨场景平均 Reward 排名：TP-SPO > LagrangianPPO > PPO > CurriculumRL。
- 在 S4（障碍场景）中，所有方法均出现高碰撞率（100%），说明该场景主要体现“压力测试”属性，后续需补充失败案例分析。
- 显著性检验显示：TP-SPO 相对三类基线在 Reward 上均为显著正优势（配对置换检验 p < 1e-6，20/20 配对单元胜出）。
- CSR 指标上 TP-SPO 未显著优于基线（相对 PPO/CurriculumRL 为负差），论文应将其作为安全-性能权衡讨论而非单侧优势宣称。

---

## 11. 方法公式化模板（可直接写入论文）

> 下述符号与公式用于“方法”章节最小可用版本，可按目标期刊格式改写。

### 11.1 约束优化目标

给定策略 \(\pi_\theta\)，定义折扣回报与约束成本：

\[
J_r(\theta) = \mathbb{E}_{\pi_\theta}\left[\sum_{t=0}^{T} \gamma^t r_t\right],\qquad
J_c(\theta) = \mathbb{E}_{\pi_\theta}\left[\sum_{t=0}^{T} \gamma^t c_t\right].
\]

TP-SPO 优化问题写为：

\[
\max_{\theta} J_r(\theta),\qquad
	ext{s.t. } J_c(\theta) \le d.
\]

### 11.2 地形预测成本项

令 \(\phi_t\in\mathbb{R}^{10}\) 为前向地形剖面特征，\(g_t=|\nabla h_t|\) 为局部地形梯度幅值。
定义预测成本估计器 \(\hat c^{\mathrm{pred}}_t=f_\psi(\phi_t, g_t)\)，并构造综合约束信号：

\[
	ilde c_t = c_t + \beta\,\hat c^{\mathrm{pred}}_t,
\]

其中 \(\beta\ge 0\) 控制预测项权重。

### 11.3 梯度感知自适应安全余度

设基础安全净空为 \(d_0\)，则有效安全余度定义为：

\[
d_t^{\mathrm{eff}} = d_0\,(1+\alpha g_t),
\]

其中 \(\alpha\) 为梯度放大系数。地形变化越剧烈（\(g_t\) 越大），策略被要求保持更高净空。

### 11.4 预测拉格朗日更新

记成本评论家输出为 \(V_c(s_t)\)，批均值为 \(\bar V_c\)。拉格朗日乘子更新为：

\[
\lambda_{k+1}=\max\left(0,\lambda_k+\eta_\lambda\left(J_c + \beta\bar V_c - d\right)\right),
\]

其中 \(\eta_\lambda\) 为乘子学习率。该设计使策略在“已发生约束”与“预测风险”之间进行联合权衡。

### 11.5 双评论家目标

采用奖励评论家 \(V_r\) 与成本评论家 \(V_c\) 并行训练。策略更新目标可写为：

\[
\max_\theta\; \mathbb{E}_t\left[\hat A_t^r - \lambda\hat A_t^c\right],
\]

其中 \(\hat A_t^r\) 与 \(\hat A_t^c\) 分别由 \(V_r\) 和 \(V_c\) 估计的优势函数给出。

---

## 12. 结果讨论模板（可直接粘贴正文）

### 12.1 主结果段（建议放 Results 首段）

在跨环境多种子评测（4 场景 × 5 seeds）中，TP-SPO 在 Reward 指标上稳定优于 PPO、LagrangianPPO 与 CurriculumRL，且在全部 20 个配对单元中均取得正增益。配对置换检验显示 Reward 提升具有统计显著性（\(p<10^{-6}\)）。该结果表明，引入地形预测成本与双评论家约束估计后，策略在复杂地形跟踪任务中获得了更强的任务完成能力与回报效率。

### 12.2 安全-性能权衡段（建议放 Results/Discussion 交界）

尽管 TP-SPO 在 Reward 上显著领先，CSR 指标并未表现为对所有基线的单侧优势，尤其在与 PPO 和 CurriculumRL 比较时出现负差。这一现象说明 TP-SPO 的核心收益主要来自“前瞻性风险管理驱动的性能提升”，而非简单地将约束违规率压到最低。换言之，TP-SPO 在当前参数设定下更偏向于提升综合任务效用，体现为一种可解释的安全-性能折中。

### 12.3 压力场景段（建议放 Limitations）

在 stage4_obstacles 压力场景中，各方法均出现较高碰撞率，提示该场景已接近当前策略族与观测设计的能力边界。该结果不削弱 TP-SPO 在常规与中高难场景中的优势，但强调了后续需在障碍感知、风险建模与策略鲁棒化方面继续改进。

### 12.4 机制对应段（建议放 Ablation Discussion）

消融研究表明，去除预测成本项带来最大 Reward 退化，说明“前瞻风险信号”是 TP-SPO 性能提升的关键来源；去除双评论家或自适应余度同样导致稳定退化，表明约束估计精度与地形敏感安全边界共同构成性能-安全折中的必要机制。
