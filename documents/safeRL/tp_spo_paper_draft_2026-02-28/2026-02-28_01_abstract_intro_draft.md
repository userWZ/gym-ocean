---
title: TP-SPO 摘要与引言草稿
version: 1.0.0
created: 2026-02-28
updated: 2026-02-28
author: Wang Zihao
status: draft
---

# 1. Abstract（草稿）

Autonomous underwater vehicle (AUV) terrain following requires maintaining high mission efficiency under strict safety constraints induced by complex seabed geometry. Existing reinforcement learning approaches often optimize long-horizon return but lack predictive risk modeling, while curriculum-based methods may suffer performance degradation under distribution shifts. To address this issue, we propose Terrain-Predictive Safe Policy Optimization (TP-SPO), a constrained policy optimization framework that integrates (i) terrain-profile-based predictive cost estimation, (ii) dual critics for decoupled reward and cost value learning, and (iii) gradient-aware adaptive safety clearance. TP-SPO is evaluated on a high-fidelity AUV simulation suite with multi-level terrain difficulty and obstacle stress scenarios. Results show that TP-SPO consistently achieves the highest reward across all tested environments, with statistically significant reward gains over PPO, Lagrangian PPO, and Curriculum RL baselines (paired permutation test, p < 1e-6). Ablation studies further validate the necessity of each module, with the predictive cost component contributing the largest performance drop when removed. While TP-SPO does not uniformly dominate all baselines in constraint satisfaction rate, it provides a favorable and interpretable safety-performance trade-off for terrain-following control. These findings suggest TP-SPO as a practical safe RL direction for AUV operations in structured yet safety-critical marine environments.

---

# 2. Introduction（草稿）

## 2.1 背景与问题

AUV 地形跟踪任务要求智能体在复杂海底地形中持续保持任务进度，同时满足最小净空等安全约束。与平面路径跟踪不同，地形跟踪的风险具有明显的前瞻性：局部地形梯度和前方起伏会在短时间窗口内显著改变碰撞风险。因此，仅依赖即时奖励或事后惩罚的策略优化方法，往往难以在性能与安全之间取得稳定平衡。

## 2.2 现有方法局限

现有无约束强化学习方法（如 PPO）在奖励最大化上表现稳定，但其安全性主要依赖奖励塑形，难以提供约束层面的可解释保障。基于拉格朗日乘子的安全强化学习方法能显式建模约束，却通常基于即时成本进行被动调整，对未来风险响应不足。此外，课程强化学习虽可改善早期训练稳定性，但在任务分布变化下可能出现泛化退化，不利于形成统一且稳健的安全策略。

## 2.3 本文方法与动机

为解决上述问题，本文提出 TP-SPO（Terrain-Predictive Safe Policy Optimization）。其核心思想是在策略优化中引入“预测性风险信号”，将前方地形剖面与地形梯度信息转换为可学习的预测成本，并通过双评论家结构解耦奖励价值与成本价值估计，再结合梯度感知的自适应安全余度，实现对风险的提前调节，而非仅在约束触发后被动惩罚。

## 2.4 主要贡献

本文的贡献可概括为以下四点：

1. 提出 TP-SPO 框架，将地形预测成本、双评论家约束学习与自适应安全余度统一到受约束策略优化中。
2. 在 AUV 地形跟踪任务中构建系统性评估流程，覆盖主对比、机制消融、跨环境鲁棒性和多种子统计。
3. 通过显著性检验验证 TP-SPO 在 Reward 指标上对多类基线的稳定优势（p < 1e-6）。
4. 给出客观的安全-性能权衡结论：TP-SPO 显著提升任务回报，但 CSR 不呈现单侧全面优势，说明其优势来自前瞻风险管理下的综合效用提升。

## 2.5 论文组织

本文其余结构如下：第 3 节给出问题建模与 TP-SPO 方法；第 4 节介绍实验设置与评价指标；第 5 节报告主对比、消融与鲁棒性结果；第 6 节讨论方法局限与未来改进方向；第 7 节总结全文。
