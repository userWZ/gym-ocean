---
title: POMDP 方向相关文献指针
version: 1.0.0
created: 2026-07-03
updated: 2026-07-03
author: wangzihao / AI 协作
status: draft
---

# POMDP 方向相关文献指针

> 2026-07-03 方向讨论时的检索快照，用于记录撞车风险和参照系。
> 锁定方向后应做系统性 related work 调研，本文档只是入口。

## 1. 撞车警示（已导致方向否决）

- **arXiv 2506.15082 — "Make Your AUV Adaptive: An Environment-Aware RL Framework
  for Underwater Tasks"（2025）**：用 PINN 环境感知网络 `U_E(x,t;θ)` 输出流场
  速度/压力并注入 RL 状态空间，附带 LLM 迭代优化 AUV 结构。
  直接覆盖了"显式海流估计器 + PINN 物理先验"方向，该方向已否决。

## 2. 方向 A（learned dual control）参照系

- **arXiv 2505.09119 — "Model Identification Adaptive Control with ρ-POMDP
  Planning"（2025）**：把 MIAC 形式化为 ρ-POMDP（belief 熵作为 reward），
  BiLQR 求解，实验为 cart-pole / 定常飞行。**模型已知的规划方法 + 玩具系统**，
  正是方向 A 的差异化空间：model-free DRL + 真实复杂度水下任务 + 涌现行为分析。
- **arXiv 2212.08934 — "Active learning for anti-disturbance dual control of
  unknown nonlinear systems"**：贝叶斯主动学习 + 专用神经网络辨识扰动，
  控制律与扰动学习解耦。同属对偶控制，非 DRL。
- MDPI Appl. Sci. 15(8):4443 — DRL(DDPG) 在线调 LADRC/LESO 参数做 ROV 位姿控制：
  扰动估计走 ESO 路线的代表，可作 baseline 参照。

## 3. 方向 C（belief-aware safety）赛道热度记录

2025-2026 该赛道升温，注意时效：

- **arXiv 2605.26974 — "Trust, Geometry, and Rules: Credibility-Aware RL for Safe
  USV Navigation under Uncertainty"**：filter 协方差与经验误差差异做 trust factor
  调制 critic loss + 协方差膨胀速度障碍做几何 shield。处理的是**观测噪声**不确定性。
- **arXiv 2603.10572 — "Safety-critical Control Under Partial Observability:
  Reach-Avoid POMDP meets Belief Space Control"（2026）**：belief 空间的
  CLF（信息收集）+ CBF（安全）分层架构，conformal prediction 给概率安全保证。
- **arXiv 2309.06499 — "Belief Control Barrier Functions for Risk-aware Control"**：
  EKF belief 上的 CBF，四旋翼风扰实验。
- 差异化空间：上述工作处理观测噪声/估计不确定性；**隐动力学扰动（海流推向地形）
  + 地形约束**的组合尚无人占。

## 4. 方向 B（空间记忆 / 流场重建）参照系

- MDPI Algorithms 19(2):147 — 时空 GNN + 条件 normalizing flow 概率重建流场，
  喂给规划器（conformal 校准 + CVaR 风险代价）。**重建后交给规划器**，
  与"在线建图作为 model-free RL 记忆结构"仍有区分度，但说明流场重建本身已有成熟做法。
- PINN 流场重建（SPIE 12.3068269、WaveNets 等）：稀疏观测重建流场的监督方法，
  可作方向 B 离线验证（"漂移观测能否预测前方流"）的技术参考。

## 5. 检索缺口备忘

锁定方向后需补的系统检索：

- 方向 D："periodic hidden dynamics POMDP"、"phase estimation RL"、
  "temporally-extended waiting behavior RL"——初步印象是"learning to wait"
  没有直接文献，需确认。
- 方向 A：belief entropy intrinsic reward 在 model-free DRL 中的既有用法
  （exploration 文献里的 information gain bonus 与 dual control 的关系要理清）。
- 外部验证平台候选：dynamics-randomized MuJoCo（meta-RL 标准套件）、
  风扰无人机环境的具体可用实现。
