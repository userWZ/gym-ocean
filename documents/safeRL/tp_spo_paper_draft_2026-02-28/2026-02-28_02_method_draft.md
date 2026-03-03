---
title: TP-SPO 方法章节草稿
version: 1.0.0
created: 2026-02-28
updated: 2026-02-28
author: Wang Zihao
status: draft
---

# 3. Method（草稿）

## 3.1 问题建模

将 AUV 地形跟踪任务建模为受约束马尔可夫决策过程（CMDP）：

\[
\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, r, c, \gamma, d),
\]

其中 \(\mathcal{S}\) 为状态空间，\(\mathcal{A}\) 为动作空间，\(P\) 为转移概率，\(r\) 为任务奖励，\(c\) 为安全成本，\(d\) 为约束阈值。

目标为：

\[
\max_{\theta} J_r(\theta) = \mathbb{E}_{\pi_\theta}\left[\sum_{t=0}^{T} \gamma^t r_t\right],
\quad
\text{s.t.}
\quad
J_c(\theta)=\mathbb{E}_{\pi_\theta}\left[\sum_{t=0}^{T} \gamma^t c_t\right] \le d.
\]

## 3.2 TP-SPO 总体结构

TP-SPO 在 PPO-Lagrangian 框架上引入三项关键机制：

1. **预测成本模块**：由前向地形剖面与地形梯度估计未来风险；
2. **双评论家模块**：分别建模奖励价值 \(V_r\) 与成本价值 \(V_c\)；
3. **自适应安全余度模块**：根据地形梯度动态放大最小净空要求。

## 3.3 预测成本建模

令 \(\phi_t \in \mathbb{R}^{10}\) 表示前向地形剖面特征，\(g_t = |\nabla h_t|\) 表示局部地形梯度幅值。定义预测成本估计器：

\[
\hat c_t^{\text{pred}} = f_\psi(\phi_t, g_t).
\]

综合约束信号写为：

\[
\tilde c_t = c_t + \beta \hat c_t^{\text{pred}},
\]

其中 \(\beta\) 为预测成本权重。

## 3.4 梯度感知自适应安全余度

基础安全净空设为 \(d_0\)，在每一步根据梯度自适应调整：

\[
d_t^{\text{eff}} = d_0 (1 + \alpha g_t),
\]

其中 \(\alpha\) 为梯度敏感系数。该设计使策略在复杂地形段自动提高安全边界。

## 3.5 预测拉格朗日更新与双评论家优化

拉格朗日乘子更新规则：

\[
\lambda_{k+1} = \max\left(0,\lambda_k + \eta_\lambda\left(J_c + \beta\bar V_c - d\right)\right),
\]

其中 \(\bar V_c\) 为批均值成本价值估计。

策略目标可写为：

\[
\max_\theta\; \mathbb{E}_t\left[\hat A_t^r - \lambda\hat A_t^c\right].
\]

双评论家分别最小化奖励与成本的 TD 误差，避免单评论家在多目标优化下出现估计干扰。

## 3.6 训练与实现要点

- 策略骨干：基于 PPO 的 Actor-Critic。
- 成本建模：引入独立成本价值头与成本更新路径。
- 消融开关：支持逐项关闭预测成本、双评论家、自适应余度、梯度感知机制。
- 训练配置：沿用统一环境与评测协议，确保与基线公平对比。
