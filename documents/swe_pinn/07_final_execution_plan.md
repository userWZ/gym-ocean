---
title: SWE-PINN 最终执行计划
version: 1.0.0
created: 2026-04-09
updated: 2026-04-09
author: Codex
status: review
---

# SWE-PINN 最终执行计划

> 本文档用于固定当前阶段的唯一主线，避免在 `PINN+DRL`、涡流导航、仿生梯度感知与潮流重建之间反复摇摆。

---

## 1. 最终方向

当前项目的最终研究方向确定为：

**`SWE-PINN 稀疏潮流重建 + Time-Expanded A* 能量最优导航`**

一句话定义：

> 在仅有稀疏浮标观测与 AUV 局部 DVL 观测的条件下，利用浅水方程约束的 PINN 重建时变潮流场，并将其转化为 AUV 过境任务中的能量最优规划收益。

---

## 2. 当前不做的内容

为保证论文能完整做完，当前阶段明确不做以下方向：

- 不把 `PINN-DRL 涡流导航` 作为主线
- 不做 `SWE-PINN` 与旧 `PINN-DRL` 方案的融合
- 不以 RL 作为第一阶段核心方法
- 不把“仿生流梯度/涡度感知”作为当前论文主贡献
- 不一开始追求 `Nature Communications` 级别命题
- 不提前引入真实海洋全复杂涡流、3D 非定常多尺度流场与真机闭环

以上内容都可以作为后续扩展方向，但不属于当前论文的交付边界。

---

## 3. 论文目标

当前论文目标按优先级排序如下：

1. `Ocean Engineering`
2. `Applied Ocean Research`
3. `IEEE JOE`

当前阶段的目标不是“做最炫的系统”，而是完成一篇**问题清楚、实验闭环完整、结论稳健**的论文。

---

## 4. 核心研究问题

当前论文只回答下面这个核心问题：

> 稀疏观测条件下，`SWE-PINN` 是否能够重建足够准确的时变潮流场，并显著提升 AUV 在强潮流海峡过境任务中的路径规划表现。

该问题拆成两个子问题：

1. `SWE-PINN` 是否比简单插值、纯神经网络与传统潮流拟合更准确。
2. 更好的流场重建是否真的能转化为更低能耗、更高到达率和更接近 `Oracle` 的规划表现。

---

## 5. 最小可发表闭环

当前论文必须完成以下闭环：

1. 构建解析潮流生成器作为隐藏的 `ground truth`
2. 仅从 `ground truth` 中采样稀疏浮标与 AUV 轨迹 DVL 观测
3. 训练 `SWE-PINN` 重建全域时变潮流
4. 将重建流场送入 `Time-Expanded A*`
5. 评估能耗、时间、到达率与 `Oracle` 差距

只要这一闭环扎实跑通，就具备中上游期刊投稿基础。

---

## 6. 必做实验

### 6.1 流场重建层

必须完成以下重建对比：

- `Harmonic Fitting + Spatial Interpolation`
- `GP/Kriging` 或等价时空统计基线
- `Pure NN`
- `SWE-PINN`

最低要求：

- `SWE-PINN` 相对 `Pure NN` 有稳定误差优势
- `SWE-PINN` 相对传统基线不是偶然领先，而是在主实验设置下持续领先

### 6.2 规划层

必须完成以下规划对比：

- `Baseline-Straight`
- `DVL-Reactive`
- `SWE-PINN + A*`
- `Oracle + A*`

若时间允许，再补：

- `Harmonic + A*`
- `GP/Kriging + A*`

### 6.3 核心消融

必须完成：

- `Pure NN` vs `SWE-PINN`
- `offline only` vs `offline + online assimilation`

建议完成：

- `w/o open boundary loss`
- `w/o coast boundary loss`

---

## 7. 评价指标

### 7.1 重建指标

- `Velocity RMSE`
- `Velocity MAE`
- `Peak Speed Error`
- `Boundary Region Error`

### 7.2 规划指标

- `Total Energy`
- `Task Time`
- `Arrival Rate`
- `Path Length`
- `Regret to Oracle`

要求：

- 不只报告流场误差
- 必须证明“重建更好”可以转化为“导航更好”

---

## 8. 实施边界

### 8.1 代码边界

- `gym_ocean/` 只负责环境、观测接口、评估场景
- `algorithms/swe_pinn/` 负责训练、推理、实验与规划脚本
- 不再把 PINN 算法实现放回 `gym_ocean/`

### 8.2 物理边界

- 第一阶段采用解析深度平均潮流场
- 第一阶段采用线性或弱非线性 `SWE` 受控验证
- 第一阶段不解决 HF 雷达、ADCP 剖面与 DVL 复杂观测算子统一问题

### 8.3 论文边界

- 当前论文主张是“潮流重建带来规划收益”
- 不是“未知复杂海洋中的通用自主智能导航”
- 不是“仿生侧线感知机制的完整机器人实现”

---

## 9. 三个月计划

### 第 1 个月：重建闭环

- 完成解析潮流生成器、稀疏采样器与训练数据管线
- 跑通 `SWE-PINN` 训练与评估
- 补齐 `Pure NN`、`Harmonic`、`GP/Kriging` 重建基线
- 固定主实验配置与随机种子

### 第 2 个月：规划闭环

- 将真实 `SWE-PINN` 预测器接入 `Time-Expanded A*`
- 完成 `Baseline-Straight`、`DVL-Reactive`、`SWE-PINN + A*`、`Oracle + A*`
- 将边代价切换到能量代价或同时保留时间/能量两版对比
- 输出主图：误差热力图、航迹图、能耗柱状图

### 第 3 个月：消融与论文

- 完成 `offline only` vs `online assimilation`
- 完成边界损失消融与多种子统计
- 固化表格、图注、实验设置
- 写作并整理投稿稿件

---

## 10. 成功标准

满足以下条件，可视为当前计划完成：

1. `SWE-PINN` 相对 `Pure NN` 与简单插值基线存在稳定误差优势。
2. `SWE-PINN + A*` 相对 `Baseline-Straight` 有明确能耗收益。
3. `SWE-PINN + A*` 相对 `Oracle + A*` 的差距可解释且不失控。
4. 多随机种子下，主要结论保持一致。
5. 论文叙事始终围绕一条主线，没有重新膨胀回 `PINN+DRL+仿生+未知涡流` 的混合方案。

---

## 11. 后续扩展方向

当前论文完成后，再考虑以下扩展：

- 真实观测数据接入：`TPXO/FES`、`ADCP`、`HF Radar`
- 更完整的非线性 `SWE`
- `PINN + MPC` 或 `PINN + RL` 的下层局部控制
- 基于梯度/涡度的局部感知增强
- 真实水池或硬件在环验证

这些方向属于下一阶段，不影响当前论文的完成。
