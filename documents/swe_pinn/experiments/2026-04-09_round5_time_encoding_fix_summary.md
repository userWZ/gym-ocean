---
title: Round 5 时间编码修复后的重建实验纪要
version: 1.0.0
created: 2026-04-09
updated: 2026-04-09
author: Codex
status: review
---

# Round 5 时间编码修复后的重建实验纪要

> 本文档记录一个关键事实：
>
> `round1 ~ round4` 的很多机制判断，实际上被一个时间傅里叶编码实现缺陷严重污染了。

---

## 1. 发现的问题

在训练脚本里，`SparseBuoySampler` 使用的是 `t / total_hours` 的归一化时间输入；但 `TidalPINN` 初始化时没有把同一个 `t_scale=total_hours` 传给傅里叶编码层。

结果是：

- 网络主干看到的是归一化后的 `t`
- 但傅里叶时间编码把这个归一化时间当成了接近 `0~1 小时`
- 分潮先验的相位尺度因此错误

本质上，这会让 `M2/S2/K1` 的时间先验几乎失真。

本轮已修复代码位置：

- `algorithms/swe_pinn/train_tidal_pinn.py`
- `algorithms/swe_pinn/tidal_predictor.py`

---

## 2. Round 5 实验目的

在修复时间编码后，重新回答三个问题：

1. 修复后 `Pure NN` 是否仍然优于 PINN？
2. 修复后默认 `PINN` 是否还会出现外推崩溃？
3. 修复后 `weak PDE` 和默认 `PDE` 的关系是什么？

---

## 3. 对比组

| 组别 | 设定 |
|------|------|
| `round5_A_pure_nn_fixed_timeenc` | 修复时间编码后，关闭 PDE 与边界损失 |
| `round5_B_pinn_fixed_timeenc` | 修复时间编码后，默认 `alpha_swe=1.0` |
| `round5_C_weak_pde_fixed_timeenc` | 修复时间编码后，`alpha_swe=0.05` |

统一配置：

- `1000 Adam + 100 L-BFGS`
- `5 buoys`
- `hidden=128`
- `layers=4`
- 训练窗口 `0~40h`
- 预测窗口 `40~50h`

---

## 4. 公平评估结果

| 方法 | 内插 RMSE mean | 外推 RMSE mean |
|------|----------------|----------------|
| `round5_A_pure_nn_fixed_timeenc` | `0.1077` | `0.2000` |
| `round5_B_pinn_fixed_timeenc` | `0.1427` | `0.1289` |
| `round5_C_weak_pde_fixed_timeenc` | `0.1518` | `0.1415` |
| `Linear Interp (fair)` | `0.4468` | `0.7555` |
| `Climatology` | `0.5346` | `0.5175` |

---

## 5. 最关键结论

### 5.1 之前“Pure NN 明显优于 PINN”的结论不再成立

在修复时间编码后：

- `Pure NN` 仍然很强
- 但默认 `PINN` 的外推已经从过去的灾难级，变成了当前最佳

也就是说：

> 之前很多看似“PDE 在伤害泛化”的现象，其实很大一部分来自错误的时间傅里叶编码，而不是 PDE 本身。

### 5.2 默认 PINN 现在是当前最优外推组

三组对比中：

- 最佳内插：`Pure NN` (`0.1077`)
- 最佳外推：默认 `PINN` (`0.1289`)

这正好符合更合理的物理直觉：

- `Pure NN` 更擅长直接拟合训练窗口
- `PINN` 在未来时段更稳，说明 PDE 约束现在开始发挥正作用

### 5.3 弱 PDE 不如默认 PDE

修复后：

- `weak PDE` 外推 `0.1415`
- 默认 `PINN` 外推 `0.1289`

这说明在修复时间编码后，`alpha_swe=1.0` 至少在当前合成场和当前配置下并没有过强，反而略优于 `0.05`。

---

## 6. 对 round1 ~ round4 的重新解释

修复后再回看早期结果，最合理的解释变成：

1. 早期模型并不是在“正确分潮时间先验 + PDE 约束”下训练的。
2. 错误的时间编码先让网络失去时间结构表达能力。
3. 在这个前提下，PDE 项确实更容易表现为“额外负担”。
4. 因此早期观察到的 `Pure NN > PINN`，不能直接解释为“PDE 本身有问题”。

这意味着：

> `round1 ~ round4` 仍然有记录价值，但它们更像是在暴露一个实现 bug，而不是在给 PDE 机理下结论。

---

## 7. 当前阶段最可信的结论

截至 `2026-04-09`，在修复时间编码之后：

- `SWE-PINN` 已经能够稳定优于 `Linear Interp`、`Climatology` 和 `Zero`
- 默认 `PINN` 相比 `Pure NN` 已经表现出更好的外推能力
- 因而当前主线重新回到可行状态：`SWE-PINN` 值得继续推进

一句话总结：

> 当前最优先任务已经不再是“怀疑 PDE 是否值得保留”，而是基于修复后的实现继续做更可信的基线、消融与规划闭环。  

---

## 8. 下一步建议

优先级建议如下：

1. 补 `Harmonic` 与 `GP/Kriging` 基线
   - 现在已经有修复后的强主方法，可以开始做更公平的传统方法对照
2. 在修复后的实现上做多种子复现实验
   - 先验证 `default PINN > Pure NN` 是否稳健
3. 将修复后的 `TidalPredictor` 接入 `Time-Expanded A*`
   - 现在进入规划闭环更有意义
4. 再做边界条件与在线同化扩展
   - 这时消融结论才不会被基础实现 bug 污染

---

## 9. 相关结果目录

- `algorithms/swe_pinn/result/round5_A_pure_nn_fixed_timeenc`
- `algorithms/swe_pinn/result/round5_B_pinn_fixed_timeenc`
- `algorithms/swe_pinn/result/round5_C_weak_pde_fixed_timeenc`
- `algorithms/swe_pinn/result/round5_B_pinn_fixed_timeenc_with_baselines`

---

## 10. 补充：传统基线接入后的对照

在修复时间编码后，又将两个传统重建基线接入公平评估：

- `Harmonic + Spatial Interp`
- `GP (spatiotemp)`，当前实现为固定核的时空 GP/Kriging 风格统计基线

使用 `round5_B_pinn_fixed_timeenc` 重新评估后，得到：

| 方法 | 内插 RMSE mean | 外推 RMSE mean |
|------|----------------|----------------|
| `PINN (ours)` | `0.1427` | `0.1289` |
| `Harmonic+Interp` | `0.1428` | `0.1404` |
| `GP (spatiotemp)` | `0.3116` | `2.6581` |
| `Linear Interp (fair)` | `0.4468` | `0.7555` |
| `Climatology` | `0.5346` | `0.5175` |

这说明：

- 当前主方法与 `Harmonic+Interp` 已经进入接近竞争区间
- 当前固定核 `GP` 基线表现较弱，后续若要把统计基线做强，需要进一步调核函数或替换为更成熟的 Kriging 实现
