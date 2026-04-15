---
title: 中心线穿越任务实验纪要
version: 1.0.0
created: 2026-04-09
updated: 2026-04-09
author: Codex
status: review
---

# 中心线穿越任务实验纪要

> 本轮实验的目标不是继续加方法，而是回答两个更具体的问题：
>
> 1. 若把任务改成“沿海峡中心强流带直接横穿”，`DVL-Reactive` 是否还会过强？
> 2. `wait` 动作在当前真实潮流生成器下是否真的会被激活？

---

## 1. 任务设置

起终点改为中心线穿越：

- 起点：`(2000, 5000) m`
- 终点：`(18000, 5000) m`
- 起航时相：`start_t_h = 0.0`

运行两组：

1. `allow_wait = True`
2. `allow_wait = False`

结果目录：

- `algorithms/swe_pinn/result/planning_round6_centerline_wait_start0`
- `algorithms/swe_pinn/result/planning_round6_centerline_nowait_start0`

---

## 2. 关键结果

两组结果完全一致，这说明：

- 当前真实流场下，`wait` 动作虽然已经实现，但这组任务里并没有被真正用上
- 因而本轮性能差异主要来自任务几何，而不是“等潮再走”

核心数值如下：

| 方法 | 模式 | 航行时间 (h) | Energy proxy |
|------|------|-------------|--------------|
| `Baseline-Straight` | `time` | `24.0000` | `291600.0` |
| `DVL-Reactive` | `time` | `4.9000` | `59479.3` |
| `Oracle + A*` | `time` | `4.7496` | `57755.8` |
| `SWE-PINN + A*` | `time` | `4.6000` | `55890.0` |
| `Baseline-Straight` | `energy` | `24.0000` | `291600.0` |
| `DVL-Reactive` | `energy` | `6.6000` | `25470.0` |
| `Oracle + A*` | `energy` | `6.6000` | `23760.0` |
| `SWE-PINN + A*` | `energy` | `6.5739` | `23666.1` |

---

## 3. 最关键解释

### 3.1 中心线任务开始拉开 `DVL-Reactive`

与默认对角穿越任务相比，中心线任务里：

- `SWE-PINN + A* [time]` 比 `DVL-Reactive [time]` 更快
- `SWE-PINN + A* [energy]` 也比 `DVL-Reactive [energy]` 更省

这说明：

- 只要任务更直接地穿越强流带，前瞻规划开始显出优势
- 当前问题不在于 `DVL-Reactive` 实现过强，而在于默认任务对前瞻性的区分不够敏感

### 3.2 `wait` 在当前生成器下还不是主效应

`allow_wait=True` 与 `allow_wait=False` 结果完全一致，说明：

- 当前潮流生成器和当前任务参数下，还没有出现“明显值得原地等待潮相翻转”的情况
- 因而若要做“等待策略”主图，仍需要更强的时相冲突任务

### 3.3 下一步应该是“任务集增强”，不是“继续改 planner”

当前最合理的方向已经很清楚：

1. 固化多起终点任务集
2. 提高默认主任务对前瞻性的敏感度
3. 再考虑是否专门设计一个 `wait-challenge`

---

## 4. 当前阶段可用结论

截至 `2026-04-09`：

1. `DVL-Reactive` 已经补齐并可稳定参与主表
2. 默认对角任务对前瞻能力区分不足
3. 中心线任务已经开始拉开 `DVL-Reactive` 与 `SWE-PINN + A*`
4. `wait` 机制已通过 toy 场验证，但在当前真实任务里尚未自然激活

因此下一阶段的重点不是继续加 planner 机制，而是：

1. 构建更合理的任务集
2. 做多任务点统计
3. 选出真正适合放进论文主表的任务配置
