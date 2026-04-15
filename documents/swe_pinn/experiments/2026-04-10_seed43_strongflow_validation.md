---
title: Seed43 强流匹配训练与规划有效性验证
version: 1.0.0
created: 2026-04-10
updated: 2026-04-10
author: Codex
status: review
---

# Seed43 强流匹配训练与规划有效性验证

> 本轮实验的目标不是继续堆新设置，而是回答一个更基础的问题：
>
> **当前我们到底有没有拿到“方法学上有效”的实验结果？**

---

## 1. 先给结论

当前结论需要分三层说：

1. `seed=43` 的**匹配训练 + 匹配评估**已经跑通，这部分是有效的。
2. `seed=43` 的**匹配训练 + 匹配规划搜索**也已经跑通，这部分可以作为“预测流场上的规划能力”证据。
3. 但 `SWE-PINN + A*` 路径一旦统一 replay 到真实流场，成功率仍明显不足，因此它**还不能直接作为最终导航收益主表**。

换句话说：

- 之前“单个 `seed=42` checkpoint 跨 `generator_seed` 扫描”的做法，不能算正式多 seed 主表。
- 现在已经拿到了第一份真正有效的 `seed=43` 配套结果。
- 但最终论文主张若要落在“真实流场中的导航收益”，还需要把 replay / 闭环执行这一层补强。

---

## 2. 本轮做了什么

### 2.1 训练与评估入口补了 `generator_seed`

已修改：

- `algorithms/swe_pinn/train_tidal_pinn.py`
- `algorithms/swe_pinn/evaluate_pinn.py`

这样后续实验终于可以做到：

- 用 `generator_seed = 43` 生成训练场
- 用同一个 `generator_seed = 43` 评估重建
- 再用同一个 `generator_seed = 43` 做规划

这才是方法学上自洽的单 seed 实验。

### 2.2 新训练出的有效 checkpoint

训练命令：

```bash
conda run -n auv python -m algorithms.swe_pinn.train_tidal_pinn \
    --generator_seed 43 \
    --max_velocity 1.8 \
    --save_path algorithms/swe_pinn/output/checkpoints/seed43_strongflow_pinn/tidal_pinn
```

训练结果：

- `algorithms/swe_pinn/output/checkpoints/seed43_strongflow_pinn/tidal_pinn_adam.pt`
- `algorithms/swe_pinn/output/checkpoints/seed43_strongflow_pinn/tidal_pinn_lbfgs.pt`
- `algorithms/swe_pinn/output/checkpoints/seed43_strongflow_pinn/tidal_pinn_final.pt`

训练收敛情况：

- Adam 最终：`total ≈ 0.3859`
- L-BFGS 最终：`total ≈ 0.0983`

---

## 3. 重建层结果：有效

评估命令：

```bash
conda run -n auv python -m algorithms.swe_pinn.evaluate_pinn \
    --model algorithms/swe_pinn/output/checkpoints/seed43_strongflow_pinn/tidal_pinn_final.pt \
    --generator_seed 43 \
    --max_velocity 1.8 \
    --output_dir algorithms/swe_pinn/result/seed43_strongflow_eval
```

结果目录：

- `algorithms/swe_pinn/result/seed43_strongflow_eval`

关键结果：

### 3.1 内插均值

| 方法 | RMSE (m/s) |
|------|------------|
| `PINN` | `0.2003` |
| `Harmonic+Interp` | `0.1801` |
| `GP` | `0.3801` |
| `Linear Interp` | `0.6025` |
| `Climatology` | `0.6609` |
| `Zero` | `0.6614` |

### 3.2 外推均值

| 方法 | RMSE (m/s) |
|------|------------|
| `PINN` | `0.2426` |
| `Harmonic+Interp` | `0.2281` |
| `GP` | `9.6055` |
| `Linear Interp` | `0.8374` |
| `Climatology` | `0.8336` |
| `Zero` | `0.8320` |

这说明：

- 这份 `seed=43` 模型明显优于 `Linear / Climatology / Zero`
- `GP` 在外推上依旧失控
- 当前最强对手仍是 `Harmonic+Interp`
- 因而这份结果可以作为**有效的单 seed 重建实验**

但它也同时说明：

- 在 `seed=43, max_velocity=1.8` 这个场景里，`PINN` 还没有稳定超过 `Harmonic`
- 所以这份结果更适合被解释为“有效复现实验链路”，而不是“已经拿到最终最好重建主表”

---

## 4. 规划层结果：只能分两层解读

规划命令：

```bash
conda run -n auv python -m algorithms.swe_pinn.run_planning_task_suite \
    --model algorithms/swe_pinn/output/checkpoints/seed43_strongflow_pinn/tidal_pinn_final.pt \
    --tasks centerline,south_lane,north_lane \
    --phases 0,3,6,9 \
    --seeds 43 \
    --max_velocity 1.8 \
    --grid_resolution 500 \
    --time_step_h 0.2 \
    --max_expansions 30000 \
    --energy_speed_levels 1.0,1.5,2.0 \
    --output_dir algorithms/swe_pinn/result/seed43_strongflow_planning_suite
```

结果目录：

- `algorithms/swe_pinn/result/seed43_strongflow_planning_suite`

### 4.1 预测流场上的规划结果：有效

以 `energy` 模式为例：

| 任务 | DVL-Reactive | Oracle + A* | SWE-PINN + A* |
|------|--------------|-------------|---------------|
| `centerline` | `41812.3` | `20007.6` | `20346.6` |
| `south_lane` | `26572.7` | `19035.0` | `20420.7` |
| `north_lane` | `27657.6` | `17790.6` | `20610.8` |

这部分可以得出：

- `SWE-PINN + A*` 在匹配 seed 下明显优于 `DVL-Reactive`
- 同时接近 `Oracle + A*`
- 因而“前瞻规划价值”在预测流场上是成立的

### 4.2 统一 replay 到真实流场后的结果：目前还不够

聚合结果里最值得警惕的是：

| 任务 | `SWE-PINN + A* (replay)` time success | `SWE-PINN + A* (replay)` energy success |
|------|---------------------------------------|-----------------------------------------|
| `centerline` | `0.00` | `0.25` |
| `south_lane` | `0.25` | `0.00` |
| `north_lane` | `0.25` | `0.25` |

这说明：

- 规划器在“自己相信的流场”里可以找到很好的路径
- 但这些路径一旦在真实流场里开环回放，误差会被持续放大
- 当前结果更像是“预测模型已经足够指导搜索”，但**还不够支撑开环执行**

因此：

- 这部分结果**不能直接当最终导航收益主表**
- 它只能作为“规划层潜力已存在，但执行闭环尚未收口”的证据

---

## 5. 对“实验是否有效”的最终判断

截至 `2026-04-10`，可以明确这样划分：

### 有效

1. `seed=43` 的匹配训练
2. `seed=43` 的匹配重建评估
3. `seed=43` 的预测流场规划对比

### 无效或不能直接当主表

1. 单个 `seed=42` checkpoint 跨 `generator_seed=43/44` 的 sweep
2. 只看 `SWE-PINN + A*` 规划代价、不看 replay，就把它当最终导航收益

### 当前最诚实的说法

> 现在我们已经有了**方法学上有效的单 seed 强流实验**，但还没有拿到**足够强的真实流场 replay/闭环导航主表**。

---

## 6. 下一步不该再含糊

从当前结果看，下一步最该做的是下面二选一：

1. **闭环路线**
   - 给规划器加周期重规划 / MPC / receding-horizon replay
   - 目标：把 `SWE-PINN + A* (replay)` 成功率拉上来

2. **多 seed 重建路线**
   - 继续补 `seed=44`、`seed=45` 的匹配 checkpoint
   - 先把“重建层多 seed 稳定性”做扎实

如果目标是尽快得到可发表主表，我更推荐先走：

**重建层多 seed 稳定性 + 规划层单 seed 有效主表**

而不是马上把论文主结论压在当前 replay 上。
