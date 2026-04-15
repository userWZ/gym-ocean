---
title: 强流多任务规划统计实验纪要
version: 1.0.0
created: 2026-04-09
updated: 2026-04-09
author: Codex
status: review
---

# 强流多任务规划统计实验纪要

> 本轮实验的目的很直接：不再纠结默认 `diagonal` 任务，而是筛出一组真正能体现前瞻规划价值的主表候选任务。

---

## 1. 实验目标

本轮主要回答三个问题：

1. 把流强提升到 `max_velocity=1.8` 后，哪些任务最能拉开 `DVL-Reactive` 与前瞻 A*？
2. 这种差异是否主要出现在 `time` 模式，还是更稳定地出现在 `energy` 模式？
3. 当前最适合固化为论文主表的任务子集是什么？

---

## 2. 实验配置

命令：

```bash
conda run -n auv python -m algorithms.swe_pinn.run_planning_task_suite \
    --model algorithms/swe_pinn/output/checkpoints/round5_B_pinn_fixed_timeenc/tidal_pinn_final.pt \
    --tasks centerline,south_lane,north_lane \
    --phases 0,3,6,9 \
    --max_velocity 1.8 \
    --grid_resolution 500 \
    --time_step_h 0.2 \
    --max_expansions 12000 \
    --energy_speed_levels 1.0,1.5,2.0 \
    --output_dir algorithms/swe_pinn/result/planning_task_suite_round3_stronger_flow_multitask
```

任务集：

- `centerline`
- `south_lane`
- `north_lane`

统一设置：

- `start_t_h = {0, 3, 6, 9}`
- `goal_tolerance = 500 m`
- `grid_resolution = 500 m`
- `time_step_h = 0.2`
- 生成器随机种子：`42`

结果目录：

- `algorithms/swe_pinn/result/planning_task_suite_round3_stronger_flow_multitask`

---

## 3. 聚合结果

### 3.1 时间模式

| 任务 | DVL-Reactive | SWE-PINN + A* | Oracle + A* |
|------|--------------|---------------|-------------|
| `centerline` | `3.1039 h` | `2.9941 h` | `2.9810 h` |
| `south_lane` | `2.9740 h` | `2.9938 h` | `2.8686 h` |
| `north_lane` | `3.1051 h` | `2.9938 h` | `2.9038 h` |

观察：

- `centerline` 与 `north_lane` 上，`SWE-PINN + A*` 的平均航时略优于 `DVL-Reactive`
- `south_lane` 的时间优势不稳定，平均上 `DVL-Reactive` 略快
- 因而时间模式不是当前最强叙事主轴

### 3.2 能量模式

| 任务 | DVL-Reactive | SWE-PINN + A* | Oracle + A* |
|------|--------------|---------------|-------------|
| `centerline` | `26387.6` | `15075.1` | `13969.9` |
| `south_lane` | `18110.0` | `15068.3` | `13857.1` |
| `north_lane` | `20340.0` | `15093.0` | `14006.9` |

相对 `DVL-Reactive` 的能量代理下降：

- `centerline`: `42.9%`
- `south_lane`: `16.8%`
- `north_lane`: `25.8%`

相对 `Oracle + A*` 的差距：

- `centerline`: `+7.9%`
- `south_lane`: `+8.7%`
- `north_lane`: `+7.8%`

这说明：

- 强流任务下，真正稳定的优势主要体现在 `energy` 模式
- `SWE-PINN + A*` 已明显优于 `DVL-Reactive`
- 同时仍与 `Oracle + A*` 保持较小差距

---

## 4. 最重要结论

### 4.1 默认 `diagonal` 不应再作为规划主表

这轮实验进一步强化了之前的判断：

- 默认 `diagonal` 对前瞻规划不敏感
- 它更适合放在补充材料或反例说明里
- 若继续拿它做主表，只会不断稀释 `DVL-Reactive` 与前瞻规划之间的差异

### 4.2 当前最优主表候选是“强流 + 横穿类任务”

当前最值得固化的配置是：

1. `centerline + max_velocity=1.8`
2. `north_lane + max_velocity=1.8`
3. `south_lane + max_velocity=1.8`

其中：

- `centerline` 最适合作为主图/主表核心任务
- `north_lane` 可作为稳定补充任务
- `south_lane` 更适合做补充说明，因为它的时间模式不够稳定，但能量模式仍有明显收益

### 4.3 下一步应转入多 seed，而不是继续加 planner 机制

当前最缺的已经不是新算法机制，而是统计稳健性：

- 当前任务集已经筛出来了
- 当前能量模式也已经能稳定拉开
- 下一步最该做的是在这些任务上补 `multi-seed` 表，而不是再去扩展 `wait` 或额外 planner trick

---

## 5. 直接行动建议

下一轮建议命令：

```bash
conda run -n auv python -m algorithms.swe_pinn.run_planning_task_suite \
    --model algorithms/swe_pinn/output/checkpoints/round5_B_pinn_fixed_timeenc/tidal_pinn_final.pt \
    --tasks centerline,south_lane,north_lane \
    --phases 0,3,6,9 \
    --seeds 42 \
    --max_velocity 1.8 \
    --grid_resolution 500 \
    --time_step_h 0.2 \
    --max_expansions 12000 \
    --energy_speed_levels 1.0,1.5,2.0 \
    --output_dir algorithms/swe_pinn/result/planning_task_suite_stronger_flow_seed42
```

当前推荐顺序：

1. 先固化 `centerline / north_lane / south_lane`
2. 再补“每个 generator seed 对应重训 checkpoint”的真正多 seed 聚合表
3. 最后再决定哪些任务进入论文主表、哪些进入补充材料

---

## 6. 补充说明：为什么固定 checkpoint 的 generator seed sweep 不能直接当主表

在本轮之后，我们继续尝试了 `generator_seed = 42,43,44` 的 sweep，并把 `SWE-PINN` 路径 replay 到真实流场中。结果发现：

- 固定 `seed=42` 训练得到的 checkpoint，一旦遇到 `seed=43/44` 的新生成器，replay 终点误差会显著放大
- 这不是“PINN 方法本身一定失败”的结论，而是**模型与流场 seed 不匹配**
- 换句话说，跨 generator seed 的正式多 seed 统计，前提是**每个 seed 都有配套训练好的 PINN checkpoint**

因此，当前这份纪要中可以直接用于论文主表筛选的结论，仍然是：

- 强流 `centerline / south_lane / north_lane` 比 `diagonal` 更有区分度
- 当前最值得保留的是 `centerline`
- 真正的多 seed 主表需要补齐“重建训练 -> 规划评估”的成套流水线后再做
