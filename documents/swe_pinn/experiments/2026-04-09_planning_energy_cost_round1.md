---
title: 第二轮规划实验纪要：时间/能量双模式 A*
version: 1.0.0
created: 2026-04-09
updated: 2026-04-09
author: Codex
status: review
---

# 第二轮规划实验纪要：时间/能量双模式 A*

> 本文档记录 `TimeExpandedAStar` 从单一时间代价扩展到 `time/energy` 双模式后的第一轮 smoke 结果。

---

## 1. 本轮要回答的问题

本轮核心不是“把能量公式写进代码”，而是回答下面两个更关键的问题：

1. 如果动作空间仍然只有单一对水速度，能量代价是否只是时间代价乘常数？
2. 若加入多档对水速度，`energy` 模式是否会真的产生与 `time` 模式不同的策略？

当前结论是：

- **是的**，单一对水速度下，`E = v_r^3 dt` 与时间代价同构
- 因此本轮实现同步加入了 `speed_levels`
- 在多档速度下，`time` 与 `energy` 已经出现明确分化

---

## 2. 本轮实现

代码改动：

- `algorithms/swe_pinn/planner_astar.py`
  - 新增 `cost_mode={"time","energy"}`
  - 新增 `speed_levels`
  - 路径中显式记录 `u_cmd/v_cmd/vr/step_dt_s/step_cost`
- `algorithms/swe_pinn/run_optimal_planning_comparison.py`
  - 同时输出时间模式与能量模式
  - 保存 `travel_time_h`、`energy_proxy`、`search_time_s`
- `tests/unit/system/test_swe_pinn_planner_astar.py`
  - 验证固定速度时能量模式退化为时间模式
  - 验证多档速度时两种模式选择不同策略

本轮 `energy proxy` 定义为：

$$
E_{proxy} = \sum v_r^3 \cdot \Delta t
$$

说明：

- 这里只是推进能耗代理，不是带完整推进器模型的真实物理能量
- 但它已经足够表达“快艇式高推力”与“借流慢行”之间的结构性差异

---

## 3. Smoke 配置

命令：

```bash
conda run -n auv python -m algorithms.swe_pinn.run_optimal_planning_comparison \
    --device cpu \
    --grid_resolution 500 \
    --time_step_h 0.2 \
    --max_expansions 12000 \
    --output_dir algorithms/swe_pinn/result/planning_round2_energy_smoke
```

默认能量模式速度档位：

- `1.0 m/s`
- `1.5 m/s`
- `2.0 m/s`

统一任务：

- 起点：`(2000, 2000) m`
- 终点：`(18000, 8000) m`
- 起始时间：`2.0 h`
- 容差：`500 m`

---

## 4. 结果

结果目录：

- `algorithms/swe_pinn/result/planning_round2_energy_smoke`

关键结果如下：

| 方法 | 模式 | planner cost | 航行时间 (h) | energy proxy | 终点误差 (m) |
|------|------|--------------|---------------|--------------|--------------|
| `Baseline-Straight` | `time` | `24.0000 h` | `24.0000` | `291600.0` | `111107.1` |
| `Oracle + A*` | `time` | `4.0000 h` | `4.0000` | `48600.0` | `162.2` |
| `SWE-PINN + A* (plan)` | `time` | `3.9869 h` | `3.9869` | `48440.8` | `211.8` |
| `SWE-PINN + A* (replay)` | `time` | `3.9869 h` | `3.9869` | `48440.8` | `543.6` |
| `Baseline-Straight` | `energy` | `291600.0` | `24.0000` | `291600.0` | `111107.1` |
| `Oracle + A*` | `energy` | `19008.3` | `5.2801` | `19008.3` | `243.2` |
| `SWE-PINN + A* (plan)` | `energy` | `19254.9` | `5.3486` | `19254.9` | `208.8` |
| `SWE-PINN + A* (replay)` | `energy` | `19254.9` | `5.3486` | `19254.9` | `1285.3` |

相对 `Baseline-Straight`：

- `SWE-PINN + A* [time]` 时间收益：`83.4%`
- `SWE-PINN + A* [energy]` 能量收益：`93.4%`

---

## 5. 最关键解释

### 5.1 时间模式与能量模式已经真正分化

时间模式：

- 航时约 `3.99 h`
- `energy proxy ≈ 4.84e4`

能量模式：

- 航时约 `5.35 h`
- `energy proxy ≈ 1.93e4`

这说明能量模式没有继续追求最短时间，而是在潮流辅助下主动采用更低对水速度、接受更长过境时间，以换取显著更低的推进能耗代理。

### 5.2 `SWE-PINN` 与 `Oracle` 已经接近

无论是 `time` 还是 `energy` 模式：

- `SWE-PINN` 与 `Oracle` 的 planner cost 都已很接近
- 说明当前 `TidalPredictor` 已经足以支撑全局白盒规划

### 5.3 replay 误差仍需继续盯

当前 `PINN replay`：

- 时间模式终点误差约 `543.6 m`
- 能量模式终点误差约 `1285.3 m`

这还在 smoke 可接受范围内，但说明：

- 当策略更加依赖“低速借流”时，对流场误差会更敏感
- 后续若要把能量模式做成论文主图，需要加入多 seed、多任务点统计，而不是只看单个场景

---

## 6. 本轮后结论

截至 `2026-04-09`：

1. A* 的能量代价版本已经不再是“文档里的 TODO”，而是可运行实现
2. 单一速度下能量代价退化为时间代价的问题，已经通过 `speed_levels` 被显式解决
3. `SWE-PINN` 已经能在时间最优与能量最优两种规划目标下接近 `Oracle`

因此下一步最合理的方向不是继续打磨 cost 公式，而是：

1. 补 `DVL-Reactive`
2. 做多 seed / 多起终点规划统计
3. 增加 regret、成功率、终点误差分布等规划层指标

---

## 7. 相关产物

- `algorithms/swe_pinn/result/planning_round2_energy_smoke/planning_summary.csv`
- `algorithms/swe_pinn/result/planning_round2_energy_smoke/planning_time_comparison.png`
- `algorithms/swe_pinn/result/planning_round2_energy_smoke/planning_energy_comparison.png`
