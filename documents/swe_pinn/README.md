---
title: PINN 研究文档导航
version: 1.5.0
created: 2026-03-01
updated: 2026-04-09
author: Codex
status: review
---

# PINN 研究文档

> **研究主题**：基于物理信息神经网络的潮流场重建与 AUV 能量最优路径规划

---

## 文档索引

| 文档 | 内容 |
|------|------|
| [01_research_proposal.md](01_research_proposal.md) | 研究背景、问题定义、核心创新点、论文定位 |
| [02_pinn_architecture.md](02_pinn_architecture.md) | PINN 技术方案：浅水方程约束、训练流程、数据同化 |
| [03_experiment_design.md](03_experiment_design.md) | 实验设计、对比方法、评估指标、预期结果 |
| [04_paper_outline.md](04_paper_outline.md) | 论文结构、章节主张、图表安排 |
| [05_roms_fvcom_limitations_for_pinn_ground_truth.md](05_roms_fvcom_limitations_for_pinn_ground_truth.md) | 数值海洋模式作为 Ground Truth 的局限分析 |
| [06_pinn_data_strategy_discussion.md](06_pinn_data_strategy_discussion.md) | 数据策略、场景切换、N-S 与 SWE 路线论证 |
| [07_final_execution_plan.md](07_final_execution_plan.md) | 当前最终执行计划、边界、不做项与 3 个月里程碑 |
| [08_execution_roadmap.md](08_execution_roadmap.md) | 当前执行路线图、实验矩阵、缺口排序与实施优先级 |
| [experiments/2026-04-09_reconstruction_round1_round4_summary.md](experiments/2026-04-09_reconstruction_round1_round4_summary.md) | Round 1~4 重建实验纪要、机制判断与下一步建议 |
| [experiments/2026-04-09_round5_time_encoding_fix_summary.md](experiments/2026-04-09_round5_time_encoding_fix_summary.md) | 时间编码修复后的 Round 5 对照实验与结论翻转 |
| [experiments/2026-04-09_planning_energy_cost_round1.md](experiments/2026-04-09_planning_energy_cost_round1.md) | 第二轮规划 smoke：时间/能量双模式 A* 与多档速度实验纪要 |
| [experiments/2026-04-09_dvl_reactive_phase_sweep_summary.md](experiments/2026-04-09_dvl_reactive_phase_sweep_summary.md) | `DVL-Reactive` 补齐后的相位扫频实验与场景判别结论 |
| [experiments/2026-04-09_centerline_task_comparison.md](experiments/2026-04-09_centerline_task_comparison.md) | 中心线穿越任务与 `wait` 机制对照实验 |
| [experiments/2026-04-09_stronger_flow_multitask_suite.md](experiments/2026-04-09_stronger_flow_multitask_suite.md) | 强流多任务统计实验，筛选规划主表候选任务集 |
| [experiments/2026-04-10_seed43_strongflow_validation.md](experiments/2026-04-10_seed43_strongflow_validation.md) | `seed=43` 匹配训练、匹配评估与强流规划有效性验证 |

---

## 核心思路（一句话）

AUV 仅依赖**稀疏浮标测量 + 自身 DVL**，通过浅水方程约束的 SWE-PINN 重建时变潮流场，再交给 Time-Expanded A* 求解**能量最优的过境路线和时机**。

---

## 关键背景结论

- **为什么不做涡旋主线**：当前研究对象是强潮流海峡的深度平均潮流重建，不把中小尺度涡旋作为第一阶段主线
- **为什么选潮流**：近海潮流流速 0.5~2 m/s，与 AUV 自身速度（1.5~2.5 m/s）同量级，对能耗影响可达 20~100%
- **为什么不用旧 N-S 损失**：旧方案是面向涡旋/近体流场的历史分支；当前主线改用浅水方程，更适合潮流海峡
- **如何避免循环论证**：PINN 仅输入稀疏点测量，用物理方程外推全域，不访问完整仿真流场

## 研究主线

1. 第一阶段只做解析潮流生成器上的最小闭环：稀疏观测 -> SWE-PINN -> Time-Expanded A* -> 能耗对比。
2. 第二阶段再接入真实观测数据，处理 ADCP / HF 雷达 / DVL 观测算子差异。
3. 相关训练、评估和实验脚本统一放在 `algorithms/swe_pinn/`，不在 `gym_ocean/` 中新增 PINN 算法实现。

## 当前实现现状

- `algorithms/swe_pinn/` 已经完成一套可维护源码重构，包含解析潮流生成器、稀疏采样器、SWE-PINN、训练器、推理器、机载 observer、A* 规划器及实验入口脚本。
- 当前训练与评估链路已经能直接运行，不再依赖缺失的 `gym_ocean.pinn` 源码。
- 当前评估脚本已实现的重建基线包括 `Zero`、`Climatology`、`fair Linear Interp`、`Harmonic + Spatial Interp` 和 `GP (spatiotemp)`。
- 当前规划脚本已经能够直接运行 `Baseline-Straight`、`DVL-Reactive`、`SWE-PINN + A*` 和 `Oracle + A*`，并支持 `time/energy` 双代价模式与多档对水速度。
- 多任务统计脚本 `run_planning_task_suite.py` 已支持多任务、多时相，并已补充 `--seeds` 入口；但若要做正式 generator 多 seed 主表，仍需为每个 seed 配套重训的 PINN checkpoint。

## 最新实验结论

- 截至 2026-04-09，已经确认早期 `round1 ~ round4` 结果受到一个时间傅里叶编码缺陷污染：训练时没有把 `t_scale=total_hours` 正确传入 `TidalPINN`。
- 修复该缺陷后，`Pure NN` 与 `PINN` 的表现均显著提升，且默认 `PINN` 已经在外推上优于 `Pure NN`。
- 修复后的关键结果是：
  - `round5_A_pure_nn_fixed_timeenc`：外推均值 `RMSE = 0.2000`
  - `round5_B_pinn_fixed_timeenc`：外推均值 `RMSE = 0.1289`
  - `round5_C_weak_pde_fixed_timeenc`：外推均值 `RMSE = 0.1415`
- 第二轮规划 smoke 进一步验证了时间/能量双模式：
  - `SWE-PINN + A* [time]`：`3.9869 h`
  - `SWE-PINN + A* [energy]`：`5.3486 h`，`energy proxy = 19254.9`
  - 相比直线盲飞，时间收益 `83.4%`，能量收益 `93.4%`
- `DVL-Reactive` 已补齐，并在起航时相 sweep 中暴露出一个更重要的结论：
  - 当前海峡任务对“前瞻能力”的区分度还不够
  - 多个时相下，`DVL-Reactive` 已可逼近 `Oracle`
- 中心线穿越任务进一步说明：
  - 改任务几何后，`SWE-PINN + A*` 已开始稳定优于 `DVL-Reactive`
  - 但 `wait` 在当前真实生成器下尚未自然激活
- 强流 `max_velocity=1.8` 的多任务统计进一步表明：
  - `diagonal` 不适合作主表
  - `centerline / south_lane / north_lane` 在 `energy` 模式下更能稳定拉开 `DVL-Reactive`
  - `SWE-PINN + A*` 与 `Oracle + A*` 的能耗差距约维持在 `8%` 左右，明显优于 `DVL-Reactive`
- 随后的 replay 与 generator seed 扫描也暴露出一个方法学约束：
  - 不能直接拿单个 `seed=42` 的 SWE-PINN checkpoint 去跨 generator seed 做正式主表
  - 若 generator seed 变化，必须为每个 seed 重新训练或提供匹配 checkpoint
- 因此当前主线重新回到可行状态；当前重点应转到更强基线、多种子统计和规划收益固化。
- 详细记录见：[experiments/2026-04-09_round5_time_encoding_fix_summary.md](experiments/2026-04-09_round5_time_encoding_fix_summary.md)
- 规划双模式实验见：[experiments/2026-04-09_planning_energy_cost_round1.md](experiments/2026-04-09_planning_energy_cost_round1.md)
- `DVL-Reactive` 相位扫频见：[experiments/2026-04-09_dvl_reactive_phase_sweep_summary.md](experiments/2026-04-09_dvl_reactive_phase_sweep_summary.md)
- 中心线任务与 `wait` 对照见：[experiments/2026-04-09_centerline_task_comparison.md](experiments/2026-04-09_centerline_task_comparison.md)
- 强流多任务筛选见：[experiments/2026-04-09_stronger_flow_multitask_suite.md](experiments/2026-04-09_stronger_flow_multitask_suite.md)

## 当前最小执行顺序

1. 固化 `PINN / Pure NN / Harmonic / GP` 的多 seed 主表，确认重建结论稳健。
2. 使用真实 `SWE-PINN + A*` 继续做规划闭环统计，不再依赖 `mock PINN`。
3. 基于已筛出的强流任务集，先固化 `seed=42` 下的有效主表，再补“每 seed 对应重训 checkpoint”的真正多 seed 主表。
4. 在规划层任务集稳定后，再回头完善边界条件、在线同化和更强统计基线。
