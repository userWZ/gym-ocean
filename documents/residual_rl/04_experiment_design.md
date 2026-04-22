---
title: 实验环境与设计
version: 2.1.0
created: 2026-03-01
updated: 2026-04-19
author: Wang Zihao
status: draft
---

# 实验环境与设计

## 一、实验总体目标

本研究验证“经典控制 + 学习残差”的 AUV 快速高效控制路线：经典控制器提供低风险、可解释的默认动作，RL 只学习海流、地形和任务误差下的非线性修正。当前论文主线只包含四个任务：PathFollowing、Hover、TrajectoryTracking、TerrainFollowing。Docking 配置和适配器保留为后续扩展资产，但不进入默认实验矩阵。

| RQ | 研究问题 | 对应实验 |
|----|---------|---------|
| RQ1 | Res-PPO 是否比 Pure PPO 更快达到 PID 性能，并在中/强海流下超过 PID？ | E1 |
| RQ2 | AR-PPO 是否能在 PID 足够好时少介入、PID 失效时提高 gate？ | E2, E6 |
| RQ3 | Residual RL 是否减少训练与评估中的碰撞、越界和大姿态偏差？ | E1, E4 |
| RQ4 | PID 数据 warm-start 是否减少 online 交互步数而不降低最终性能？ | E5 |
| RQ5 | 残差框架能否泛化到四类 AUV 控制任务？ | E1, E3 |

---

## 二、对比方法

主矩阵采用 PPO 系列方法，避免把算法差异和残差结构差异混在一起。SAC、TD3 等 off-policy 方法可作为后续扩展，不作为本文默认 claim 的证据来源。

| 方法 | 代号 | 架构 | 说明 |
|------|------|------|------|
| 经典基线 | **PID / PD / LQR** | `u = pi_base(s)` | 按任务自动选择 PID、PD 或 LQR，无训练 |
| 纯 PPO | **Pure PPO** | `u = pi_theta(s)` | 从零学习完整动作 |
| 加法残差 PPO | **Res-PPO** | `u = u_base + alpha * delta_u` | 默认 `alpha=0.3` |
| 自适应残差 PPO | **AR-PPO** | `u = g * u_RL + (1-g) * u_base` | policy 输出 `[u_RL, gate_raw]`，gate 由 PPO 直接训练 |
| 预训练残差 PPO | **Res-PPO-BC** | Res-PPO + PID 数据 warm-start | 只进入预训练消融，不进入完整主矩阵 |

AR-PPO 的 gate 定义为：

```text
g = sigmoid(k * gate_raw + beta)
```

默认 `k=10.0`、`beta=-2.0`，使初始策略偏向经典控制器。实验报告必须使用 `gate_raw` 和 `gate_value` 证明 gate 来自策略输出，而不是 wrapper 内部未训练网络。

---

## 三、任务矩阵

| 任务 | 基线控制器 | calm | moderate | rough | 论文定位 |
|------|-----------|------|----------|-------|---------|
| PathFollowing | PID / LOS | 500K | 500K | 1M | 主任务，验证路径跟踪与横向误差 |
| Hover | PID / LQR | 500K | 1M | 1M | 抗流 station-keeping |
| TrajectoryTracking | PD | 500K | 500K | 1M | 时间参数化轨迹跟踪 |
| TerrainFollowing | LOS-PID | 1M | 1M | 1.5M | 贴底/离底高度控制；rough 作为 stress test |

默认 seeds 为 `42, 43, 44`；每个模型评估 `50` episodes。quick run 只用于脚本与环境冒烟检查，不支撑论文定量结论。

---

## 四、指标体系

### 4.1 性能指标

| 指标 | 说明 |
|------|------|
| Return | episode 总回报 |
| Success Rate | 成功或任务完成 episode 占比 |
| Episode Length | 平均 episode 长度 |
| Progress / Time Progress | 路径或时间轨迹完成度 |
| CTE RMSE | PathFollowing / TerrainFollowing 横向误差 RMSE |
| Position Error RMSE | Hover / TrajectoryTracking 位置误差 RMSE |
| Clearance Error RMSE | TerrainFollowing 离底高度误差 RMSE |

### 4.2 安全指标

| 指标 | 说明 |
|------|------|
| Collision Rate | 碰撞终止比例 |
| Deviation Termination | 横向偏差、位置偏差或离底高度异常终止比例 |
| Min Clearance | TerrainFollowing 最小离底高度 |
| Max Roll / Pitch | 姿态安全边界 |
| Training Failures | 训练过程中累计失败 episode 或 unsafe termination |

### 4.3 效率与控制质量

| 指标 | 说明 |
|------|------|
| PID 90% / 100% 样本步数 | 达到 PID 性能阈值所需 online steps |
| Learning Curve AUC | 同预算下累计学习效率 |
| Energy | episode 能耗或功率累积 |
| Action Smoothness | `mean(||u_t - u_{t-1}||)` |
| Residual Norm | `||u_final - u_base||` |
| Residual Active Ratio | 残差范数超过阈值的步比例 |

### 4.4 可解释性指标

| 指标 | 说明 |
|------|------|
| Gate Distribution | `gate_value` 在任务、难度、seed 上的分布 |
| Gate-Error Correlation | gate 与 CTE、position error、clearance error 的相关性 |
| Gate-Current Correlation | gate 与局部海流强度的相关性 |
| Gate-Progress Profile | gate 随 episode progress / time progress 的变化 |

---

## 五、实验设计

### E1: 四任务主矩阵

**目的**：检验 Res-PPO / AR-PPO 相比 PID 和 Pure PPO 的性能、样本效率与安全性。

| 维度 | 设置 |
|------|------|
| 任务 | PathFollowing、Hover、TrajectoryTracking、TerrainFollowing |
| 难度 | calm、moderate、rough |
| 方法 | PID/PD/LQR、Pure PPO、Res-PPO、AR-PPO |
| Seeds | 42、43、44 |
| 评估 | 每个 seed 50 episodes |

**核心判据**：

- PathFollowing：Residual 方法在 moderate / rough 至少一个难度上超过 PID 和 Pure PPO，且收敛步数少于 Pure PPO。
- Hover：Residual 方法在中/强海流中降低位置误差或提高稳定保持时间。
- TrajectoryTracking：若 PD 基线较强，Residual 方法至少不明显劣化，并在能耗、平滑度或强流鲁棒性上提供增益。
- TerrainFollowing：Residual 方法降低 clearance error 或提高 progress，同时 collision / unsafe termination 不高于 Pure PPO。

### E2: Adaptive Blending 消融

**固定 `alpha` 消融**：在 PathFollowing moderate 与 Hover moderate 上比较 `alpha={0.1, 0.2, 0.3, 0.5}`。

**gate 初始化消融**：在 PathFollowing moderate 上比较 `beta={-3, -2, -1, 0}`。

**输出**：性能-安全 Pareto 图、gate 分布、gate 与任务误差相关性图。

### E3: 鲁棒性消融

训练条件与评估条件解耦，重点比较 train calm 后在 calm / moderate / rough 上的退化曲线。优先任务为 PathFollowing、Hover、TerrainFollowing。

| 训练 | 评估 | 方法 |
|------|------|------|
| calm | calm / moderate / rough | PID、Pure PPO、Res-PPO、AR-PPO |

### E4: 训练安全性

比较 Pure PPO 与 Res-PPO / AR-PPO 在训练期的 collision、deviation、out-of-bounds、unsafe termination 累积曲线。训练日志按固定窗口聚合，展示前 50K steps 与全训练期两类视图。

### E5: PID 数据 warm-start

使用 `collect_pid_data.py` 收集 PID 轨迹，使用 `pretrain_bc.py` 预训练残差策略，再进行 online PPO fine-tune。

| 对比 | 数据 | Online 训练 | 任务 |
|------|------|-------------|------|
| Res-PPO | 无 | 默认预算 | PathFollowing moderate、TerrainFollowing moderate |
| Res-PPO-BC | PID rollouts + BC | 默认预算或较低预算 | 同上 |

### E6: Gate 解释性分析

只对 AR-PPO 完整模型执行。分析 `gate_raw`、`gate_value`、`baseline_action`、`rl_action`、`combined_action`、`residual_norm` 与任务误差、海流强度、episode progress 的关系。

---

## 六、实验执行

### 6.1 产物路径

| 类型 | 路径 |
|------|------|
| 模型、checkpoint、TensorBoard、配置快照 | `algorithms/residual_rl/output/` |
| 评估 JSON、表格、图、gate 分析 | `algorithms/residual_rl/result/` |

### 6.2 可复现性

- 主结果必须来自 seeds `42, 43, 44` 的完整训练。
- 评估默认 `50` episodes，必要时可扩展为 `100` episodes 做稳定性确认。
- TerrainFollowing rough 保留为 stress test；若早期训练不稳定，报告中单独标注，不与常规难度混为一谈。
- 所有环境配置来自 `gym_ocean/config/residual_rl/`，四任务注册表由 `algorithms/residual_rl/registry.py` 统一维护。

### 6.3 执行命令

```bash
# 基础验证
python3 -m pytest tests/unit/envs/test_residual_rl.py -q
python3 algorithms/residual_rl/validate_envs.py

# 论文全实验
python3 algorithms/residual_rl/run_paper_experiments.py --all --seeds 42 43 44

# 快速冒烟检查
python3 algorithms/residual_rl/run_paper_experiments.py \
    --task path_following --difficulty calm \
    --method pid res_ppo ar_ppo --quick

# 单模型综合评估
python3 algorithms/residual_rl/evaluate.py \
    --task path_following --config residual_rl/pf_calm --episodes 50

# 消融实验
python3 algorithms/residual_rl/run_ablation.py --experiment scale_sensitivity
python3 algorithms/residual_rl/run_ablation.py --experiment gate_init
python3 algorithms/residual_rl/run_ablation.py --experiment robustness

# PID 数据与 BC 预训练
python3 algorithms/residual_rl/collect_pid_data.py \
    --task path_following --config residual_rl/pf_moderate
python3 algorithms/residual_rl/pretrain_bc.py \
    --task path_following --config residual_rl/pf_moderate

# 结果与 gate 分析
python3 algorithms/residual_rl/analyze_results.py
python3 algorithms/residual_rl/analyze_gating.py --task path_following --difficulty moderate
```

---

## 七、论文图表规划

| 优先级 | 图表 | 对应实验 |
|--------|------|----------|
| P0 | 四任务主结果表：Return / Success / 关键误差 / Safety | E1 |
| P0 | 学习曲线：Pure PPO vs Res-PPO vs AR-PPO | E1 |
| P0 | PathFollowing 与 TerrainFollowing 轨迹叠加图 | E1 |
| P1 | 性能-安全 Pareto 图：固定 `alpha` 与 AR-PPO | E2 |
| P1 | Gate 分布与 Gate-Error 相关性图 | E2, E6 |
| P1 | 训练安全曲线：累计 collision / deviation | E4 |
| P2 | PID warm-start 学习曲线 | E5 |
| P2 | 鲁棒性退化曲线：train calm, eval all | E3 |
| P2 | 失败案例分析：Residual 方法何时无收益 | E1, E6 |

---

## 八、论文结论边界

结论按任务分层判断，不强行要求四任务同等提升。主结论只使用完整 3 seeds 结果；quick run、单 seed、stress test 只用于调试或定性说明。若某任务中经典控制器已经很强，Residual RL 的有效收益可以体现为更低能耗、更平滑动作、更少 unsafe termination 或更强 rough 条件鲁棒性。
