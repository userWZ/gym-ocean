---
title: 残差强化学习 (Residual RL) 实施方案
version: 2.1.0
created: 2026-02-28
updated: 2026-04-19
author: Wang Zihao
status: published
---

# 残差强化学习 (Residual RL) 实施方案

## 一、研究概述

### 1.1 核心思想

传统 RL 从零学习 AUV 控制策略 `u = pi_RL(s)`，容易带来高训练成本和训练初期安全风险。Residual RL 将控制问题拆成“可靠默认控制 + 可学习修正”：

```text
u = u_base + alpha * delta_u
```

其中 `u_base` 来自 PID、PD、LQR 或 LOS-PID 控制器，`delta_u` 由 RL 学习。这样在 RL 输出较弱或训练早期，系统仍有经典控制器兜底。

当前论文主线采用四任务矩阵：

- PathFollowing
- Hover
- TrajectoryTracking
- TerrainFollowing

Docking 的配置和 `docking_pid` 适配器保留，但按 `CURRENT_FOCUS.md` 暂缓，不进入默认训练、评估、分析和论文主结论。

### 1.2 双技术路线

| 模式 | 融合公式 | 用途 |
|------|---------|------|
| Additive (Res-PPO) | `u = u_base + alpha * delta_u` | 固定残差幅度修正，默认 `alpha=0.3` |
| Adaptive (AR-PPO) | `u = g * u_RL + (1-g) * u_base` | 由策略学习每步融合权重 |

AR-PPO 的策略动作空间为 `[u_RL, gate_raw]`，wrapper 将最后一维映射为：

```text
g = sigmoid(gate_scale * gate_raw + gate_init_beta)
```

默认 `gate_scale=10.0`、`gate_init_beta=-2.0`，使初始策略偏向经典控制器。gate 是 PPO 策略动作的一部分，参与策略梯度学习；`GatingNetwork` 和 `AdaptiveResidualExtractor` 仅保留为解释性分析或后续消融模块，不再作为默认 AR-PPO gate 来源。

### 1.3 当前代码状态

| 组件 | 代码路径 | 状态 |
|------|---------|------|
| PathFollowing PID | `algorithms/baseline/classical/path_following/pid.py` | 已实现 |
| Hover PID / LQR | `algorithms/baseline/classical/hover/` | 已实现 |
| TrajectoryTracking PD | `algorithms/baseline/classical/trajectory_tracking/pd.py` | 已实现 |
| TerrainFollowing LOS-PID | `algorithms/baseline/classical/terrain_following/pid.py` | 已实现 |
| Docking PID | `algorithms/baseline/classical/docking/pid.py` | 已实现，暂缓进入主线 |
| Residual wrappers | `gym_ocean/envs/wrappers/residual/wrapper.py` | 已实现 Additive / Adaptive |
| Baseline adapters | `gym_ocean/envs/wrappers/residual/baseline_adapters.py` | 已实现 |
| 四任务注册表 | `algorithms/residual_rl/registry.py` | 已实现 |
| 训练脚本 | `algorithms/residual_rl/train_residual.py` | 支持 Additive / Adaptive |
| 综合评估 | `algorithms/residual_rl/evaluate.py` | 已记录 gate、残差、能耗、平滑度 |
| 论文实验编排 | `algorithms/residual_rl/run_paper_experiments.py` | 已统一 output/result 路径 |
| 消融与分析 | `algorithms/residual_rl/run_ablation.py`, `analyze_results.py`, `analyze_gating.py` | 已接入注册表 |

---

## 二、系统架构

### 2.1 Additive Residual 数据流

```text
observation
   |
   +--> baseline controller --> u_base
   |
   +--> PPO policy -----------> delta_u

u_final = clip(u_base + alpha * delta_u_scaled)
```

`ResidualRLWrapper` 会在观测末尾附加 `u_base`，使策略知道经典控制器当前打算怎么做。

### 2.2 Adaptive Blending 数据流

```text
observation
   |
   +--> baseline controller --> u_base
   |
   +--> PPO policy -----------> [u_RL, gate_raw]

gate_value = sigmoid(gate_scale * gate_raw + gate_init_beta)
u_final = clip(gate_value * u_RL + (1 - gate_value) * u_base)
```

wrapper 在 `info` 中记录：

- `gate_raw`
- `gate_value`
- `baseline_action`
- `rl_action`
- `combined_action`
- `residual_action`
- `residual_norm`

这些字段是后续证明“gate 被策略训练出来”的主要证据。

### 2.3 观测空间增强

```python
augmented_obs = np.concatenate([original_obs, baseline_action])
```

增强观测使策略可以学习“何时跟随 PID，何时反向修正，何时放大/减小控制量”。在 adaptive 模式下，动作空间维度为原环境动作维度 `d` 加 `1` 个 gate 维度。

---

## 三、训练管线

### 3.1 Stage I: PID 数据收集

使用 `algorithms/residual_rl/collect_pid_data.py` 收集经典控制器轨迹，默认写入：

```text
algorithms/residual_rl/output/pid_rollouts/
```

### 3.2 Stage II: 行为克隆预训练

使用 `algorithms/residual_rl/pretrain_bc.py` 做 PID-data warm-start。预训练消融只用于 Res-PPO-BC，不进入完整主矩阵。

### 3.3 Stage III: Online PPO 训练

主入口包括：

```bash
python3 algorithms/residual_rl/train_residual.py --mode additive
python3 algorithms/residual_rl/train_residual.py --mode adaptive
python3 algorithms/residual_rl/run_paper_experiments.py --all --seeds 42 43 44
```

训练产物统一写入：

```text
algorithms/residual_rl/output/
```

---

## 四、评估系统

`algorithms/residual_rl/evaluate.py` 负责统一评估经典基线、Pure PPO、Res-PPO 和 AR-PPO。

### 4.1 通用指标

| 指标 | 说明 |
|------|------|
| Return | episode 累计回报 |
| Success Rate | 成功完成率 |
| Episode Length | 平均步数 |
| Termination Breakdown | success / collision / timeout / deviation 等终止原因 |

### 4.2 任务级 KPI

| 任务 | KPI |
|------|-----|
| PathFollowing | `cross_track_error` RMSE, `heading_error` RMSE, `progress_pct` |
| Hover | `position_error` RMSE, `max_stable_steps`, `stability_progress` |
| TrajectoryTracking | `position_error_norm` RMSE, `time_progress`, `trajectory_complete` |
| TerrainFollowing | `clearance_error` RMSE, `cross_track_error` RMSE, `progress_pct` |

### 4.3 残差与 gate 指标

| 指标 | 说明 |
|------|------|
| `residual_norm_mean` | 平均实际介入强度 `||u_final - u_base||` |
| `residual_active_ratio` | 残差超过阈值的时间比例 |
| `gate_raw_mean` | policy 输出的原始 gate 均值 |
| `gate_value_mean` | sigmoid 后的融合权重均值 |
| `action_smoothness_mean` | 执行动作平滑度 |
| `energy_sum_mean` | episode 能耗或功率累计 |

评估与分析结果统一写入：

```text
algorithms/residual_rl/result/
```

---

## 五、实验矩阵

### 5.1 主实验

| 任务 | 难度 | 方法 | 训练步数 |
|------|------|------|---------|
| PathFollowing | calm / moderate / rough | PID, Pure PPO, Res-PPO, AR-PPO | 500K / 500K / 1M |
| Hover | calm / moderate / rough | PID, Pure PPO, Res-PPO, AR-PPO | 500K / 1M / 1M |
| TrajectoryTracking | calm / moderate / rough | PD, Pure PPO, Res-PPO, AR-PPO | 500K / 500K / 1M |
| TerrainFollowing | calm / moderate / rough | LOS-PID, Pure PPO, Res-PPO, AR-PPO | 1M / 1M / 1.5M |

默认 seeds 为 `42, 43, 44`，默认每模型评估 `50` episodes。

### 5.2 消融实验

| 消融 | 设置 | 任务 |
|------|------|------|
| `alpha` | `0.1, 0.2, 0.3, 0.5` | PathFollowing moderate, Hover moderate |
| gate 初始化 | `beta=-3, -2, -1, 0` | PathFollowing moderate |
| PID warm-start | Res-PPO vs Res-PPO-BC | PathFollowing moderate, TerrainFollowing moderate |
| 鲁棒性 | train calm, eval calm/moderate/rough | PathFollowing, Hover, TerrainFollowing |

---

## 六、文件结构

```text
gym_ocean/envs/wrappers/residual/
├── __init__.py
├── wrapper.py                      # ResidualRLWrapper + AdaptiveResidualRLWrapper
├── gating.py                       # GatingNetwork + AdaptiveResidualExtractor (analysis/ablation)
└── baseline_adapters.py            # 统一 BaselineController 接口

algorithms/residual_rl/
├── registry.py                     # 四任务注册表与 output/result 根路径
├── train_residual.py               # Additive / Adaptive PPO 训练
├── evaluate.py                     # 综合评估
├── run_paper_experiments.py        # 主实验编排
├── run_ablation.py                 # 消融实验
├── analyze_results.py              # 表格与主图
├── analyze_gating.py               # gate 分布与相关性分析
├── collect_pid_data.py             # PID rollouts
├── pretrain_bc.py                  # BC warm-start
├── validate_envs.py                # 四任务环境验证
├── validate_adaptive.py            # AR-PPO gate 验证
├── output/                         # 训练产物
└── result/                         # 评估与分析产物

gym_ocean/config/residual_rl/
├── pf_calm.yaml / pf_moderate.yaml / pf_rough.yaml
├── hover_calm.yaml / hover_moderate.yaml / hover_strong.yaml
├── tt_calm.yaml / tt_moderate.yaml / tt_rough.yaml
├── tf_calm.yaml / tf_moderate.yaml / tf_rough.yaml
└── dock_calm.yaml / dock_moderate.yaml / dock_rough.yaml  # 暂缓资产
```

---

## 七、验证命令

```bash
python3 -m pytest tests/unit/envs/test_residual_rl.py -q
python3 algorithms/residual_rl/validate_envs.py
python3 algorithms/residual_rl/validate_adaptive.py
python3 -m py_compile algorithms/residual_rl/*.py
```

实验前建议再执行一次 quick check：

```bash
python3 algorithms/residual_rl/run_paper_experiments.py \
    --task path_following --difficulty calm \
    --method pid res_ppo ar_ppo --quick
```

---

## 八、参考文献定位

| # | 论文 | 在本项目中的角色 |
|---|------|----------------|
| 1 | Johannink et al., Residual RL for Robot Control | 加法残差方法论 |
| 2 | Silver et al., Residual Policy Learning | residual policy learning 理论背景 |
| 3 | Residual RL from Demonstrations | PID 数据 warm-start |
| 4 | Cal-QL / WSRL | 少样本在线微调与 conservative warm-start |
| 5 | DR-MPC | adaptive blending 灵感 |
| 6 | SAC-PID AUV path following | AUV 混合控制对照 |
| 7 | AUV offline RL under unknown currents | 海流鲁棒性与少数据对照 |
| 8 | AUV sim-to-real adaptive control | 可部署混合控制背景 |
