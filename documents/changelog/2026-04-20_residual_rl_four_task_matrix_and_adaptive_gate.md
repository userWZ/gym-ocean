---
title: Residual RL 四任务矩阵与可训练 Adaptive Gate 修复
version: 1.0.0
created: 2026-04-20
updated: 2026-04-20
author: Wang Zihao
status: published
---

# Residual RL 四任务矩阵与可训练 Adaptive Gate 修复

## 变更概述

本次变更将 Residual RL 研究基础设施从“已有 wrapper 和若干脚本”推进到可执行的论文级实验框架：

1. **统一四任务研究矩阵**：默认实验只包含 PathFollowing、Hover、TrajectoryTracking、TerrainFollowing；Docking 保留配置与适配器，但按 `CURRENT_FOCUS.md` 暂缓，不进入主实验、消融和分析。
2. **修复 AR-PPO 的 gate 训练语义**：`AdaptiveResidualRLWrapper` 不再依赖 wrapper 内部未训练 gate 网络，而是将 gate 暴露为 policy action 的最后一维，使 gate 真正由 PPO 策略梯度学习。
3. **统一训练与评估产物路径**：训练产物写入 `algorithms/residual_rl/output/`，评估、图表、表格和 gate 分析写入 `algorithms/residual_rl/result/`。
4. **补齐 TerrainFollowing rough 配置**：四个主任务均具备 calm / moderate / rough 三档配置，其中 TerrainFollowing rough 标记为 stress test。
5. **同步论文主线文档**：Residual RL 文档更新为 Additive Residual、Adaptive Blending、PID-data warm-start、四任务泛化的论文叙事。

---

## 一、Adaptive Gate 修复

### 背景

此前 adaptive 模式存在研究风险：gate 统计可能来自 wrapper 内部网络或未训练逻辑，而不是 RL policy 的真实输出。这样无法支撑“AR-PPO 学会何时信任 PID、何时让 RL 介入”的论文结论。

### 新语义

**文件**：`gym_ocean/envs/wrappers/residual/wrapper.py`

AR-PPO 的 action space 从原环境动作维度 `d` 扩展为 `d + 1`：

```text
policy_action = [u_rl, gate_raw]
gate_value = sigmoid(gate_scale * gate_raw + gate_init_beta)
u_final = gate_value * u_rl + (1 - gate_value) * u_base
```

默认参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `gate_init_beta` | `-2.0` | 初始偏向经典控制器 |
| `gate_scale` | `10.0` | gate sigmoid 斜率 |

wrapper 在每步 `info` 中记录：

- `gate_raw`
- `gate_value`
- `baseline_action`
- `rl_action`
- `combined_action`
- `residual_action`
- `residual_norm`
- `gate_scale`
- `gate_init_beta`

这些字段用于后续证明 gate 是策略输出的一部分，而不是固定或未训练网络的统计结果。

### 保留模块定位

**文件**：`gym_ocean/envs/wrappers/residual/gating.py`

`GatingNetwork` 与 `AdaptiveResidualExtractor` 仍保留，但定位调整为：

- 解释性分析模块
- 后续 feature-extractor 消融模块
- 非默认 AR-PPO gate 来源

---

## 二、四任务注册表

### 新增文件

**文件**：`algorithms/residual_rl/registry.py`

该注册表成为 Residual RL 实验矩阵的单一事实源，集中维护：

- active tasks
- 每个任务的环境类
- 默认 baseline controller
- calm / moderate / rough 配置
- full / quick 训练步数
- 默认 seeds 与评估 episodes
- `OUTPUT_ROOT` 与 `RESULT_ROOT`

### 默认任务矩阵

| 任务 | baseline | calm | moderate | rough |
|------|----------|------|----------|-------|
| PathFollowing | `pid` | `residual_rl/pf_calm` | `residual_rl/pf_moderate` | `residual_rl/pf_rough` |
| Hover | `hover_pid` | `residual_rl/hover_calm` | `residual_rl/hover_moderate` | `residual_rl/hover_strong` |
| TrajectoryTracking | `trajectory_tracking` | `residual_rl/tt_calm` | `residual_rl/tt_moderate` | `residual_rl/tt_rough` |
| TerrainFollowing | `los_pid` | `residual_rl/tf_calm` | `residual_rl/tf_moderate` | `residual_rl/tf_rough` |

Docking 的 `dock_*` 配置保留在 `gym_ocean/config/residual_rl/`，但不被注册表默认遍历。

---

## 三、TerrainFollowing Rough 配置

### 新增文件

**文件**：`gym_ocean/config/residual_rl/tf_rough.yaml`

新增 TerrainFollowing rough/stress-test 配置，使四任务均具备三档难度。该配置包含：

- rough ocean current
- rocky terrain preset
- 更长 episode 上限
- 更复杂 waypoint spread
- clearance tracking、terrain safety、obstacle、roll/pitch、smoothness、energy 等 reward 项

该配置用于强约束贴底航行压力测试。若训练早期不稳定，实验报告中应单独标注为 stress test，不与常规难度混为一谈。

---

## 四、训练、评估与分析脚本

### 主实验编排

**文件**：`algorithms/residual_rl/run_paper_experiments.py`

重写为四任务矩阵编排入口，支持：

- `--all`
- `--task`
- `--difficulty`
- `--method`
- `--seed`
- `--seeds`
- `--quick`
- `--gate-init-beta`
- `--gate-scale`

默认方法矩阵：

| method key | 论文名称 |
|------------|----------|
| `pid` | PID / PD / LQR classical baseline |
| `ppo` | Pure PPO |
| `res_ppo` | Res-PPO |
| `ar_ppo` | AR-PPO |

### 消融实验

**文件**：`algorithms/residual_rl/run_ablation.py`

支持以下消融：

| 消融 | 设置 |
|------|------|
| `scale_sensitivity` | `alpha={0.1, 0.2, 0.3, 0.5}`，PathFollowing/Hover moderate |
| `gate_init` | `beta={-3, -2, -1, 0}`，PathFollowing moderate |
| `pretrain_bc` | Res-PPO vs Res-PPO-BC，PathFollowing/TerrainFollowing moderate |
| `robustness` | train calm，eval calm/moderate/rough |

### 综合评估

**文件**：`algorithms/residual_rl/evaluate.py`

评估输出扩展为记录：

- `gate_raw`
- `gate_value`
- `residual_norm`
- `action_smoothness`
- `energy`
- 任务级误差 RMSE
- termination breakdown

### Gate 分析

**文件**：`algorithms/residual_rl/analyze_gating.py`

新增 gate 可解释性证据链：

- gate over time
- cross-task gate distribution
- gate 与任务误差的相关性
- gate 与 current magnitude 的相关性
- gate 与 residual norm/progress 的相关性
- `gate_correlation_summary.json`

### 结果分析

**文件**：`algorithms/residual_rl/analyze_results.py`

更新为读取四任务注册表和当前结果结构，生成：

- LaTeX 结果表
- 四任务 performance 图
- gate 分布图
- learning curve 图

---

## 五、PID 数据 Warm-start

### 数据采集

**文件**：`algorithms/residual_rl/collect_pid_data.py`

默认输出改为：

```text
algorithms/residual_rl/output/pid_rollouts/
```

并接入四任务注册表自动选择环境与 controller。

### BC 预训练

**文件**：`algorithms/residual_rl/pretrain_bc.py`

修复 BC 权重复制到 Stable-Baselines3 PPO policy branch 的映射逻辑：

- 按 `nn.Linear` 层顺序复制到 `mlp_extractor.policy_net`
- 最后一层复制到 `action_net`
- value branch 保持 PPO 初始化

该链路用于 `Res-PPO-BC` 预训练消融。

---

## 六、测试与验证

### 单元测试更新

**文件**：`tests/unit/envs/test_residual_rl.py`

测试数量从 28 项扩展为 31 项，新增或更新：

- adaptive action space 维度为 `原动作维度 + 1`
- `gate_raw=-1` 时执行动作接近 baseline
- `gate_raw=1` 时执行动作接近 RL action
- gate 随 policy 输出变化
- AR-PPO short smoke test 能训练并产生 gate 统计

### 验证脚本

**文件**：`algorithms/residual_rl/validate_adaptive.py`

修复 `sys.path` 为仓库根目录，避免导入旧安装包；验证：

- `GatingNetwork` 梯度流
- action-space gate 与 SB3 PPO 集成
- 512-step AR-PPO smoke training
- full episode gate trajectory logging

**文件**：`algorithms/residual_rl/validate_envs.py`

改为遍历四任务注册表，验证 12 个 active 配置：

- Config load
- Basic env step
- PID/PD/LQR baseline
- Additive wrapper
- Adaptive wrapper

### 已执行验证

```bash
python3 -m py_compile algorithms/residual_rl/*.py
python3 -m pytest tests/unit/envs/test_residual_rl.py -q
python3 algorithms/residual_rl/validate_envs.py
python3 algorithms/residual_rl/validate_adaptive.py
python3 algorithms/residual_rl/evaluate.py --task path_following --config residual_rl/pf_calm --episodes 5
python3 algorithms/residual_rl/run_paper_experiments.py --task path_following --difficulty calm --method pid --quick
python3 algorithms/residual_rl/analyze_results.py
```

验证结果：

| 命令 | 结果 |
|------|------|
| `pytest tests/unit/envs/test_residual_rl.py -q` | `31 passed, 1 warning` |
| `validate_envs.py` | `60/60 passed, 0 failed` |
| `validate_adaptive.py` | 全部 adaptive gating 验证通过 |
| 12 个注册配置加载 | 全部通过 |
| `evaluate.py --episodes 5` | 通过，结果写入 `algorithms/residual_rl/result/` |
| `run_paper_experiments.py --method pid --quick` | 通过，结果写入 `algorithms/residual_rl/result/paper/` |
| `analyze_results.py` | 通过；当前仅有单个 PID quick 结果，空图例 warning 属于数据稀疏提示 |

---

## 七、文档更新

更新以下 Residual RL 文档：

| 文档 | 主要内容 |
|------|----------|
| `documents/residual_rl/01_background.md` | 研究定位改为四任务 Residual RL 主线，Docking 暂缓 |
| `documents/residual_rl/02_method.md` | Adaptive gate 公式改为 action-space gate |
| `documents/residual_rl/03_task_environment.md` | 主任务改为 PathFollowing / Hover / TrajectoryTracking / TerrainFollowing |
| `documents/residual_rl/04_experiment_design.md` | 重写实验矩阵、消融、指标与命令 |
| `documents/residual_rl/implementation_plan.md` | 更新实施方案、文件结构与验证命令 |

---

## 八、影响范围

### 新增

- `algorithms/residual_rl/registry.py`
- `gym_ocean/config/residual_rl/tf_rough.yaml`
- `documents/changelog/2026-04-20_residual_rl_four_task_matrix_and_adaptive_gate.md`

### 主要修改

- `gym_ocean/envs/wrappers/residual/wrapper.py`
- `gym_ocean/envs/wrappers/residual/gating.py`
- `algorithms/residual_rl/*.py`
- `algorithms/residual_rl/*.sh`
- `tests/unit/envs/test_residual_rl.py`
- `documents/residual_rl/*.md`

### 产物约定

```text
algorithms/residual_rl/output/   # 模型、checkpoint、PID rollouts、BC 权重
algorithms/residual_rl/result/   # 评估 JSON、图表、表格、gate 分析
```

---

## 九、后续工作

1. 运行完整 3 seeds 主实验：

```bash
python3 algorithms/residual_rl/run_paper_experiments.py --all --seeds 42 43 44
```

2. 运行消融实验：

```bash
python3 algorithms/residual_rl/run_ablation.py --experiment scale_sensitivity
python3 algorithms/residual_rl/run_ablation.py --experiment gate_init
python3 algorithms/residual_rl/run_ablation.py --experiment pretrain_bc
python3 algorithms/residual_rl/run_ablation.py --experiment robustness
```

3. 完整实验结束后重新生成图表：

```bash
python3 algorithms/residual_rl/analyze_results.py
python3 algorithms/residual_rl/analyze_gating.py
```

4. 基于 3 seeds 完整结果撰写论文结论；quick run、single seed 和 TerrainFollowing rough stress test 不作为主定量 claim。
