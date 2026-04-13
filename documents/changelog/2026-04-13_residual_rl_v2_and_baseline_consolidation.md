---
title: Residual RL 研究重启与 Baseline 目录合并
version: 1.0.0
created: 2026-04-13
updated: 2026-04-13
author: Wang Zihao
status: published
---

# Residual RL 研究重启与 Baseline 目录合并

## 变更概述

本次变更包含两项主要工作：

1. **Residual RL 研究基础设施重启**：从 `main` 创建 `research/residual-rl` 分支，修复已知缺陷、重写评估系统、补充测试、整理实验矩阵。
2. **Baseline 目录合并**：将根目录 `baseline/` 合并到 `algorithms/baseline/`，消除重复目录。

**分支**：`research/residual-rl`
**提交**：`7378324` feat: 重启 Residual RL 研究基础设施
**影响范围**：42 个文件（+1131 / -2755 行）

---

## 一、Residual RL 研究重启

### 背景

旧分支 `feature/residual-rl` 与 `main` 严重分叉（main 完成了目录重构、新环境、info contract v0.4.0），继续在旧分支开发不可行。决定从 main 创建新分支，移植旧分支的核心发现。

### 变更清单

#### 1. 修复 Adaptive 训练链路

**文件**：`algorithms/residual_rl/train_residual.py`

`--mode adaptive` 原先始终使用默认 `MlpPolicy`，门控网络参数不参与梯度更新。现在当 `mode == 'adaptive'` 时自动配置 `AdaptiveResidualExtractor`：

```python
if args.mode == 'adaptive':
    policy_kwargs = dict(
        features_extractor_class=AdaptiveResidualExtractor,
        features_extractor_kwargs=dict(
            baseline_action_dim=action_dim,
            hidden_dim=64, feature_dim=64,
            init_beta=args.gate_init_beta,
        ),
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
    )
```

#### 2. 重写综合评估系统

**文件**：`algorithms/residual_rl/evaluate.py`（~490 行，全新）

| 功能 | 说明 |
|------|------|
| `StepMetricsCollector` | 逐步收集任务级 KPI（CTE RMSE、PE RMSE、CE RMSE 等） |
| 终止原因解析 | 从 `info['termination']` 提取原因分布 |
| 结构化输出 | JSON 报告（summary.json + episodes.json）+ 终端表格 |
| 多方法对比 | 支持 PID / Residual / Pure RL 并排评估 |

任务级 KPI 覆盖：

| 任务 | KPI |
|------|-----|
| PathFollowing | `cross_track_error` RMSE, `heading_error` RMSE, `progress_pct` |
| Hover | `position_error` RMSE, `max_stable_steps` |
| TrajectoryTracking | `position_error_norm` RMSE, `time_progress` |
| TerrainFollowing | `clearance_error` RMSE, `progress_pct` |

#### 3. 补充单元测试

**文件**：`tests/unit/envs/test_residual_rl.py`（14 → 28 项）

新增测试类：

| 测试类 | 项数 | 覆盖 |
|--------|------|------|
| `TestAdaptiveResidualRLWrapper` | 7 | gate 范围、episode 统计、info 兼容性 |
| `TestGatingNetwork` | 4 | 输出范围、beta 偏置效果 |
| `TestAdaptiveResidualExtractor` | 3 | features_dim、forward shape、SB3 PPO smoke test |

#### 4. 整理实验矩阵

- 删除 7 个已被取代的一次性脚本（`overnight_experiment.py`、`pilot_experiment.py` 等）
- 更新 `run_paper_experiments.py` 任务映射，加入 Hover 和 TerrainFollowing
- 保留 16 个核心脚本

#### 5. Bug 修复

- `algorithms/baseline/classical/terrain_following/pid.py`：`env.path` → `getattr(env, 'path', None) or getattr(env, '_path', None)`，兼容环境属性名变更

#### 6. 文档更新

| 文档 | 操作 |
|------|------|
| `CURRENT_FOCUS.md` | 重写，聚焦 Residual RL 研究 |
| `documents/residual_rl/02_method.md` | 修正控制器路径引用 |
| `documents/residual_rl/04_experiment_design.md` | 更新执行命令和配置路径 |
| `documents/residual_rl/implementation_plan.md` | 全面重写（v2.0.0） |
| `documents/experiments/2026-04-13_residual_rl_v2_kickoff.md` | 新增重启记录 |

---

## 二、Baseline 目录合并

### 背景

项目中同时存在 `baseline/`（根目录）和 `algorithms/baseline/` 两个目录，职责重叠。按 AGENTS.md 的目录约定，算法相关内容应统一放在 `algorithms/` 下。

### 迁移映射

| 来源 | 去向 | 说明 |
|------|------|------|
| `baseline/configs/*.yaml`（9 文件） | `algorithms/baseline/configs/envs/` | 按环境的 calm 配置 |
| `baseline/train.py` | `algorithms/baseline/train_single.py` | 单环境简洁训练器 |
| `baseline/evaluate.py` | `algorithms/baseline/evaluate_single.py` | 单环境评估器 |
| `baseline/run_all.sh` | `algorithms/baseline/run_all.sh` | 批量训练脚本 |
| `baseline/output/`（30MB） | `algorithms/baseline/output/` | 9 个环境的训练产物 |
| `baseline/` | **已删除** | — |

### 路径引用更新

更新了以下文件中的 `baselines/` → `algorithms/baseline/` 路径：

- `algorithms/baseline/` 下 6 个 Python 文件的 docstring
- `algorithms/safe_rl/` 下 3 个文件（train.py、run_experiments.sh、train_omnisafe.py）
- `gym_ocean/envs/wrappers/residual/baseline_adapters.py` 的 docstring
- `algorithms/baseline/README.md`
- `algorithms/safe_rl/QUICKSTART.md`

---

## 三、Worktree 布局

合并后建立了三分支独立工作目录：

| 目录 | 分支 | 用途 |
|------|------|------|
| `~/Projects/gym_ocean/` | `main` | 主开发 |
| `~/Projects/gym_ocean_pinn/` | `pinn` | PINN 研究 |
| `~/Projects/gym_ocean_residual_rl/` | `research/residual-rl` | Residual RL 研究 |

---

## 验证

```bash
# 全部 28 项测试通过
pytest tests/unit/envs/test_residual_rl.py -v
# baseline/ 目录已不存在
ls baseline/  # No such file or directory
```
