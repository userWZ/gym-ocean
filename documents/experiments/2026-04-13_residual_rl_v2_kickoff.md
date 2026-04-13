---
title: Residual RL v2 研究重启记录
version: 1.0.0
created: 2026-04-13
updated: 2026-04-13
author: Wang Zihao
status: published
---

# Residual RL v2 研究重启记录

## 背景

`feature/residual-rl` 分支与 `main` 分支严重分叉：main 完成了大规模重构（目录结构、新环境、info contract v0.4.0），而旧分支仍基于过时架构。继续在旧分支上开发已不可行。

决定从 `main` 创建新分支 `research/residual-rl`，将旧分支的核心发现和修复移植过来。

## 从旧分支移植的关键发现

### 1. 评估缺陷（来自 `2026-03-03_residual_rl_evaluation_status.md`）

旧分支发现之前的 overnight 实验存在严重评估缺陷：
- 使用了错误的 info key（`is_success` 而非 `success`）
- 缺少终止原因分布统计
- 缺少任务级 KPI（CTE RMSE、位置误差等）
- `TrajectoryTracking` 可能因 `max_steps` 与 `trajectory_duration` 不匹配导致始终超时
- Docking 基线太弱，任务设计需调整

### 2. Adaptive 模式训练链路断裂

`train_residual.py` 在 `--mode adaptive` 时未接入 `AdaptiveResidualExtractor`，门控网络参数不参与梯度更新。仅 `run_paper_experiments.py` 的实现是正确的。

### 3. PID 控制器属性名不兼容

`terrain_following/pid.py` 访问 `env.path`，但环境使用 `env._path`。

## 本次重启完成的工作

### Phase 1: 分支创建与焦点切换
- 从 main 创建 `research/residual-rl` 分支
- 更新 `CURRENT_FOCUS.md` 聚焦残差 RL 研究

### Phase 2: 修复 Adaptive 训练链路
- `algorithms/residual_rl/train_residual.py`：当 `mode == 'adaptive'` 时，自动配置 `AdaptiveResidualExtractor` 作为 policy 的 features_extractor

### Phase 3: 重写评估系统
- `algorithms/residual_rl/evaluate.py`：全新的综合评估系统
  - `StepMetricsCollector`：逐步收集任务级 KPI
  - 终止原因解析（从 `info['termination']` 提取）
  - 结构化 JSON 报告（summary + episodes）
  - 终端表格汇总（含任务特定列）
  - 支持 PID / Residual RL / Pure RL 三种方法对比

### Phase 4: 补充测试
- `tests/unit/envs/test_residual_rl.py`：从 14 项扩展到 28 项
  - 新增 `TestAdaptiveResidualRLWrapper`（7 项）
  - 新增 `TestGatingNetwork`（4 项）
  - 新增 `TestAdaptiveResidualExtractor`（3 项，含 SB3 PPO smoke test）
- 修复 `terrain_following/pid.py` 的 `env.path` → `env._path` 兼容性

### Phase 5: 整理实验矩阵与脚本
- 删除 7 个已被取代的一次性脚本
- 更新 `run_paper_experiments.py` 的任务映射，加入 Hover 和 TerrainFollowing
- 保留 16 个核心脚本

### Phase 6: 更新文档
- 更新 `02_method.md`：修正控制器路径引用
- 更新 `04_experiment_design.md`：修正执行命令和配置路径
- 重写 `implementation_plan.md`：全面对齐当前代码（v2.0.0）
- 新增本文档

## 下一步

1. **E1 核心对比实验**：PathFollowing/Hover/TrajectoryTracking × PID/PPO/Res-PPO × calm/moderate/rough
2. **E2 Scale 消融**：在 PathFollowing moderate 上测试 α={0.1, 0.2, 0.3, 0.5}
3. **E3 Adaptive vs Additive**：AR-PPO vs Res-PPO 对比
4. **门控分析**：`analyze_gating.py` 可视化 gate value 与状态的关系

## 验证命令

```bash
# 全部测试通过
pytest tests/unit/envs/test_residual_rl.py -v  # 28 passed

# 综合评估（示例）
python algorithms/residual_rl/evaluate.py --task path_following --config residual_rl/pf_calm --episodes 10
```
