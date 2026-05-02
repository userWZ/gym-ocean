---
title: Residual RL Baseline 打磨与质量审计
version: 1.0.0
created: 2026-05-01
updated: 2026-05-01
author: Wang Zihao
status: published
---

# Residual RL Baseline 打磨与质量审计

## 变更概述

本次变更优先强化 Residual RL 研究所需的 classical baseline。目标不是让 baseline 取代 RL，而是保证 residual policy 有一个稳定、可解释、低风险的控制先验。

核心变化：

1. 修复 PathFollowing PID 未读取 `PathProgressTracker` 的问题，避免 residual 配置下退化为零动作。
2. 为 Hover PID 增加海流前馈与最小站位推力，使 calm / moderate station-keeping 可作为 residual prior。
3. 将 TrajectoryTracking baseline 改为使用 LOS `TrajectoryTracker` 误差，并重新调节巡航推力与横向 PD 增益。
4. 新增 `evaluate_baselines.py`，在训练前审计 baseline 是否足够作为 Residual RL prior。
5. 修复 TrajectoryTracking 评估指标读取，将 `position_error_magnitude` 归一记录为 `position_error_norm`。

## Baseline 状态

短预算审计命令：

```bash
python3 algorithms/residual_rl/evaluate_baselines.py --episodes 2 --seed 42
```

审计产物：

```text
algorithms/residual_rl/result/baseline_quality/20260501_231903/
```

结果摘要：

| Task | Difficulty | Controller | Status | Unsafe |
|------|------------|------------|--------|--------|
| PathFollowing | calm / moderate / rough | `pid` | ready | 0.0% |
| Hover | calm / moderate | `hover_pid` | ready | 0.0% |
| Hover | rough | `hover_pid` | needs_tuning | 50.0% |
| TrajectoryTracking | calm / moderate | `trajectory_tracking` | ready | 0.0% |
| TrajectoryTracking | rough | `trajectory_tracking` | needs_tuning | 100.0% |
| TerrainFollowing | calm / moderate / rough | `los_pid` | ready | 0.0% |

## 研究含义

当前 baseline 已经足以支撑先做 PathFollowing、Hover moderate、TrajectoryTracking moderate 与 TerrainFollowing 的 Residual RL pilot。Hover rough 与 TrajectoryTracking rough 暂时应作为强流压力测试或后续 baseline tuning 目标，不应直接拿来支撑主论文定量 claim。

## 验证

```bash
python3 -m pytest tests/unit/algorithms/test_classical_baselines.py tests/unit/algorithms/test_residual_baseline_quality.py -q
python3 -m pytest tests/unit/envs/test_residual_rl.py -q
python3 -m py_compile algorithms/residual_rl/evaluate.py algorithms/residual_rl/evaluate_baselines.py algorithms/baseline/classical/path_following/pid.py algorithms/baseline/classical/hover/pid.py gym_ocean/envs/wrappers/residual/baseline_adapters.py
```
