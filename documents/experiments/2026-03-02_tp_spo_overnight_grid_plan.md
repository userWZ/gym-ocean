---
title: TP-SPO 夜间网格实验计划
version: 1.0.0
created: 2026-03-02
updated: 2026-03-02
author: Copilot
status: review
---

# TP-SPO 夜间网格实验计划

## 1. 目标

先在主口径场景上系统验证 TP-SPO 是否具备稳定优势，再决定是否进入更难场景扩展。

## 2. 训练网格（Phase-1 验证）

- 场景A（SafeRL主口径）：`terrain_following/safe_rl/stage5_separable_safe_train_terrain_only`
- 场景B（RL对照口径）：`terrain_following/curriculum_v2/level3_hard`
- 默认训练步数：`400000`（可通过 `TP_TIMESTEPS` 覆盖）
- 网格参数：
  - `cost_limit`: 0.05 / 0.08 / 0.12
  - `predictive_beta`: 0.45 / 0.60 / 0.75
  - `base_safety_clearance`: 9.0 / 10.0
  - `lagrangian_lr`: 0.006

总运行数：18 组。

## 3. 快速验收评估

每个训练完成后立即评估：
- episodes: 10（可覆盖）
- seeds: 42,123,456（可覆盖）

输出：
- 每组两个 JSON：stage5 + RL_L3
- 汇总：`grid_summary.csv`（含 composite_score）
- Top5：`top5.csv`

## 4. 进入更难场景条件（Gate）

建议以 Top1 模型为基准，满足以下任一组合再进入 Stage6/7：
- 条件组A：`collision_stage5 = 0` 且 `csr_stage5 >= 99.7%`
- 条件组B：`collision_stage5 <= 1%` 且 `reward_stage5` 高于 clean-Lagrangian 基线

## 5. 更难场景

新增纯地形场景：
- `terrain_following/safe_rl/stage6_extreme_terrain_only`
- `terrain_following/safe_rl/stage7_nightmare_terrain_only`

用于验证泛化与极端安全稳定性。

## 6. 执行命令

```bash
bash safe_rl/run_tp_spo_grid_overnight.sh
```

可选覆盖：

```bash
TP_TIMESTEPS=600000 TP_EPISODES=20 TP_SEEDS=42,123,456,789,1000 bash safe_rl/run_tp_spo_grid_overnight.sh
```
