---
title: Safe-RL 系统实验与审计产物强化
version: 1.0.0
created: 2026-05-02
updated: 2026-05-02
author: Wang Zihao
status: draft
---

# Safe-RL 系统实验与审计产物强化

本次变更把 CA-MT-SafePPO 的系统实验从一次性 pilot 扩展为可复用的实验 runner 与配置矩阵。
当前结果仍默认标记为 `exploratory_only`，不支撑论文 claim；正式结论必须等待环境验证、
多 seed confirmation、audit 和 `verified_results.jsonl` 注册。

## 主要变化

- `algorithms/safe_rl/systematic_experiments.py` 增加审计字段与 artifact layout：
  `RUN_CONTEXT.json`、`METHOD_CONTEXT.json`、`ENV_DEPENDENCIES.json`、`TRAINING_CONTRACT.md`、
  `EXPERIMENT_PLAN.md`、`index.json`、`metrics/results_summary.json`。
- 系统实验 summary 固定携带 `env_validation_id`、`exploratory_only`、`git_commit`、
  `config_hash`、`train_seconds`、`eval_seconds`、`run_status`。
- 增加聚合产物：按任务/算法聚合表、相对 PPO delta 表、per-constraint violation 表、
  Pareto 点表、failed run 表、`reports/EXPLORATORY_SUMMARY.md` 和
  `claims/CLAIMS_FROM_RESULTS.md`。
- `systematic_experiments.yaml` 新增 `stress_v1`、`ablation_v1`、
  `paper_full_with_external_baselines` 三个 suite。
- 五个核心任务新增 `safe_rl/stress_constraints.yaml` 压力场景，用于优先激活安全约束。
- CA-MT-SafePPO 训练入口增加 `constraint_mode` 与 `pid_update` 开关，支持去 PID 和标量 cost
  消融。
- 新增 `algorithms/safe_rl/validate_envs.py`，为 Safe-RL core/stress preset 生成
  `analysis/env_validation/result/<env_validation_id>/` 标准环境验证证据。
- 系统实验正式 suite 会检查 `env_validation_id` 是否存在且 verdict 非 failed；`paper_full`
  与 `paper_full_with_external_baselines` 已引用
  `safe_rl_env_validation_20260502_safe_rl_core_stress`。

## 研究纪律

- `systematic_pilot_20260501_rerun` 只证明训练/评估链路可运行。
- 若 `study_v1` 或 `stress_v1` 继续出现 success 全 0 或 cost 大量为 0，应先修正场景和评估协议，
  不应直接扩大训练预算。
- OmniSafe PPOLag/CPO/FOCOPS 已进入 formal suite 配置，但系统 runner 仍需要后续补齐
  policy-level adapter，才能产出与自研方法完全同口径的 success/CSR/cost 指标。

## 已执行实验

- `systematic_study_v1_20260502`：5 任务 × 3 算法 × 2 seeds × 2048 steps，30/30 完成，
  0 failed。所有任务 success rate 仍为 0，说明该预算只能验证链路和安全信号，不能支撑性能 claim。
- `systematic_stress_v1_20260502_rerun`：5 个 stress 任务 × 2 算法 × 2 seeds × 2048 steps，
  20/20 完成，0 failed。terrain/path/hover/docking/depth 均出现非零约束成本，用于后续安全优先
  调参与 ablation。
- `systematic_ablation_v1_20260502_smoke`：5 个 stress 任务 × 4 个 CA-MT-SafePPO 变体
  × 2 seeds × 2048 steps，40/40 完成，0 failed。该 smoke 证明去 PID、标量 cost 和无课程
  配置可以完整跑通；2048-step 下去 PID/无课程与主方法几乎相同，只能作为链路验证，
  不能作为消融结论。
- `safe_rl_env_validation_20260502_safe_rl_core_stress`：10 个 Safe-RL preset
  通过 API/schema、seed determinism、random rollout、cost_terms schema 和 256-step PPO
  trainability smoke，verdict 为 `validated`。
- 三个短预算训练 run 的 `exploratory_only` 均为 `true`。后续 formal suite 已可引用
  `safe_rl_env_validation_20260502_safe_rl_core_stress`，但仍需要多 seed confirmation、audit 和
  verified registry 才能支撑论文 claim。

## 验证命令

```bash
python3 -m pytest tests/unit/algorithms/test_systematic_experiments.py -q
python3 -m pytest tests/unit/ -q
python3 -m pytest tests/integration/test_info_contract.py tests/unit/envs/test_safe_rl_wrapper.py -q
python3 -m pytest tests/integration/test_complete_simulation.py -k "safe" -q
python3 algorithms/safe_rl/systematic_experiments.py --suite study_v1 --dry-run
python3 algorithms/safe_rl/systematic_experiments.py --suite stress_v1 --dry-run
python3 algorithms/safe_rl/train.py --help
python3 algorithms/safe_rl/train_omnisafe.py --help
python3 algorithms/safe_rl/systematic_experiments.py --suite study_v1 --run-name systematic_study_v1_20260502
python3 algorithms/safe_rl/systematic_experiments.py --suite stress_v1 --run-name systematic_stress_v1_20260502_rerun
python3 algorithms/safe_rl/systematic_experiments.py --suite ablation_v1 --timesteps 2048 --run-name systematic_ablation_v1_20260502_smoke
python3 algorithms/safe_rl/validate_envs.py --suite all --episodes 2 --max-steps 200 --trainability-steps 256 --run-name safe_rl_env_validation_20260502_safe_rl_core_stress
```
