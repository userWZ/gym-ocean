---
title: Safe-RL 后续实验 Gate 与 OmniSafe 基线闭环
version: 1.0.0
created: 2026-05-03
updated: 2026-05-03
author: Wang Zihao
status: draft
---

# Safe-RL 后续实验 Gate 与 OmniSafe 基线闭环

本次变更落实 CA-MT-SafePPO 后续实验推进计划：先补齐远程 20k 消融、success=0 诊断和
OmniSafe 外部基线 smoke 的工程入口，再决定是否进入 confirmation 和 `paper_full`。
当前新增 suite 仍以 gate 和诊断为目的，不直接支撑论文 claim。

## 主要变化

- `systematic_experiments.yaml` 新增 `ablation_v1_20k_remote`、`success_probe_v1`、
  `omnisafe_smoke_v1` 和 `confirmation_v1`。
- 系统 runner 新增 success-zero 审计产物：`audit/SUCCESS_ZERO_AUDIT.json` 和
  `reports/SUCCESS_ZERO_AUDIT.md`，用于标记 success 全 0 时是否应暂停 full-budget 训练。
- 系统 runner 新增 OmniSafe checkpoint evaluator adapter，可把 PPOLag/CPO/FOCOPS 结果写入
  与自研算法一致的 summary schema。
- `train_omnisafe.py` 修正 OmniSafe 0.5.0 中不存在的 `Agent.save` / `Agent.load` 调用，
  改为返回 OmniSafe log dir，并通过 `torch_save/*.pt` checkpoint 评估。
- OmniSafe 注册环境补齐五个 `safe_rl/stress_constraints` preset，支持外部基线 stress smoke。

## 研究纪律

- `success_probe_v1` 若显示 4/5 任务仍为 zero-success，下一步应审计 success condition、
  termination reason、评估 wrapper 和任务难度，而不是直接扩大训练预算。
- `omnisafe_smoke_v1` 只验证外部 baseline 训练/评估/聚合链路；CPO/FOCOPS 的正式比较需要
  单独 confirmation。
- `confirmation_v1` 和 `paper_full` 必须引用已验证环境、固定 evaluator、audit 和
  `verified_results.jsonl`，否则只能标记为 exploratory。

## 验证命令

```bash
python3 -m pytest tests/unit/algorithms/test_systematic_experiments.py tests/unit/algorithms/test_safe_rl_env_validation.py tests/unit/envs/test_safe_rl_wrapper.py -q
python3 algorithms/safe_rl/systematic_experiments.py --suite ablation_v1_20k_remote --dry-run
python3 algorithms/safe_rl/systematic_experiments.py --suite success_probe_v1 --dry-run
python3 algorithms/safe_rl/systematic_experiments.py --suite omnisafe_smoke_v1 --dry-run
python3 algorithms/safe_rl/train_omnisafe.py --help
```
