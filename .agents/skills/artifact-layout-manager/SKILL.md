---
name: artifact-layout-manager
description: >-
  管理 Gym-Ocean 环境验证和 DRL 训练 result layout：初始化 run 目录、维护 index.json、
  RUN_CONTEXT、METHOD_CONTEXT、ENV_DEPENDENCIES、metrics summary、reports、audit、claims 和 registry。
---

# Gym-Ocean Artifact Layout Manager

## 目标

让所有算法、环境验证和 worktree 共享同一套可读写 artifact contract。

## 环境验证目录

```text
analysis/env_validation/result/<env_validation_id>/
```

必须包含 `ENV_CONTEXT.json`、`ENV_CONTRACT.md`、`rollout_checks/`、
`trainability_smoke/`、`metrics/`、`reports/`、`audit/`、`index.json`。

## 训练目录

```text
algorithms/<method>/result/<run_id>/
```

必须包含 `RUN_CONTEXT.json`、`METHOD_CONTEXT.json`、`ENV_DEPENDENCIES.json`、
`TRAINING_CONTRACT.md`、`EXPERIMENT_PLAN.md`、`queue_manifest.yaml`、`queue_state/`、
`remote_runs/`、`evaluations/`、`metrics/`、`reports/`、`audit/`、`claims/`、
`verified_results.jsonl`、`index.json`。

## 硬规则

- 大模型、checkpoint、完整 TensorBoard、视频和长轨迹默认只登记路径，不默认复制。
- 跨 worktree 默认同步轻量摘要：index、context、metrics summary、audit、claims、verified result。
- `index.json` 是主 agent 和显式 subagent prompt card 的优先读取入口。
