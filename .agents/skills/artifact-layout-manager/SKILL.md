---
name: artifact-layout-manager
description: >-
  管理 Gym-Ocean 环境验证和 DRL 训练 result layout：初始化 run 目录、维护 index.json、
  RUN_CONTEXT、METHOD_CONTEXT、ENV_DEPENDENCIES、metrics summary、reports、audit、claims 和 registry。
---

# Gym-Ocean Artifact Layout Manager

## 目标

让所有算法、环境验证和 worktree 共享同一套可读写 artifact contract。

默认不创建目录。任何实验执行前必须先输出 `WRITE_SET` 并获得用户批准。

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
- `index.json` 是 agent/workflow 的优先读取入口。
- 禁止默认生成 task-specific helper `.py`；缺少工具时先报告，不要自建脚本。
- 环境验证目录只保留轻量证据。`model.zip`、checkpoint、TensorBoard、视频、长轨迹、
  完整大日志和 pycache 不属于默认保留证据。
- 临时文件只能写入已批准 result 目录下的 `tmp/`，并在最终报告前清理或列入清理清单。
- 实验执行 agent 只允许在批准的 result/run 目录写 JSON/TSV/MD 证据；不得新增代码文件。
