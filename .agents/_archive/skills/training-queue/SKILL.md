---
name: training-queue
description: >-
  编排 Gym-Ocean 多 job、多 seed、多配置、阶段依赖或 overnight 训练实验队列。
  使用 manifest/state 持久化，处理 OOM retry、stale session、expected output completion。
---

# Training Queue Entry

这是 `training-research-loop` 的阶段入口。先读取 `../training-research-loop/SKILL.md`，然后执行 Phase 5 的 queue 部分。

当满足以下任一条件时使用：

- 超过 5 个训练/评估 job。
- 多 seed、多配置 grid。
- 存在 baseline → candidate → ablation 的阶段依赖。
- 需要 OOM retry 或 GPU 调度。
- 用户要求远程 GPU、tmux、整夜运行时，同时使用 `remote-experiment-runner`。

状态机：

```text
planned -> pending -> running -> completed
                 \-> failed_oom -> pending / stuck
                 \-> failed_other -> stuck
```

模板见 `../training-research-loop/templates/queue_manifest.yaml`。

DRL 队列额外要求：

- 队列状态必须写入标准 result layout 的 `queue_state/queue_state.json`，不要写到 run
  根目录的旧式 `queue_state.json`。
- 每个队列 run 必须已有 `RUN_CONTEXT.json`、`METHOD_CONTEXT.json`、`ENV_DEPENDENCIES.json`、
  `TRAINING_CONTRACT.md`、`EXPERIMENT_PLAN.md`、`reports/` 和 `index.json`。
- 每个 job 记录 `env_validation_id` 或 inherited `ENV_DEPENDENCIES.json`。
- 每个 job 声明 expected outputs：evaluation JSON、episode TSV、result summary 或 worker TSV。
- 远程长任务必须配合 `experiment-automation-manager`、`runtime-watchdog` 和
  `training-quality-monitor`。
- 完成后进入 `verified-result-registry`，不要直接写 claim。
