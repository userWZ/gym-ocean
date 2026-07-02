---
name: training-queue
description: >-
  编排 Gym-Ocean 多 job、多 seed、多配置、阶段依赖或 overnight 训练实验队列。
  使用 queue manifest/state 持久化，处理 OOM retry、stale session、expected output completion。
---
# Training Queue

## 治理元数据

```yaml
tier: formal
status: active
owner_agent: remote-ops-agent
tool_generated_artifacts:
  - "queue_manifest.yaml / queue_state.json : algorithms/baseline/drl/train.py"
```


## 目标

把多 seed、多配置或阶段依赖实验拆成可恢复的 job 队列，并让远程运行、monitor、audit 都能读取状态。

## 资源

- Queue template：`../artifact-layout-manager/assets/templates/queue_manifest.yaml`
- Layout/verifier：使用 `artifact-layout-manager`
- Config contract：读 `../artifact-layout-manager/references/experiment-config-contract.md`
- Remote execution：使用 `remote-experiment-runner`
- Long-run monitoring：使用 `experiment-automation-manager`

## 使用条件

- 超过 5 个训练/评估 job。
- 多 seed、多配置 grid。
- 存在 baseline -> candidate -> ablation 阶段依赖。
- 需要 OOM retry、GPU 调度或 overnight。

## 状态机

```text
planned -> pending -> running -> completed
                 \-> failed_oom -> pending / stuck
                 \-> failed_other -> stuck
```

## 硬规则

- 队列状态写入 `queue_state/queue_state.json`，不要写 run 根目录旧式 `queue_state.json`。
- 每个 job 记录 `scenario`、`algorithm_config`、CLI 覆盖、seed、预算，以及
  `env_validation_id` 或 inherited `ENV_DEPENDENCIES.json`。
- 每个 job 声明 expected outputs：evaluation JSON、episode TSV、result summary 或 worker TSV。
- 多配置队列中的环境变化必须引用不同 `gym_ocean/config/<task>/...` scenario；算法变化必须引用
  `algorithms/<method>/drl/configs/` 变体或 CLI 覆盖。
- 完成后进入 `verified-result-registry` 和 `training-audit`，不要直接写 claim。
