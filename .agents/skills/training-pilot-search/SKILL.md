---
name: training-pilot-search
description: >-
  在已有 TRAINING_CONTRACT 后运行 autoresearch 风格短预算候选搜索。用于 baseline first、
  单假设候选、运行训练、解析指标、记录 results.tsv、筛选 candidate，并且只允许 contract
  声明且用户批准的训练侧调参空间。
---
# Training Pilot Search

## 治理元数据

```yaml
tier: formal
status: active
owner_agent: training-design-agent
tool_generated_artifacts:
  - "per-run metrics.json / config snapshots : algorithms/baseline/drl/train.py"
```


## 目标

用短预算发现值得 confirmation 的候选。Pilot 只产生候选，不产生正式 claim。

## 资源

- Layout/verifier：使用 `artifact-layout-manager`
- Metric extraction：`../artifact-layout-manager/scripts/extract_metrics.py`
- Contract：使用 `training-contract`
- Config contract：读 `../artifact-layout-manager/references/experiment-config-contract.md`
- Remote：需要 GPU 时使用 `remote-experiment-runner`

## 模式边界

- Pilot execution path：只运行已批准命令或已有配置，不改代码、不新增 helper、不 commit、不 revert。
- Engineering/Tuning Change：只有用户批准 `WRITE_SET`、editable tuning surface 和隔离分支/worktree 后，主 Codex 才能实现候选修改。

## 工作流

1. 确认标准 layout、`TRAINING_CONTRACT.md`、`ENV_DEPENDENCIES.json`、`EXPERIMENT_PLAN.md`、queue state、reports 和 index 存在。
2. 确认环境依赖可读；否则降级为 exploratory 或先 backfill。
3. 为每个 candidate 写一句 hypothesis。
4. 每个 candidate 只能修改 contract 允许的训练侧参数、算法 config 变体或 CLI 覆盖；环境
   scenario 变化必须作为新的环境 preset/矩阵项处理。
5. 运行 baseline 或候选命令，日志写入批准 result 目录，真实命令写入 `commands.sh`。
6. 用稳定规则抽取 primary metric、secondary metric 和 crash/OOM 状态。
7. 把成功、失败、OOM、crash 都写入 `results.tsv` 和 `metrics/results_summary.json`。
8. 指标变好或性能持平但更简单/更省资源则 keep，否则标记失败。
9. 胜出候选进入 `training-confirmation`。

## 硬规则

- 不改 evaluator、metric、success condition、environment ground truth、任务定义、数据 split 或测试集。
- 不把一次 pilot 的 CLI 覆盖直接提升为共享 `default.yaml`。
- 不把 pilot 结果写成论文 claim。
- 不使用 `git reset --hard` 覆盖用户未提交改动。
