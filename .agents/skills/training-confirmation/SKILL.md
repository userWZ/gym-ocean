---
name: training-confirmation
description: >-
  将 pilot winner 升级为多 seed/full budget 的正式验证，设计 baseline、
  main candidate、decisive ablation、simplicity/cost check 和 failure analysis。
  适用于 Gym-Ocean 训练候选确认和论文级证据构建。
---

# Training Confirmation Entry

这是 `training-research-loop` 的阶段入口。先读取 `../training-research-loop/SKILL.md`，然后执行 Phase 4。

输出：

- `CONFIRMATION_PLAN.md`
- 更新 `EXPERIMENT_TRACKER.tsv`
- 如 job 超过 5 个或存在多 seed/grid/阶段依赖，转交 `training-queue`

确认成功的最低标准：

- 候选在相同 evaluator 和预算下优于正确 baseline。
- 不是只由更多参数、算力或调参机会解释，除非 claim 明确包含这些成本。
- 关键组件通过 decisive ablation。
- seed 不是 cherry-pick。
- 后续 audit 不标记关键完整性问题。
