---
name: training-confirmation
description: >-
  将 Gym-Ocean pilot winner 升级为多 seed/full budget 正式验证。用于设计 baseline、
  main candidate、decisive ablation、simplicity/cost check、failure analysis 和
  confirmation metrics/evaluation evidence。
---
# Training Confirmation

## 治理元数据

```yaml
tier: formal
status: active
owner_agent: evidence-audit-agent
used_by_agents: [training-design-agent]
tool_generated_artifacts:
  - "seeds_summary.json : algorithms/baseline/drl/aggregate_seeds.py"
  - "per-seed metrics.json : algorithms/baseline/drl/train.py"
```


## 目标

把 pilot 候选升级为可审计证据。Confirmation 围绕 claim 所需证据设计，而不是简单多跑几个任务。

## 资源

- Layout/verifier：使用 `artifact-layout-manager`
- Template：`../artifact-layout-manager/assets/templates/CONFIRMATION_PLAN.md`
- Config contract：读 `../artifact-layout-manager/references/experiment-config-contract.md`
- Queue：job 超过 5 个或有阶段依赖时使用 `training-queue`
- Audit：完成后使用 `training-audit`

## 工作流

1. 读取 pilot candidates、contract、baseline result 和 environment dependencies。
2. 写 `CONFIRMATION_PLAN.md`：baseline、main candidate、decisive ablation、cost/simplicity check、failure analysis。
3. 固定同一 scenario、algorithm config、CLI 覆盖、VecNormalize/wrapper 口径；多 seed 只改变 seed。
4. 默认随机性显著时使用 3 seeds；delta 小或方差大时增加 seeds。
5. 运行 full budget 或多 seed jobs，产出 `metrics/results_summary.json`、`metrics.json` 和
   `evaluations/` episode evidence。
6. 运行 `artifact-layout-manager` verifier `--mode confirmation`。
7. 通过后进入 `training-audit`；失败则补证据、重跑或降级。

## 硬规则

- 不只报告 best seed。
- 候选必须在相同 evaluator 和预算下与正确 baseline 比较。
- 若优势来自更多参数、算力或调参机会，claim 必须显式包含成本条件。
- 关键组件必须有 decisive ablation 或明确说明不可验证。
