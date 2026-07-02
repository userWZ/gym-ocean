---
name: training-contract
description: >-
  在 Gym-Ocean DRL 训练、pilot search 或正式比较开始前锁定 evaluator、指标、预算、
  seeds、editable tuning surface、baseline 命令、环境验证依赖、immutable files 和 rollback
  策略。用于防止 metric hacking、evaluator 漂移、环境漂移和不可比较结果。
---
# Training Contract

## 治理元数据

```yaml
tier: formal
status: active
owner_agent: training-design-agent
used_by_agents: [evidence-audit-agent]
tool_generated_artifacts:
  - "TRAINING_CONTRACT.md / RUN_CONTEXT.json : algorithms/baseline/drl/train.py"
```


## 目标

生成或审查 `algorithms/<method>/result/<run_id>/TRAINING_CONTRACT.md`，让后续 bridge、
pilot、queue、confirmation 和 audit 都有冻结口径。此 skill 独立执行。

## 资源

- 模板：`../artifact-layout-manager/assets/templates/TRAINING_CONTRACT.md`
- Layout/verifier：使用 `artifact-layout-manager`
- Config contract：读 `../artifact-layout-manager/references/experiment-config-contract.md`
- Hash 检查：`../artifact-layout-manager/scripts/check_immutable_hashes.py`

## 工作流

1. 确认 run 使用标准 layout；缺失时先使用 `artifact-layout-manager` backfill。
2. 读取环境验证证据或明确标记 `exploratory`。
3. 写清 primary metric、方向、解析规则、最小有意义 delta 和 secondary metrics。
4. 写入或引用 `ENV_DEPENDENCIES.json`：scenario/config hash、env class、validation verdict、known warnings、pipeline smoke verdict。
5. 冻结配置来源：`EXPERIMENT_PRESET.md`、`commands.sh`、`config/algorithm.yaml`、
   `config/env_preset.yaml`、`config/resolved_env.yaml`、`config/cli_overrides.yaml`。
6. 列出 immutable files：evaluator、metric、success condition、环境配置、env validation evidence。
7. 列出 editable tuning surface：只有主 Codex Engineering/Tuning Change 可以在批准 `WRITE_SET` 内修改。
8. 写清 baseline、pilot、confirmation 命令，包含 seeds、预算、timeout、keep/fail/crash/simplicity policy。
9. 如需 rollback，只能限定在隔离分支或专用 worktree，且不得覆盖用户未提交改动。

## 硬规则

- 不修改 evaluator、success metric、environment ground truth、任务定义或已验证环境配置来适配训练结果。
- immutable file 或 env validation hash 变化后，旧结果不得直接比较。
- 环境 preset 变化是环境定义变更；算法 config 变化是训练侧变更，二者必须分开记录。
- pilot execution path 只能运行 contract 中已有候选；需要代码/配置修改时输出 `ENGINEERING_HANDOFF`。
