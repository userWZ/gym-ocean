---
name: training-audit
description: >-
  在使用 Gym-Ocean 实验结果写 claim 前审计训练/评估完整性。检查 evaluator
  immutability、ground truth 来源、metric 计算、结果文件存在性、数字匹配、seed cherry-pick、
  data leakage、scope inflation、环境验证依赖、episode evidence、verified result registry
  和 DRL reward/success/termination 一致性。
---
# Training Audit

## 治理元数据

```yaml
tier: claim
status: active
owner_agent: evidence-audit-agent
tool_generated_artifacts:
  - "audit/EXPERIMENT_AUDIT.json (claim 档工具生成) : claim tooling"
```


## 目标

只读审计 run 是否能支撑后续 claim。此 skill 独立执行；不要把执行者口头总结当作证据。

## 资源

- Audit verdicts：`references/audit-verdicts.md`
- Failure taxonomy：`../failure-diagnosis/references/failure-taxonomy.md`
- Layout/verifier：使用 `artifact-layout-manager`
- Evaluation consistency：使用 `rl-eval-auditor`

## 输入

- `RUN_CONTEXT.json`
- `ENV_DEPENDENCIES.json`
- `TRAINING_CONTRACT.md`
- `EXPERIMENT_PRESET.md`
- `commands.sh`
- `config/algorithm.yaml`
- `config/env_preset.yaml`
- `config/resolved_env.yaml`
- `config/cli_overrides.yaml`
- `metrics/results_summary.json`
- `evaluations/` episode evidence
- `verified_results.jsonl`
- logs / queue state / remote run pointers

## 工作流

1. 确认 run 使用标准 layout；缺失时使用 `artifact-layout-manager` backfill 或降级。
2. 运行 verifier `--mode confirmation` 或 `--mode claim`，失败项进入 required fixes。
3. 检查 immutable file hashes、env validation verdict、metric 计算、seed coverage、crash/OOM 记录。
4. 检查每个 claim 候选数字是否能追溯到 source JSON/TSV、seed、resolved env hash、
   algorithm config hash 和 commit。
5. 标记 DRL-specific warnings：reward 高但 success_rate 为 0、termination 分布异常、TD3/DDPG 异常一致、eval wrapper mismatch、episode evidence 缺失。
6. 写 `audit/EXPERIMENT_AUDIT.md` 和 `audit/EXPERIMENT_AUDIT.json`。

## 硬规则

- 没有完整性证据时标记 `BLOCKED` 或 `FAIL`，不要默认 PASS。
- WARN/FAIL 不删除结果，只标记 non-comparable、integrity concern 或 required fixes。
- 若环境 verdict 为 `failed` 或 `exploratory_only`，正式算法 claim 必须降级。
- 缺少 run 级 config 快照时，不能把结果升级为 formal claim。
- 隔离审计可使用 `.agents/agents/evidence-audit-agent.md` 薄角色卡，但只传原始 artifact 路径。
