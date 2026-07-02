---
name: verified-result-registry
description: >-
  将 Gym-Ocean 环境验证和 DRL 训练产生的可信数字注册到 verified_results.jsonl。
  用于 claim 前字段级追溯，确保每个数字都有 source file、source_json_path、seed、
  config hash、env_validation_id 和 commit。
---
# Gym-Ocean Verified Result Registry

## 治理元数据

```yaml
tier: claim
status: active
owner_agent: evidence-audit-agent
tool_generated_artifacts:
  - "verified_results.jsonl (claim 档工具生成) : claim tooling"
```


## 目标

让每个 claim 数字都有机器可追溯来源，避免聊天记忆、手抄表格或未审计日志成为证据。

## 资源

- Registry contract：`references/registry-contract.md`
- Layout/verifier：使用 `artifact-layout-manager`
- Claim verdicts：`../training-result-to-claim/references/claim-verdicts.md`

## 输入

- `metrics/results_summary.json`
- evaluation JSON/episode TSV
- `ENV_CONTEXT.json` / `ENV_DEPENDENCIES.json`
- commit/config hash；至少包含 `config/resolved_env.yaml` 和 `config/algorithm.yaml`
- audit result

## 输出

`algorithms/<method>/result/<run_id>/verified_results.jsonl`，每行一个数字。

## 工作流

1. 读取 `references/registry-contract.md`。
2. 确认 source files 落在 run dir 内，且 JSONPath 能定位到真实值。
3. 写入 required fields 和可用 recommended fields。
4. 运行 artifact verifier `--mode claim` 或至少验证 registry 片段。
5. 将不可追溯数字标记为 unverifiable，不写入正式 registry。

## 硬规则

- 未注册数字不得写入正式 claim。
- `quickrun` 禁止写非空 `verified_results.jsonl`；如需注册，先 promote 到 formal mode。
- source file 缺失、hash 不匹配或 episode evidence 缺失时标记 unverifiable。
- 环境配置 hash 或算法配置 hash 缺失时标记 unverifiable，不用口头说明替代。
- 跨 `env_validation_id` 的数字不可直接比较，交给 `training-result-to-claim` 判断 scope。
