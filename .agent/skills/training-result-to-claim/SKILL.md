---
name: training-result-to-claim
description: >-
  将 Gym-Ocean confirmation、ablation 和 audit 结果转成 defensible claims。判断
  supported、partially_supported、not_supported、unsupported_due_to_integrity_concern
  或 not_evaluable_yet。要求环境验证、episode evidence、verified result registry 与 audit
  证据齐备。
---
# Training Result To Claim

## 治理元数据

```yaml
tier: claim
status: active
owner_agent: evidence-audit-agent
tool_generated_artifacts:
  - "claims/CLAIMS_FROM_RESULTS.md (claim 档工具生成) : claim tooling"
```


## 目标

把已审计结果转成范围准确、可防守、不夸大的 claim。此 skill 独立执行。

## 资源

- Claim verdicts：`references/claim-verdicts.md`
- Registry contract：`../verified-result-registry/references/registry-contract.md`
- Audit verdicts：`../training-audit/references/audit-verdicts.md`
- Layout/verifier：使用 `artifact-layout-manager`

## 工作流

1. 读取 audit、registry、metrics summary、evaluation evidence、environment dependencies、
   confirmation plan、`EXPERIMENT_PRESET.md` 和 `config/` 快照。
2. 运行 artifact verifier `--mode claim`；失败时不得升级 claim。
3. 为每条 claim 找到对应 `verified_results.jsonl` 记录和 source evidence。
4. 判断 claim verdict，写入 `claims/CLAIMS_FROM_RESULTS.md`。
5. 对范围过大的 claim 给出更安全表述。
6. 列出最小下一步实验或缺失 evidence。

## 硬规则

- 未注册数字不得引用。
- Pilot-only、quickrun、单 seed 或短预算结果不能写成 robust/general/comprehensive。
- 缺少 resolved env 或算法 config hash 时，claim 至少降级为 `not_evaluable_yet`。
- Audit fail 时，对应 claim 降级为 `unsupported_due_to_integrity_concern` 或 `not_evaluable_yet`。
- Reward 高但 success_rate 为 0 时，不能支持“任务已解决”。
