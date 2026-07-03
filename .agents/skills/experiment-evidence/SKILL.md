---
name: experiment-evidence
description: >-
  把 Gym-Ocean pilot winner 升级为多 seed 正式验证,并在写论文/对外报数字时做训练审计、可信数字
  注册和 defensible claim。合并 confirmation(多 seed/decisive ablation/不报 best seed)、audit
  (evaluator immutability/seed cherry-pick/字段追溯)、verified result registry 和 result-to-claim。
---
# Gym-Ocean Experiment Evidence

## 治理元数据

```yaml
tier: formal
status: active
scope: 3 seed 正式比较(A=formal);写论文/对外 claim(B/C/D=claim)。日常 reward 迭代主线不加载。
tool_generated_artifacts:
  - "seeds_summary.json : algorithms/baseline/drl/aggregate_seeds.py"
  - "per-seed metrics / evaluations : algorithms/baseline/drl/train.py + evaluate.py"
  - "audit/ + verified_results.jsonl + claims/ : claim 档工具"
```

## 目标

把训练结果升级为可比较、可防守的证据。本 skill 独立执行,不把执行者口头总结当证据。**日常
reward shaping / 单次调参不需要本 skill**;只有做 3 seed 正式比较(A)或写论文(B/C/D)时启用。

## A. Confirmation(formal)

- 读 pilot candidates、`TRAINING_CONTRACT.md`、baseline result、`ENV_DEPENDENCIES.json`。
- 写 `CONFIRMATION_PLAN.md`:baseline、main candidate、decisive ablation、cost/simplicity check、failure analysis。
- 固定同一 scenario/algorithm config/CLI 覆盖/VecNormalize/wrapper 口径,**只改 seed**;默认 3 seeds,
  delta 小或方差大时增加。
- 产 `metrics/results_summary.json`、per-seed `metrics.json`、`evaluations/` episode evidence;
  多 seed 聚合用 `algorithms/baseline/drl/aggregate_seeds.py` → `seeds_summary.json`(mean±std,纳入所有 seed)。
- 运行 `../artifact-layout` verifier `--mode confirmation`;通过后进入 B。
- 硬约束:不只报 best seed;同 evaluator 与正确 baseline 比较;优势来自更多参数/算力时 claim 含成本条件;
  关键组件有 decisive ablation 或明确标不可验证。

## B. Audit(claim)

- 运行 verifier `--mode confirmation` 或 `--mode claim`,失败项进 required fixes。
- 检查 immutable file hashes、env validation verdict、metric 计算、seed coverage、crash/OOM 记录。
- 每个 claim 候选数字可追溯到 source JSON/TSV、seed、resolved env hash、algorithm config hash、commit。
- 标 DRL warnings:reward 高但 success=0、termination 分布异常、TD3/DDPG 异常一致、eval wrapper mismatch、
  episode evidence 缺失(评估一致性细则复用 `../training-monitor/references/eval-consistency.md`)。
- 写 `audit/EXPERIMENT_AUDIT.md` + `.json`;verdict 见 `references/audit-verdicts.md`。无完整性证据标
  `BLOCKED`/`FAIL`,不默认 PASS。

## C. Verified Result Registry(claim)

- 每个 claim 数字写一行到 `verified_results.jsonl`,source files 落在 run dir 内、JSONPath 可定位真实值。
- required/recommended 字段与追溯规则见 `references/registry-contract.md`。
- `quickrun` 禁止写非空 registry;source/hash/episode evidence 缺失标 unverifiable,不用口头替代。

## D. Result to Claim(claim)

- 每条 claim 对应 `verified_results.jsonl` 记录 + source evidence;运行 verifier `--mode claim`,失败不得升级。
- verdict:`supported` / `partially_supported` / `not_supported` /
  `unsupported_due_to_integrity_concern` / `not_evaluable_yet`(见 `references/claim-verdicts.md`)。
- pilot-only / quickrun / 单 seed / 短预算结果不能写成 robust/general/comprehensive;reward 高但
  success=0 不支持"任务已解决";缺 resolved env 或算法 config hash 时至少降为 `not_evaluable_yet`。
- 写 `claims/CLAIMS_FROM_RESULTS.md`,对范围过大的 claim 给更安全表述并列最小下一步。

## 硬规则

- 未注册数字不得写入或引用 claim;audit fail 时对应 claim 降级。
- 环境 verdict 为 `failed`/`exploratory_only` 时,正式算法 claim 必须降级。
- 缺 run 级 config 快照时不能升级为 formal claim。
- claim_integrity 失败不允许沉默删除,须在 `claims/` 留 `not_supported` 记录。
- 隔离审计可用通用只读 subagent,但只传原始 artifact 路径,不传预期 verdict 或 claim 措辞。
