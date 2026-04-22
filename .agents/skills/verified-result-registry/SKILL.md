---
name: verified-result-registry
description: >-
  将 Gym-Ocean 环境验证和 DRL 训练产生的可信数字注册到 verified_results.jsonl。
  result-to-claim 只能引用 registry 中可追溯到 source file、seed、config hash 和 commit 的数字。
---

# Gym-Ocean Verified Result Registry

## 目标

让每个 claim 数字都有机器可追溯来源，避免聊天记忆、手抄表格或未审计日志成为证据。

## 输入

- `metrics/results_summary.json`
- evaluation JSON/episode TSV
- `ENV_CONTEXT.json` / `ENV_DEPENDENCIES.json`
- commit/config hash
- audit result

## 输出

`verified_results.jsonl`，每行一个数字：

```json
{"id":"metric_001","run_id":"...","env_validation_id":"...","method":"baseline","algo":"sac","scenario":"...","seed":42,"metric":"mean_reward","value":890.48,"direction":"higher_is_better","source_file":"metrics/results_summary.json","source_json_path":"$.jobs[0].mean_reward","commit":"...","config_hash":"sha256:...","verified_at":"..."}
```

## 硬规则

- 未注册数字不得写入正式 claim。
- source file 缺失、hash 不匹配、episode evidence 缺失时标记 unverifiable。
- pilot 数字可注册，但 claim scope 必须标记为 pilot/exploratory。
