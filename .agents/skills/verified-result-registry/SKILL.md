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

标准 result layout 根目录下的 `verified_results.jsonl`，每行一个数字。
字段 contract 的 canonical source 是 `.agents/skills/_shared/artifact-layout.md` §4。

**必需字段(verifier FAIL)**：

```text
id, run_id, metric, value, source_file, source_json_path,
commit, config_hash, env_validation_id
```

**推荐字段(verifier WARN)**：

```text
seed, algo, scenario, direction, verified_at
```

示例：

```json
{"id":"metric_001","run_id":"...","env_validation_id":"...","method":"baseline","algo":"sac","scenario":"...","seed":42,"metric":"mean_reward","value":890.48,"direction":"higher_is_better","source_file":"metrics/results_summary.json","source_json_path":"$.jobs[?algo=='sac'].mean_reward","commit":"...","config_hash":"sha256:...","verified_at":"..."}
```

`source_file + source_json_path` 一起构成 **字段级可追溯**：reviewer 可用 JSONPath 直接
定位原始 JSON 里的那一个数，而不是只能定位到文件。`env_validation_id` 把数字钉死在
一个已验证环境上，跨 env_validation_id 的数字不可直接比较（参见
`.agents/skills/_shared/verdicts.md` §7）。

## 硬规则

- 未注册数字不得写入正式 claim。
- registry 只能从标准 result layout 读取 `metrics/results_summary.json`、`evaluations/`、
  `ENV_DEPENDENCIES.json`、`RUN_CONTEXT.json` 和 `METHOD_CONTEXT.json`；非标准旧目录先
  backfill 或降级为 exploratory。
- **必需字段缺失即 verifier FAIL**：`verify_research_artifacts.py --mode claim` 会逐行检查
  `VERIFIED_REQUIRED_KEYS`，缺任一字段直接退出码 1。不允许在 claim 模式下绕过。
- `quickrun` mode 的 run **禁止** 写非空 `verified_results.jsonl`；若需注册数字必须先
  promote 到 pilot/confirmation/claim（`RUN_CONTEXT.json.mode` 从 `exploratory_quickrun`
  改为正式 mode 或移除该字段）。
- source file 缺失、hash 不匹配、episode evidence 缺失时标记 unverifiable。
- pilot 数字可注册，但 claim scope 必须标记为 pilot/exploratory。
