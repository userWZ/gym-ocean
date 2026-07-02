---
title: Verified Result Registry Contract
version: 1.0.0
created: 2026-07-01
updated: 2026-07-01
author: Wang Zihao
status: draft
---

# Verified Result Registry Contract

Write registry records to `algorithms/<method>/result/<run_id>/verified_results.jsonl`.
Each line is one metric value that may later be cited by a claim.

## Required Fields

Missing required fields are claim-blocking:

```text
id, run_id, metric, value, source_file, source_json_path,
commit, config_hash, env_validation_id
```

## Recommended Fields

Recommended fields should be present when available:

```text
seed, algo, scenario, direction, verified_at
```

## Source Tracing

`source_file` must be relative to the run directory and must not contain `..`.
`source_json_path` must resolve to a value in that JSON file, and one resolved value must match
the registry `value`.

Supported JSONPath subset:

```text
$, .key, [idx], [-idx], [?key=='value'], [?key==value]
```

Do not use wildcard, deep search, or functions. If the source is too nested, write a flatter
`metrics/results_summary.json` before registering the number.

## Example

```json
{"id":"metric_001","run_id":"baseline_path_following_hard_pilot_20260422_a13f9c","env_validation_id":"env_path_following_hard_20260422_a13f9c","method":"baseline","algo":"sac","scenario":"path_following/benchmarks/hard_current_obstacles","seed":42,"metric":"mean_reward","value":890.4833505007476,"direction":"higher_is_better","source_file":"metrics/results_summary.json","source_json_path":"$.jobs[?algo=='sac'].mean_reward","commit":"abc1234","config_hash":"sha256:...","verified_at":"2026-04-22T00:00:00+08:00"}
```
