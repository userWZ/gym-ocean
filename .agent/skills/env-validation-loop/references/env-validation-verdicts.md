---
title: Environment Validation Verdicts
version: 1.0.0
created: 2026-07-01
updated: 2026-07-01
author: Wang Zihao
status: draft
---

# Environment Validation Verdicts

Use these verdicts in `analysis/env_validation/result/<env_validation_id>/audit/ENV_AUDIT.json`
and in downstream `ENV_DEPENDENCIES.json.validation_verdict`.

| Verdict | Meaning | Training impact |
| --- | --- | --- |
| `validated` | Environment validation fully passed. | Formal pilot, confirmation, and claim may proceed. |
| `validated_with_warnings` | Validation passed with known warnings. | Training may proceed; claims must disclose warnings. |
| `exploratory_only` | Environment is usable only for debugging or exploratory pilots. | Do not use for confirmation or formal claim. |
| `failed` | Environment is not a trustworthy basis for training conclusions. | Fix environment and generate a new `env_validation_id` before formal training. |

Do not infer environment validity from training reward. Reward can help reveal symptoms, but
environment validation must rely on API, config, seed, invariant, rollout, and smoke evidence.
