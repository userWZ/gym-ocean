---
title: Claim Verdicts
version: 1.0.0
created: 2026-07-01
updated: 2026-07-01
author: Wang Zihao
status: draft
---

# Claim Verdicts

Use these verdicts in `claims/CLAIMS_FROM_RESULTS.md`. Judge each claim separately.

| Verdict | Use when |
| --- | --- |
| `supported` | The claim's numbers are in `verified_results.jsonl`, environment validation is `validated` or `validated_with_warnings`, audit is PASS/WARN, seed policy is satisfied, and there is no best-seed cherry-pick. |
| `partially_supported` | Numbers are trustworthy but the written claim overstates the evidence scope, such as single seed, single task, short budget, or changed environment. |
| `not_supported` | Numbers are trustworthy but do not support the claim. |
| `unsupported_due_to_integrity_concern` | Audit failed, registry fields are missing, source tracing fails, or evidence is internally inconsistent. |
| `not_evaluable_yet` | Required evidence has not been generated or the run cannot pass the claim artifact gate. |

## Cross Environment Comparison

Numbers in `verified_results.jsonl` are tied to `env_validation_id`.

- Same `env_validation_id`: compare directly if scenario, reward, termination, and success semantics match.
- Different `env_validation_id`: compare only after explicitly listing allowed changes and fixed semantics.
- If reward, termination, success, or observation space changed, default to non-comparable or
  `partially_supported` with the environment change disclosed.

Do not turn pilot-only or quickrun evidence into robust, general, comprehensive, or SOTA claims.
