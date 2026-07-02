---
title: Audit Verdicts
version: 1.0.0
created: 2026-07-01
updated: 2026-07-01
author: Wang Zihao
status: draft
---

# Audit Verdicts

Use these verdicts in `audit/EXPERIMENT_AUDIT.json.verdict` and
`audit/ENV_AUDIT.json.verdict`.

| Verdict | Meaning | Claim impact |
| --- | --- | --- |
| `PASS` | No blocking integrity issue. | Claims may proceed if registry and evidence also pass. |
| `WARN` | Non-blocking warning. | Claims may proceed with narrowed scope and disclosed warnings. |
| `PASS_WITH_WARNINGS` | Equivalent to `WARN`. | Claims may proceed with narrowed scope and disclosed warnings. |
| `FAIL` | Serious integrity issue. | Claim must be downgraded or rejected. |
| `FAILED` | Equivalent to `FAIL`. | Claim must be downgraded or rejected. |
| `BLOCKED` | Audit cannot complete because evidence is missing or unreadable. | Claim is not evaluable or has integrity concern. |
| `REJECTED` | Design or execution is unacceptable. | Claim must be rejected. |

An audit `PASS` does not mean a claim is `supported`; the claim still needs correct scope,
registered numbers, baseline context, seed policy, and evidence.
