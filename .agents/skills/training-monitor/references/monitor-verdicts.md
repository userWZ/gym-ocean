---
title: Monitor Verdicts
version: 1.0.0
created: 2026-07-01
updated: 2026-07-01
author: Wang Zihao
status: draft
---

# Monitor Verdicts

Use these verdicts in `reports/TRAINING_MONITOR.md` and
`reports/AUTOMATION_STATE.json.last_decision`.

| Verdict | Meaning |
| --- | --- |
| `CONTINUE` | Runtime and learning signals are healthy enough to keep running. |
| `WAIT` | Evidence is too early or incomplete; check again later. |
| `STOP` | Continuing likely wastes resources or pollutes results: OOM loop, dead process, repeated NaN/Inf, persistent divergence, or stale logs. |
| `INSPECT` | Main agent or user judgment is needed: success/reward mismatch, evaluation inconsistency, missing evidence, or ambiguous failure. |
| `COMPLETED` | Planned jobs finished and expected result files are readable. |
| `BLOCKED` | Monitoring itself is blocked by repeated SSH, permission, path, or state-read failures; pause or close automation. |

Do not mix monitor verdicts with claim verdicts. `STOP` is not `not_supported`;
it only describes the state of a run or monitor.
