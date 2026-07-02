# Gym-Ocean Skill Integration Contract

> **Canonical sources:** artifact layout + five verifier modes —
> `../../artifact-layout-manager/references/artifact-layout.md`; failure taxonomy —
> `../../failure-diagnosis/references/failure-taxonomy.md`; WRITE_SET policy —
> `../../artifact-layout-manager/references/write-set-policy.md`. This document is the cross-skill
> integration map; rule details defer to the shared references.

This reference is used when changing cross-skill DRL research workflows, result layouts,
audits, or claim gates. It adapts the ARIS pattern: prose rules are not enough for
load-bearing integrations. A reliable integration needs a visible predicate, a canonical
artifact, and a deterministic verifier.

## Load-Bearing Integration Rule

When one skill depends on another skill's output, define all of the following:

- Activation predicate: the exact file, field, status, or command result that says the next
  phase is allowed to start.
- Canonical helper: the script or command the agent should run instead of re-implementing logic
  from memory.
- Concrete artifact: the JSON, JSONL, TSV, Markdown, log, or index entry that proves the phase ran.
- Visible checklist: a short checklist shown or updated during long workflows.
- Backfill path: the repair command or manual steps when older runs lack the artifact.
- Verifier: a deterministic script or command that can fail before claims are written.

## Gym-Ocean Defaults

Use these predicates unless a training contract overrides them:

| Phase transition | Activation predicate | Required artifact | Verifier mode |
| --- | --- | --- | --- |
| New request -> planning | Requested experiment can be mapped to the standard environment or training layout | artifact plan with exact `WRITE_SET` | — (Plan Only) |
| Planning -> quickrun | User wants exploratory PPO smoke; no claim intended | `RUN_CONTEXT.json` with `"mode":"exploratory_quickrun"`, `index.json` | `--mode quickrun` |
| Planning -> execution | Approved `WRITE_SET` is exactly an env validation result dir or training result dir, and standard layout can be initialized | `index.json`, config snapshots, context files, contract/dependencies | — |
| Environment -> training | `ENV_DEPENDENCIES.json.validation_verdict` is not `failed` for exploratory runs; not `failed/exploratory_only` for formal claims | `ENV_DEPENDENCIES.json` | embedded in `pilot`/`confirmation`/`claim` |
| Contract -> execution | `TRAINING_CONTRACT.md` exists and immutable hashes pass if listed | `TRAINING_CONTRACT.md`, `RUN_CONTEXT.json` | `check_immutable_hashes.py` |
| Quickrun -> pilot promotion | `RUN_CONTEXT.json.mode` removed or changed to formal value; pilot artifacts backfilled | full pilot layout (contract, plan, queue, metrics, monitor) | `--mode pilot` after change |
| Plan -> remote queue | sanity command succeeds and expected output path is writable | `queue_manifest.yaml`, sanity log | `--mode pilot` |
| Remote queue -> automation | run dir satisfies standard layout and has monitor state files; `consecutive_failures < 3` | `reports/TRAINING_MONITOR.md`, `reports/AUTOMATION_STATE.json` | `--mode automation` |
| Pilot -> confirmation | pilot result is recorded as candidate, not claim | `PILOT_CANDIDATES.md` or `results.tsv` | `--mode confirmation` |
| Confirmation -> audit | metrics and episode evidence exist for planned seeds | `metrics/results_summary.json`, `evaluations/` | `--mode confirmation` |
| Audit -> claim | audit is PASS/WARN and each claim number is registered with `source_json_path` + `env_validation_id` | `EXPERIMENT_AUDIT.*`, `verified_results.jsonl` | `--mode claim` |

Standard training layout means `algorithms/<method>/result/<run_id>/` contains
`EXPERIMENT_PRESET.md`, `RUN_NOTE.md`, `commands.sh`, `metrics.json`, `config/`,
`RUN_CONTEXT.json`, `METHOD_CONTEXT.json`, `ENV_DEPENDENCIES.json`, `TRAINING_CONTRACT.md`,
`EXPERIMENT_PLAN.md`, `queue_manifest.yaml`, `queue_state/queue_state.json`, `remote_runs/`,
`evaluations/`, `metrics/results_summary.json`, `reports/TRAINING_MONITOR.md`,
`reports/AUTOMATION_STATE.json`, `audit/`, `claims/`, `verified_results.jsonl`, and
`index.json`. Missing layout is a blocker, not a warning, before execution, automation, audit,
or claim. Config rules defer to `../../artifact-layout-manager/references/experiment-config-contract.md`.

## Verifiers

Prefer deterministic helpers before narrative judgment:

```bash
python .agents/skills/artifact-layout-manager/scripts/check_immutable_hashes.py \
  --contract algorithms/<method>/result/<run_id>/TRAINING_CONTRACT.md \
  --root .

python .agents/skills/artifact-layout-manager/scripts/verify_research_artifacts.py \
  --run-dir algorithms/<method>/result/<run_id> \
  --mode quickrun|pilot|confirmation|claim|automation
```

Mode selection cheat sheet (canonical definitions in `../../artifact-layout-manager/references/artifact-layout.md` §3):

- `--mode quickrun` — exploratory PPO smoke / "just look at the curve" runs. Requires only
  `RUN_CONTEXT.json` (with `"mode":"exploratory_quickrun"`) and `index.json`. Forbids
  non-empty `verified_results.jsonl`, `claims/`, or `reports/AUTOMATION_STATE.json`.
- `--mode pilot` — autoresearch-style short-budget candidate search. Requires the full
  contract/plan/queue/metrics/monitor set; does NOT yet require `verified_results.jsonl`
  or `reports/AUTOMATION_STATE.json` (this was a 2026-05-13 regression fix).
- `--mode confirmation` — multi-seed / full-budget formal verification. Requires
  non-placeholder `metrics/results_summary.json` and episode evidence; audit follows this
  gate and is checked by `--mode claim`.
- `--mode claim` — final gate before writing defensible claims. Adds non-empty
  `verified_results.jsonl` (each record must include `source_json_path` and
  `env_validation_id`) and `claims/CLAIMS_FROM_RESULTS.md`, and the audit verdict must
  not be `FAIL/FAILED/BLOCKED/REJECTED`.
- `--mode automation` — read-only health check for a Codex heartbeat/cron. Requires
  `RUN_CONTEXT.json`, `reports/AUTOMATION_STATE.json`, `reports/TRAINING_MONITOR.md`,
  `index.json`, and `consecutive_failures < 3`.

## Reviewer Independence

For audit or claim review, pass raw artifact paths instead of executor summaries:

- Good: `RUN_CONTEXT.json`, `ENV_DEPENDENCIES.json`, `TRAINING_CONTRACT.md`,
  `EXPERIMENT_PRESET.md`, `commands.sh`, `config/`, `metrics/results_summary.json`,
  `verified_results.jsonl`, logs, queue state.
- Avoid: "The run passed and SAC was best" without source file paths.

If using a subagent prompt card, give it only the minimum task-local context and raw paths.
Do not provide the intended verdict, suspected fix, or claim wording unless the review task
explicitly requires judging that wording.
