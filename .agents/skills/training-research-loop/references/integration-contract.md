# Gym-Ocean Skill Integration Contract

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

| Phase transition | Activation predicate | Required artifact |
| --- | --- | --- |
| Environment -> training | `ENV_DEPENDENCIES.json.validation_verdict` is not `failed` for exploratory runs; not `failed/exploratory_only` for formal claims | `ENV_DEPENDENCIES.json` |
| Contract -> execution | `TRAINING_CONTRACT.md` exists and immutable hashes pass if listed | `TRAINING_CONTRACT.md`, `RUN_CONTEXT.json` |
| Plan -> remote queue | sanity command succeeds and expected output path is writable | `queue_manifest.yaml`, sanity log |
| Pilot -> confirmation | pilot result is recorded as candidate, not claim | `PILOT_CANDIDATES.md` or `results.tsv` |
| Confirmation -> audit | metrics and episode evidence exist for planned seeds | `metrics/results_summary.json`, `evaluations/` |
| Audit -> claim | audit is PASS/WARN and each claim number is registered | `EXPERIMENT_AUDIT.*`, `verified_results.jsonl` |

## Verifiers

Prefer deterministic helpers before narrative judgment:

```bash
python .agents/skills/training-research-loop/scripts/check_immutable_hashes.py \
  --contract algorithms/<method>/result/<run_id>/TRAINING_CONTRACT.md \
  --root .

python .agents/skills/training-research-loop/scripts/verify_research_artifacts.py \
  --run-dir algorithms/<method>/result/<run_id> \
  --mode claim
```

Use `--mode pilot` for early smoke/pilot folders, `--mode confirmation` before formal
multi-seed runs are interpreted, and `--mode claim` before writing defensible claims.

## Reviewer Independence

For audit or claim review, pass raw artifact paths instead of executor summaries:

- Good: `RUN_CONTEXT.json`, `ENV_DEPENDENCIES.json`, `TRAINING_CONTRACT.md`,
  `metrics/results_summary.json`, `verified_results.jsonl`, logs, queue state.
- Avoid: "The run passed and SAC was best" without source file paths.

If using a subagent prompt card, give it only the minimum task-local context and raw paths.
Do not provide the intended verdict, suspected fix, or claim wording unless the review task
explicitly requires judging that wording.

