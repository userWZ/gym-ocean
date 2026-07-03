# Training Contract

## Objective

## Primary Metric
- Name:
- Direction: lower-is-better | higher-is-better
- Extraction:
- Minimum meaningful delta:

## Secondary Metrics
- VRAM:
- Throughput:
- Params:
- Wall-clock:
- Stability:

## Immutable Files
| Path | Reason | SHA256 |
| --- | --- | --- |

## Editable Files
| Path | Allowed changes |
| --- | --- |

## Data And Split
- Train:
- Validation:
- Test:
- Tokenizer / preprocessing:
- Leakage checks:

## Gym-Ocean Configuration
- Scenario: `<task>/<category>/<preset>`
- Environment preset: `gym_ocean/config/<task>/<category>/<preset>.yaml`
- Algorithm config: `algorithms/<method>/drl/configs/<algo>.yaml`
- CLI overrides: `config/cli_overrides.yaml`
- Resolved env snapshot: `config/resolved_env.yaml`
- Rule: environment presets define task/environment semantics only; algorithm configs define training hyperparameters only.

## Commands
- Baseline command:
- Pilot command:
- Confirmation command:
- Metric extraction command:

## Budget
- Pilot:
- Confirmation:
- Timeout:
- Hardware:

## Seed Policy
- Pilot seed:
- Confirmation seeds:

## Keep / Revert Policy
- Keep if:
- Discard if:
- Crash policy:
- Simplicity policy:

## Gym-Ocean Paths
- Training output: `algorithms/<method>/output/<run_id>/`
- Result / audit output: `algorithms/<method>/result/<run_id>/`
- Required result layout (per-run by train.py/evaluate.py):
  - `RUN_CONTEXT.json`
  - `RUN_NOTE.md`
  - `commands.sh`
  - `metrics.json`
  - `config/`
  - `METHOD_CONTEXT.json`
  - `ENV_DEPENDENCIES.json`
  - `TRAINING_CONTRACT.md`
  - `metrics/results_summary.json`
  - `reports/TRAINING_MONITOR.md`
  - `evaluations/`
  - `index.json`
- formal (confirmation+): `seeds_summary.json` (n_seeds>=3) + real env verdict/id
- claim: `audit/`, `verified_results.jsonl`, `claims/`
- monitor/automation tooling only (train.py does not write it): `reports/AUTOMATION_STATE.json`

## Claim Boundary
Pilot results may suggest candidates only. Claims require confirmation, ablation, and audit.
