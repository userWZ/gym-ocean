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
- Required result layout:
  - `RUN_CONTEXT.json`
  - `METHOD_CONTEXT.json`
  - `ENV_DEPENDENCIES.json`
  - `EXPERIMENT_PLAN.md`
  - `queue_manifest.yaml`
  - `queue_state/queue_state.json`
  - `metrics/results_summary.json`
  - `reports/TRAINING_MONITOR.md`
  - `reports/AUTOMATION_STATE.json`
  - `audit/`
  - `claims/`
  - `verified_results.jsonl`
  - `index.json`

## Claim Boundary
Pilot results may suggest candidates only. Claims require confirmation, ablation, and audit.
