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
- Training output: `algorithms/<algo>/output/<run_id>/`
- Result / audit output: `algorithms/<algo>/result/<run_id>/`

## Claim Boundary
Pilot results may suggest candidates only. Claims require confirmation, ablation, and audit.
