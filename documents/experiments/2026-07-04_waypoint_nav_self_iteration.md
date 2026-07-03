---
title: Waypoint Nav Self Iteration Experiment
version: 1.0.0
created: 2026-07-04
updated: 2026-07-04
author: Wang Zihao
status: draft
---

# Waypoint Nav Self Iteration Experiment

Machine-readable plan:

```text
documents/experiments/2026-07-04_waypoint_nav_self_iteration.yaml
```

Goal: within a 10 hour remote window, obtain a usable waypoint navigation DRL
controller and keep the loop auditable. The first confirmed target is
`waypoint_nav/trainability/medium`; `trainability/easy` is already a known
usable sanity baseline, and `trainability/hard` is deferred until medium is
confirmed.

## Launch

Generate remote commands:

```bash
conda run -n auv python algorithms/baseline/drl/waypoint_nav_self_iteration.py \
  --plan documents/experiments/2026-07-04_waypoint_nav_self_iteration.yaml \
  commands --batch sanity_easy

conda run -n auv python algorithms/baseline/drl/waypoint_nav_self_iteration.py \
  --plan documents/experiments/2026-07-04_waypoint_nav_self_iteration.yaml \
  commands --batch medium_reward_search

conda run -n auv python algorithms/baseline/drl/waypoint_nav_self_iteration.py \
  --plan documents/experiments/2026-07-04_waypoint_nav_self_iteration.yaml \
  commands --batch ppo_medium_long_probe
```

The printed commands use `remote_experiment.py submit --sync`, so the local
branch must be committed and pushed before launch.

## Analyze

After workers finish or produce enough evidence:

```bash
conda run -n auv python algorithms/baseline/drl/waypoint_nav_self_iteration.py \
  analyze --run-dir algorithms/baseline/result/waypoint_nav_selfiter_medium_reward_search_20260704
```

Decision meanings:

| Decision | Meaning |
| --- | --- |
| `USABLE_MODEL_CANDIDATE` | Multi-seed threshold already met. Move to evidence aggregation. |
| `RUN_CONFIRMATION` | Single-seed candidate looks usable; run 3-seed confirmation. |
| `ITERATE_REWARD_OR_EXTEND_BUDGET` | Some success signal exists; inspect reward terms and run a focused next batch. |
| `DIAGNOSE_REWARD_ENV` | No success signal; inspect reward terms, termination, and rollout before new changes. |
| `INSPECT` | Runtime/pipeline issue or no successful jobs. |

## Safety Boundary

Allowed automatic changes are reward-only waypoint-nav trainability presets.
Changing `env.py`, success thresholds, termination truth, evaluator success
logic, or wrapper order requires explicit user alignment.
