---
title: Residual RL Four-Task Environment Validation
version: 1.0.0
created: 2026-05-02
updated: 2026-05-02
author: Codex
status: draft
---

# Residual RL Four-Task Environment Validation

## Verdict

`validated_with_warnings`

The active Residual RL environment matrix can be used for baseline-first pilot
training and later confirmation, provided the listed warnings are carried into
audit and claim text. This validation does not make algorithm-performance
claims by itself.

## Evidence

- Config snapshots: `config_snapshot/residual_rl/`
- Random rollout reports: `rollout_checks/config_reports/`
- Random rollout summary: `rollout_checks/random_policy_summary.json`
- Residual wrapper sanity: `trainability_smoke/residual_validate_envs.log`
- Audit: `audit/ENV_AUDIT.json`

## Summary

| Check | Result |
| --- | --- |
| Residual presets covered | 12/12 |
| Main-claim presets | 10 |
| Stress-test presets | 2 |
| Independent random rollout reports | 12/12 generated |
| Config reports with errors | 0 |
| Residual env/wrapper sanity | 60/60 passed |
| Full PPO/SAC trainability gate | Warning: not available for all 12 presets |

## Main Matrix

- PathFollowing: calm, moderate, rough
- Hover: calm, moderate
- TrajectoryTracking: calm, moderate
- TerrainFollowing: calm, moderate, rough

## Stress Tests

- Hover rough (`residual_rl/hover_strong`)
- TrajectoryTracking rough (`residual_rl/tt_rough`)

These stress tests may be used for failure-mode analysis, but not for the first
paper main claim.

## Warnings

- Several random-policy reports are marked warning because of reward scale or
  reward variance diagnostics.
- Hover rough and TrajectoryTracking rough are excluded from first-pass main
  conclusions until their classical baselines are tuned.
- A complete PPO/SAC trainability gate for every residual preset is still a
  tooling gap; the current evidence combines random rollout checks and residual
  wrapper sanity.

## Claim Boundary

This `env_validation_id` permits pilot and confirmation runs to be linked to a
formal environment artifact. Final quantitative claims still require
multi-seed confirmation, audit, verified result registration, and result-to-claim
judgment.
