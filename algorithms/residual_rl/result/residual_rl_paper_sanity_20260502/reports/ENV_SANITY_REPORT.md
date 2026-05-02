---
title: Residual RL Environment Sanity Report
version: 1.0.0
created: 2026-05-02
updated: 2026-05-02
author: Codex
status: draft
---

# Residual RL Environment Sanity Report

## Scope

This report records the local residual environment and wrapper sanity gate for
the four-task matrix. It supports engineering readiness, not formal paper
claims.

## Command

```bash
python3 algorithms/residual_rl/validate_envs.py
```

## Result

- Status: passed
- Summary: `60/60 passed, 0 failed`
- Tasks: PathFollowing, Hover, TrajectoryTracking, TerrainFollowing
- Difficulty presets: calm, moderate, rough
- Checks per preset: config load, basic reset/step, PID baseline 200-step
  rollout, additive wrapper rollout, adaptive wrapper rollout

## Notes

All active residual presets loaded and ran through the baseline and wrapper
checks. The PID baselines survived the 200-step sanity rollout for all 12
task/difficulty combinations, which is the right foundation for Residual RL:
the learned residual is now improving a meaningful controller instead of hiding
environment or baseline defects.

This is still not a formal `env_validation_id`. Before long confirmation runs
or paper claims, create a full `analysis/env_validation/result/...` package with
config snapshots, independent random rollout evidence, trainability smoke,
audit, and a verdict.
