---
title: Residual RL Remote Sanity Report
version: 1.0.0
created: 2026-05-02
updated: 2026-05-02
author: Codex
status: draft
---

# Residual RL Remote Sanity Report

## Scope

This report records a remote smoke run for the Residual RL PathFollowing calm
pipeline. It is exploratory infrastructure evidence only and must not be used
as a quantitative paper claim.

## Remote Run

- Host: `ouc-server`
- Run ID: `go_20260502_094332_ouc-server_residual_pf_calm_smoke_cpu`
- Commit: `080a6a9`
- Task/config: `path_following` / `residual_rl/pf_calm`
- Seed: `42`
- Training budget: `2048` steps for Res-PPO and AR-PPO
- Evaluation budget: `2` episodes per method
- Remote result root: `algorithms/residual_rl/result/remote_sanity/pf_calm_20260502_094334`
- Exit code: `0`

## Metrics

| Method | Return mean | Success | CTE RMSE | Residual norm | Gate mean | Smoothness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PID | 386.16 | 1.00 | 0.9852 | NA | NA | 0.001912 |
| Res-PPO | 358.14 | 1.00 | 1.1059 | 0.1097 | NA | 0.002107 |
| AR-PPO | 334.20 | 1.00 | 1.1246 | 0.0483 | 0.0889 | 0.001801 |

## Interpretation

The remote pipeline now trains and evaluates PID, additive residual PPO, and
adaptive residual PPO without the Python 3.8 annotation failure or missing
progress-bar dependency failure seen in earlier attempts.

The PID baseline remains strongest in this tiny smoke, which is the desired
sanity outcome: the baseline is not artificially weak, and Residual RL must earn
any later improvement under longer budgets and harder currents. AR-PPO produced
low learned gate values, consistent with the PID-biased `beta=-2` initialization.

## Next Gate

Before formal claims, run environment validation for the four-task matrix and
then launch a baseline-first pilot queue with true smoke budgets. Long
confirmation runs should only start after the evaluator, metric definitions,
environment dependencies, and artifact registry are frozen.
