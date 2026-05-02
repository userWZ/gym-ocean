# Residual RL Pilot Batch 1 Report

## Status

- Remote run: `go_20260502_103633_ouc-server_residual_pilot_batch1`
- Exit code: `0`
- Scope: pilot only, not a formal paper claim
- Environment validation: `residual_rl_four_task_matrix_20260502`

## Candidate Table

| Task | Difficulty | PID return | PPO return | Best residual return | Best residual success | Decision |
| --- | --- | ---: | ---: | --- | ---: | --- |
| hover | moderate | 1998.56 | 631.15 | AR-PPO 2072.84 | 0.00 | watchlist |
| path_following | moderate | 314.84 | -2224.11 | Res-PPO 324.89 | 1.00 | watchlist |
| path_following | rough | 338.88 | -1989.24 | Res-PPO 397.64 | 1.00 | promote_to_confirmation |
| terrain_following | moderate | -340.50 | -3126.99 | Res-PPO -136.35 | 0.90 | promote_to_safety_gated_confirmation |
| terrain_following | rough | -333.39 | -6384.75 | AR-PPO -667.89 | 0.00 | do_not_promote |

## Recommended Next Step

- Promote `path_following/rough` with `Res-PPO` to 3-seed confirmation.
- Promote `terrain_following/moderate` with `Res-PPO` only as a safety-gated confirmation candidate.
- Treat `path_following/moderate` and `hover/moderate` as watchlist candidates.
- Do not promote `terrain_following/rough` from this pilot.

## Gate Summary

Gate statistics are stored in `metrics/pilot_batch1_gate_summary.json`.
