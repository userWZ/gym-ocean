# Confirmation Plan

## Gate

Do not start confirmation until the baseline-first pilot queue produces valid
summaries for `pid`, `ppo`, `res_ppo`, and `ar_ppo` on the selected task and
difficulty.

## Main Confirmation Matrix

For each pilot winner, run:

```bash
python algorithms/residual_rl/run_paper_experiments.py \
  --task <task> \
  --difficulty <difficulty> \
  --method pid ppo res_ppo ar_ppo \
  --seeds 42 43 44
```

Evaluation uses the registry default of 50 episodes. The primary metric remains
`return_mean`; secondary metrics are success rate, unsafe termination, tracking
error RMSE, action smoothness, residual norm, and adaptive gate statistics.

## First-Pass Candidates

- `path_following/moderate`
- `path_following/rough`
- `hover/moderate`
- `terrain_following/moderate`
- `terrain_following/rough`

## Stress Tests

- `hover/rough`
- `trajectory_tracking/rough`

Stress tests can support failure analysis but must not be used for first-pass
paper main claims.

## Decisive Ablations

Run in this order after at least one main candidate is confirmed:

1. Additive residual scale: `0.1`, `0.2`, `0.3`, `0.5`.
2. Adaptive gate bias: `beta=-3`, `-2`, `-1`, `0`.
3. Warm-start: `Res-PPO` vs `Res-PPO-BC`.

## Audit Boundary

No claim is supported until results are audited and registered in
`verified_results.jsonl` with source file, seed, config hash, commit, and
environment validation ID.
