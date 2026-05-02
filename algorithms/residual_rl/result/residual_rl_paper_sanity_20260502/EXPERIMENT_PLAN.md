# Experiment Plan

## Stage 0: Completed Local Sanity

| Check | Command | Result |
| --- | --- | --- |
| Wrapper tests | `python3 -m pytest tests/unit/envs/test_residual_rl.py -q` | 31 passed |
| Baseline tests | `python3 -m pytest tests/unit/algorithms/test_classical_baselines.py tests/unit/algorithms/test_residual_baseline_quality.py -q` | 6 passed |
| Env smoke | `python3 algorithms/residual_rl/validate_envs.py` | 60/60 passed |
| Baseline gate | `python3 algorithms/residual_rl/evaluate_baselines.py --episodes 3 --seed 42` | 10/12 ready |
| Local quick | `python3 algorithms/residual_rl/run_paper_experiments.py --task path_following --difficulty calm --method pid res_ppo ar_ppo --quick` | Completed |

## Stage 1: Remote Sanity

Status: completed as exploratory smoke.

Completed remote smoke:

- Run ID: `go_20260502_094332_ouc-server_residual_pf_calm_smoke_cpu`
- Result root: `algorithms/residual_rl/result/remote_sanity/pf_calm_20260502_094334`
- Summary: PID, Res-PPO, and AR-PPO all trained/evaluated; AR-PPO emitted gate statistics.

Original quick command, retained as the remote sanity template:

```bash
python algorithms/residual_rl/run_paper_experiments.py \
  --task path_following \
  --difficulty calm \
  --method pid res_ppo ar_ppo \
  --quick \
  --seed 42
```

Pass criteria:

- Remote run exits with code `0`.
- Summary JSON exists under `algorithms/residual_rl/result/`.
- `pid`, `res_ppo`, and `ar_ppo` all produce evaluation summaries.
- AR-PPO summary contains gate statistics.

## Stage 2: Confirmation Candidate Queue

Do not start until Stage 1 passes and formal environment validation exists.

Environment validation:

- ID: `residual_rl_four_task_matrix_20260502`
- Verdict: `validated_with_warnings`
- Main-claim candidates: 10 residual presets
- Stress tests: `hover/rough`, `trajectory_tracking/rough`

First pilot queue:

Priority order:

1. PathFollowing moderate and rough: `pid ppo res_ppo ar_ppo`, seeds `42 43 44`.
2. Hover moderate: `pid ppo res_ppo ar_ppo`, seeds `42 43 44`.
3. TerrainFollowing moderate and rough: `pid ppo res_ppo ar_ppo`, seeds `42 43 44`.
4. TrajectoryTracking moderate: `pid ppo res_ppo ar_ppo`, seeds `42 43 44`.

Run seed `42` quick pilot first for the top five jobs, then expand winners to
seeds `42 43 44`. Keep `hover/rough` and `trajectory_tracking/rough` as stress
tests until their baseline status improves.

## Analysis

After each batch:

```bash
python algorithms/residual_rl/analyze_results.py --results-dir algorithms/residual_rl/result/paper
python algorithms/residual_rl/analyze_gating.py --task path_following hover terrain_following --difficulty moderate --n-episodes 20
```

No quantitative claim should be written before audit and verified registry.
