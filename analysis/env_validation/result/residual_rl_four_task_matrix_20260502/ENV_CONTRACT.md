# Environment Contract

## Objective

Validate the Residual RL four-task matrix before any quantitative paper claim.
This environment validation covers the active PathFollowing, Hover,
TrajectoryTracking, and TerrainFollowing residual presets. Docking is excluded.

## Matrix

Main-claim candidates:

- `path_following`: calm, moderate, rough
- `hover`: calm, moderate
- `trajectory_tracking`: calm, moderate
- `terrain_following`: calm, moderate, rough

Stress tests only:

- `hover`: rough (`residual_rl/hover_strong`)
- `trajectory_tracking`: rough (`residual_rl/tt_rough`)

## Frozen Interfaces

- Environment configs: `gym_ocean/config/residual_rl/*.yaml` snapshots under
  `config_snapshot/residual_rl/`.
- Task registry: `algorithms/residual_rl/registry.py`.
- Residual wrapper semantics: additive residual action and adaptive gate action
  contracts from `gym_ocean/envs/wrappers/residual/wrapper.py`.
- Baseline controller selection: `pid`, `hover_pid`, `trajectory_tracking`,
  and `los_pid` according to the residual registry.

## Validation Commands

```bash
python3 algorithms/residual_rl/validate_envs.py
```

For each of the 12 residual presets:

```bash
python3 algorithms/baseline/validate_env.py \
  --config <residual_config> \
  --episodes 5 \
  --quiet \
  --export-report analysis/env_validation/result/residual_rl_four_task_matrix_20260502/rollout_checks/config_reports/<config>.yaml
```

## Verdict Policy

- `validated`: all reports pass and full trainability gate is available.
- `validated_with_warnings`: environment/API/random rollout checks pass, but
  non-blocking warnings remain.
- `exploratory_only`: missing evidence prevents formal comparison.
- `failed`: any config has creation, reset, NaN/Inf, or execution errors.

Current verdict: `validated_with_warnings`.

## Known Warnings

- Full PPO/SAC trainability gate is not available for all 12 residual presets
  without adding new tooling.
- `hover/rough` and `trajectory_tracking/rough` remain stress tests because
  their classical baseline quality gate previously reported unsafe termination
  above 5%.
- Random-policy reward diagnostics emit warnings for several non-hover tasks;
  no config creation error, NaN/Inf observation, or rollout crash was found.
