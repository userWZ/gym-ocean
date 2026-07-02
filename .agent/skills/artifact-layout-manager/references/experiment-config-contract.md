---
title: Gym-Ocean Experiment Config Contract
version: 1.0.0
created: 2026-07-01
status: draft
---

# Gym-Ocean Experiment Config Contract

This reference is the config-side companion to `artifact-layout.md`. Load it when a skill
creates, reviews, runs, freezes, audits, or promotes a Gym-Ocean training experiment.

Canonical project sources:

- `gym_ocean/config/README.md`
- `documents/guides/02_configuration_guide.md`
- `documents/guides/12_experiment_configuration_standard.md`
- `gym_ocean/config/_core/config.py`
- `gym_ocean/config/_core/loader.py`
- `gym_ocean/config/_core/task_config.py`
- `gym_ocean/config/_core/environs_config.py`
- `gym_ocean/config/_core/sensor.py`
- `tests/integration/test_config_preset_contracts.py`

## Config Layers

Environment config loads in this order:

```text
gym_ocean/config/defaults.yaml
-> gym_ocean/config/<task>/default.yaml
-> gym_ocean/config/<task>/<category>/<preset>.yaml
-> runtime overrides
```

Only these reusable environment preset categories are allowed:

```text
trainability/
robustness/
benchmarks/
```

`matrix.yaml` and `matrix.md` are indexes for paper matrices; they are not passed to
`gym_ocean.make()` or `compose_config()` as scenarios. Training commands use the scenario name
from the matrix row, for example `waypoint_nav/trainability/easy`.

Algorithm config lives under:

```text
algorithms/<method>/drl/configs/<algo_or_variant>.yaml
```

Run-level snapshots live under:

```text
algorithms/<method>/result/<run_id>/config/
├── algorithm.yaml
├── env_preset.yaml
├── resolved_env.yaml
├── cli_overrides.yaml
└── config_sources.md
```

## Allowed Contents

Environment presets may contain environment and task semantics:

- `task`, `vehicle_type`, `thrust_mode`, `step_size`, `max_steps`
- `env.current`, `env.terrain`, `env.bounds`
- `fls`, `dvl`, `usbl`, observation switches
- `task_config`, including `path` and `obstacles` where the TaskConfig supports them
- `rewards`, `reward_weights`, `reward_configs`
- Safe-RL-consumed `costs`, `cost_configs`, `constraints`

Environment presets must not contain:

- PPO/SAC/TD3/DDPG hyperparameters
- TensorBoard, checkpoint, output path, remote host, GPU, queue, or run id
- one-off seeds or CLI-only overrides
- algorithm-specific tuning written to make a single curve look better

Algorithm configs may contain SB3/training parameters, including budget defaults,
normalization, policy kwargs, save/eval frequency, batch sizes, replay settings, action noise,
and similar training-side choices. They must not redefine the environment.

## Schema Rules

The active environment schema is dataclass based. Unknown keys can be silently ignored by
`Config.from_dict` unless caught by tests, so every new or changed preset must pass the config
contract tests.

Use `Config.from_yaml(<scenario>)` or `compose_config(<scenario>)`; do not hand-roll YAML merges.

Field placement:

- Task-specific fields go directly under `task_config:`.
- `task_config.path` accepts only `PathConfig` fields.
- `task_config.obstacles` accepts only `ObstacleConfig` fields.
- Ocean current is `env.current`; legacy `env.ocean` is only a compatibility mapping, not the
  preferred style.
- Sensor config uses top-level `fls`, `dvl`, `usbl` plus task-level enable/observe switches.

## Required Checks

After changing an environment preset:

```bash
conda run -n auv pytest tests/integration/test_config_preset_contracts.py -m "not slow"
conda run -n auv python algorithms/baseline/validate_env.py --config <scenario> --episodes 20 --verbose
```

After changing an algorithm config or training config loader:

```bash
conda run -n auv pytest tests/unit/algorithms/ -m "not slow"
conda run -n auv python algorithms/baseline/drl/train.py \
  --scenario <scenario> \
  --config algorithms/<method>/drl/configs/<config>.yaml \
  --timesteps 1000 \
  --n-envs 1
```

This pipeline smoke only verifies loading, wrappers, logging, saving, and NaN/crash behavior.
Use remote pilot/full runs for learning curves or reward-shaping conclusions.

Before remote execution, freeze config provenance in `EXPERIMENT_PRESET.md`, `commands.sh`,
`metrics.json`, and `config/`.
