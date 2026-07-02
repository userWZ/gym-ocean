# <run_id>

## Objective
- Question:
- Expected signal:
- Out of scope:

## Code State
- branch:
- commit:
- git status: clean | dirty
- remote sync: `remote_experiment.py --sync`

## Environment And Task
- method: baseline | safe_rl | residual_rl | pinn
- scenario: `<task>/<category>/<preset>`
- matrix id: none | `gym_ocean/config/<task>/matrix.md::<id>`
- env config source: `gym_ocean/config/<task>/<category>/<preset>.yaml`
- env changes: none | list files
- env validation: random rollout | smoke | `<env_validation_id>`

## Algorithm And Budget
- algo: PPO | SAC | TD3 | DDPG | other
- algorithm config: `algorithms/<method>/drl/configs/<algo>.yaml`
- timesteps:
- n_envs:
- seeds:
- eval episodes:
- VecNormalize / wrappers:

## Config Snapshots
- algorithm snapshot: `config/algorithm.yaml`
- env preset snapshot: `config/env_preset.yaml`
- resolved env snapshot: `config/resolved_env.yaml`
- CLI overrides: `config/cli_overrides.yaml`
- config sources: `config/config_sources.md`

## Device
- host: 5090 | ouc-server | 2080ti
- gpus:
- expected duration:

## Artifacts
- output:
- result:
- remote run:

## Pass Criteria
- runtime:
- training:
- eval:

## Risks
- possible failures:
- first diagnosis path: runtime | training | env_definition | rl_eval | algorithm
