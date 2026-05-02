# Training Contract

## Objective

Run Residual RL AUV control experiments with a sanity-first workflow. The immediate goal is to verify the remote training/evaluation pipeline on `ouc-server`, then expand to the paper matrix only after the remote sanity passes.

This contract is exploratory until a formal `analysis/env_validation/result/<env_validation_id>/` exists.

## Primary Metric

- Name: evaluation return mean.
- Direction: higher-is-better.
- Extraction: `return_mean` from `*_summary.json` produced by `algorithms/residual_rl/run_paper_experiments.py` or `algorithms/residual_rl/evaluate.py`.
- Minimum meaningful delta: 5% relative improvement over the classical baseline on the same task, difficulty, seed set, and evaluator.

## Secondary Metrics

- Success rate from `success_rate`.
- Safety from termination breakdown and unsafe termination rate.
- Tracking error RMSE: task-specific KPI fields in summary JSON.
- Control quality: action smoothness, energy where available, residual norm.
- AR-PPO interpretability: gate value distribution and correlations from `analyze_gating.py`.
- Wall-clock and runtime health from remote `.remote_runs/<run_id>/run.log`.

## Immutable Files

| Path | Reason | SHA256 |
| --- | --- | --- |
| algorithms/residual_rl/run_paper_experiments.py | Main experiment/evaluation orchestrator | be5c39d48f605fac09eb30e92c018fae6b16c4d9e26709120db62afa3eb9c116 |
| algorithms/residual_rl/evaluate.py | Evaluator and metric extraction | 931a94e7a56a4b2499ebc4231c22c0bac44f391be92902e7c6af5ece38d75d0b |
| algorithms/residual_rl/registry.py | Task/method/config matrix | d458c6b5f0f80fbde9045076e51a470dea6b4313828500a30298397817dbf0a7 |
| gym_ocean/envs/wrappers/residual/wrapper.py | Residual and adaptive wrapper semantics | 3cbf9aa3274cb70dfd964d2c87acba44870335bb3a12d6879f01681a33ae7808 |
| gym_ocean/envs/wrappers/residual/baseline_adapters.py | Baseline adapter behavior | 63ab46f6fe3b923206952e9517712fbf30f48b85d8dc8e57b1c2ad1df4cee40d |
| algorithms/residual_rl/evaluate_baselines.py | Baseline quality gate | 643bfe209c48c1fb91b6f170c3ff2f6bf4459670df6258158285452ff61f7da9 |
| gym_ocean/config/residual_rl/*.yaml | Scenario ground truth | See ENV_DEPENDENCIES.json |

## Editable Files

| Path | Allowed changes |
| --- | --- |
| `algorithms/residual_rl/run_paper_experiments.py` | Execution-only fixes before contract freeze; no metric or success changes |
| `algorithms/residual_rl/train_residual.py` | Training-side hyperparameters and callback plumbing |
| `algorithms/residual_rl/run_ablation.py` | Ablation scheduling only |
| `algorithms/residual_rl/pretrain_bc.py` | BC warm-start implementation only |
| `algorithms/residual_rl/collect_pid_data.py` | PID rollout data collection only |

Forbidden without a new contract: evaluator metric changes, environment reward/termination changes, task config ground truth changes, success condition changes, and baseline quality threshold changes.

## Data And Split

- Train: online interaction with Gym-Ocean task configs from `algorithms/residual_rl/registry.py`.
- Validation: SB3 `EvalCallback` episodes during training.
- Test/evaluation: post-training `run_episodes` summaries with fixed seeds and `DEFAULT_EVAL_EPISODES=50` for formal confirmation.
- Leakage checks: no reuse of evaluation summaries for training updates beyond standard `EvalCallback` model selection.

## Commands

- Local preflight:
  - `python3 -m pytest tests/unit/envs/test_residual_rl.py -q`
  - `python3 -m pytest tests/unit/algorithms/test_classical_baselines.py tests/unit/algorithms/test_residual_baseline_quality.py -q`
  - `python3 algorithms/residual_rl/validate_envs.py`
  - `python3 algorithms/residual_rl/evaluate_baselines.py --episodes 3 --seed 42`
- Remote sanity command:
  - `python algorithms/residual_rl/run_paper_experiments.py --task path_following --difficulty calm --method pid res_ppo ar_ppo --quick --seed 42`
- Confirmation command template:
  - `python algorithms/residual_rl/run_paper_experiments.py --task <task> --difficulty <difficulty> --method pid ppo res_ppo ar_ppo --seeds 42 43 44`
- Metric extraction command:
  - `python algorithms/residual_rl/analyze_results.py --results-dir algorithms/residual_rl/result/paper`

## Budget

- Pilot/sanity: PathFollowing calm, methods `pid/res_ppo/ar_ppo`, seed `42`, quick timesteps from registry.
- Confirmation: 3 seeds `42,43,44`, 50 evaluation episodes per model.
- Timeout: sanity 30 minutes; full per job budget depends on task and difficulty.
- Hardware: `ouc-server`, GPU `0` for sanity; later batch may use GPUs `0,1,2`.

## Seed Policy

- Pilot seed: `42`.
- Confirmation seeds: `42,43,44`.
- No seed cherry-picking for formal claims.

## Keep / Revert Policy

- Keep if remote sanity trains, evaluates, writes summaries, and has no NaN/OOM/runtime failure.
- Discard if training crashes, evaluator fails, summaries are missing, or gate statistics are absent for AR-PPO.
- Crash policy: inspect remote run log first; if code/config change is needed, stop and open engineering handoff.
- Simplicity policy: prefer baseline fixes and small hyperparameter changes over new algorithmic machinery.

## Gym-Ocean Paths

- Training output: `algorithms/residual_rl/output/`.
- Result output: `algorithms/residual_rl/result/`.
- Contract output: `algorithms/residual_rl/result/residual_rl_paper_sanity_20260502/`.

## Claim Boundary

Quick and sanity runs may support pipeline readiness only. Paper claims require formal environment validation, multi-seed confirmation, ablation, audit, and `verified_results.jsonl`.
