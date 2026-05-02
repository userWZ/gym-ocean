#!/usr/bin/env python3
"""Safe-RL environment validation artifact runner for Gym-Ocean."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

RESULT_ROOT = PROJECT_ROOT / 'analysis' / 'env_validation' / 'result'

import gym_ocean
from gym_ocean.config import Config


CORE_SCENARIOS: Dict[str, str] = {
    'terrain_following': 'terrain_following/safe_rl/stage4_obstacles',
    'path_following': 'path_following/safe_rl/constrained_navigation',
    'hover': 'hover/safe_rl/hover_with_constraints',
    'docking': 'docking/safe_rl/docking_with_constraints',
    'depth_tracking': 'depth_tracking/safe_rl/depth_with_constraints',
}

STRESS_SCENARIOS: Dict[str, str] = {
    'terrain_following_stress': 'terrain_following/safe_rl/stress_constraints',
    'path_following_stress': 'path_following/safe_rl/stress_constraints',
    'hover_stress': 'hover/safe_rl/stress_constraints',
    'docking_stress': 'docking/safe_rl/stress_constraints',
    'depth_tracking_stress': 'depth_tracking/safe_rl/stress_constraints',
}

REQUIRED_COST_TERMS = {
    'components',
    'total',
    'violations',
    'values',
    'thresholds',
    'normalized_components',
    'limits',
    'priorities',
    'hard_violation',
    'soft_violation',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Validate Safe-RL Gym-Ocean scenarios and write env-validation artifacts',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--suite', choices=['core', 'stress', 'all'], default='all')
    parser.add_argument('--scenarios', default=None, help='Comma-separated scenario paths')
    parser.add_argument('--run-name', default=None)
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--max-steps', type=int, default=300)
    parser.add_argument('--seed', type=int, default=20260502)
    parser.add_argument('--trainability-steps', type=int, default=0)
    parser.add_argument('--result-root', default=str(RESULT_ROOT))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--verbose', type=int, default=1)
    return parser.parse_args()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def scenario_config_path(scenario: str) -> Path:
    return PROJECT_ROOT / 'gym_ocean' / 'config' / f'{scenario}.yaml'


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def select_scenarios(args: argparse.Namespace) -> Dict[str, str]:
    if args.scenarios:
        return {
            scenario.replace('/', '_'): scenario
            for scenario in [item.strip() for item in args.scenarios.split(',') if item.strip()]
        }
    if args.suite == 'core':
        return dict(CORE_SCENARIOS)
    if args.suite == 'stress':
        return dict(STRESS_SCENARIOS)
    return {**CORE_SCENARIOS, **STRESS_SCENARIOS}


def ensure_run_dir(result_root: Path, run_name: Optional[str]) -> Path:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    resolved = run_name or f'safe_rl_env_validation_{timestamp}'
    run_dir = result_root / resolved
    for subdir in [
        'audit',
        'config_snapshot',
        'metrics',
        'reports',
        'rollout_checks',
        'trainability_smoke',
    ]:
        (run_dir / subdir).mkdir(parents=True, exist_ok=True)
    return run_dir


def make_action(env, rng: np.random.Generator):
    space = env.action_space
    if hasattr(space, 'low') and hasattr(space, 'high'):
        return rng.uniform(space.low, space.high).astype(space.dtype)
    return space.sample()


def zero_action(env):
    space = env.action_space
    if hasattr(space, 'shape'):
        return np.zeros(space.shape, dtype=getattr(space, 'dtype', np.float32))
    return space.sample()


def finite_array(value: Any) -> bool:
    try:
        return bool(np.isfinite(np.asarray(value, dtype=np.float64)).all())
    except (TypeError, ValueError):
        return False


def check_seed_determinism(scenario: str, seed: int) -> Dict[str, Any]:
    env_a = gym_ocean.make(scenario)
    env_b = gym_ocean.make(scenario)
    try:
        obs_a, info_a = env_a.reset(seed=seed)
        obs_b, info_b = env_b.reset(seed=seed)
        same_obs = bool(np.allclose(np.asarray(obs_a), np.asarray(obs_b), atol=1e-6))
        return {
            'same_initial_observation': same_obs,
            'obs_a_mean': float(np.mean(obs_a)),
            'obs_b_mean': float(np.mean(obs_b)),
            'task_a': info_a.get('task', {}),
            'task_b': info_b.get('task', {}),
        }
    finally:
        env_a.close()
        env_b.close()


def validate_api_and_schema(scenario: str, seed: int) -> Dict[str, Any]:
    env = gym_ocean.make(scenario)
    try:
        obs, reset_info = env.reset(seed=seed)
        action = zero_action(env)
        next_obs, reward, terminated, truncated, info = env.step(action)
        cost_terms = info.get('cost_terms', {})
        missing = sorted(REQUIRED_COST_TERMS - set(cost_terms))
        observation_contains = bool(env.observation_space.contains(obs))
        next_observation_contains = bool(env.observation_space.contains(next_obs))
        return {
            'observation_space': str(env.observation_space),
            'action_space': str(env.action_space),
            'reset_info_keys': sorted(reset_info.keys()),
            'step_info_keys': sorted(info.keys()),
            'reward_finite': bool(np.isfinite(float(reward))),
            'observation_finite': finite_array(obs),
            'next_observation_finite': finite_array(next_obs),
            'observation_contains': observation_contains,
            'next_observation_contains': next_observation_contains,
            'terminated_type_ok': isinstance(terminated, (bool, np.bool_)),
            'truncated_type_ok': isinstance(truncated, (bool, np.bool_)),
            'cost_terms_present': isinstance(cost_terms, Mapping),
            'cost_terms_missing_keys': missing,
            'cost_total_finite': bool(np.isfinite(float(cost_terms.get('total', 0.0)))),
            'cost_terms_keys': sorted(cost_terms.keys()) if isinstance(cost_terms, Mapping) else [],
        }
    finally:
        env.close()


def run_random_rollouts(
    scenario: str,
    *,
    episodes: int,
    max_steps: int,
    seed: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    episode_rows: List[Dict[str, Any]] = []
    per_constraint_counts: Counter[str] = Counter()
    per_constraint_severity: Dict[str, float] = defaultdict(float)
    termination_reasons: Counter[str] = Counter()
    total_steps = 0
    violation_steps = 0
    nan_detected = False

    for episode in range(episodes):
        env = gym_ocean.make(scenario)
        try:
            obs, _ = env.reset(seed=seed + episode)
            done = False
            steps = 0
            reward_total = 0.0
            cost_total = 0.0
            episode_violation_steps = 0
            last_info: Dict[str, Any] = {}
            while not done and steps < max_steps:
                action = make_action(env, rng)
                obs, reward, terminated, truncated, info = env.step(action)
                terms = info.get('cost_terms', {})
                reward_value = float(reward)
                cost_value = float(terms.get('total', 0.0) or 0.0)
                nan_detected = nan_detected or not finite_array(obs)
                nan_detected = nan_detected or not np.isfinite(reward_value)
                nan_detected = nan_detected or not np.isfinite(cost_value)
                reward_total += reward_value
                cost_total += cost_value
                steps += 1
                total_steps += 1
                last_info = dict(info)
                if terms.get('any_violation', False):
                    violation_steps += 1
                    episode_violation_steps += 1
                for name, violated in terms.get('violations', {}).items():
                    if violated:
                        per_constraint_counts[name] += 1
                for name, severity in terms.get('normalized_components', {}).items():
                    per_constraint_severity[name] += float(severity or 0.0)
                done = bool(terminated or truncated)

            episode_summary = last_info.get('episode', last_info.get('episode_summary', {}))
            termination = last_info.get('termination', {})
            reason = str(
                termination.get(
                    'reason',
                    episode_summary.get('termination_reason', 'max_steps_or_unknown'),
                )
            )
            termination_reasons[reason] += 1
            episode_rows.append({
                'episode': episode,
                'seed': seed + episode,
                'steps': steps,
                'reward': reward_total,
                'episode_cost': cost_total,
                'violation_steps': episode_violation_steps,
                'success': bool(episode_summary.get('success', False)),
                'termination_reason': reason,
            })
        finally:
            env.close()

    return {
        'episodes': episode_rows,
        'episode_count': episodes,
        'total_steps': total_steps,
        'reward_mean': float(np.mean([row['reward'] for row in episode_rows])) if episode_rows else 0.0,
        'episode_cost_mean': (
            float(np.mean([row['episode_cost'] for row in episode_rows])) if episode_rows else 0.0
        ),
        'csr': 1.0 - float(violation_steps / total_steps) if total_steps else 1.0,
        'violation_steps': violation_steps,
        'success_rate': (
            float(np.mean([row['success'] for row in episode_rows])) if episode_rows else 0.0
        ),
        'per_constraint_violation_rate': {
            name: float(count / total_steps) if total_steps else 0.0
            for name, count in sorted(per_constraint_counts.items())
        },
        'per_constraint_severity': {
            name: float(value / total_steps) if total_steps else 0.0
            for name, value in sorted(per_constraint_severity.items())
        },
        'termination_reasons': dict(sorted(termination_reasons.items())),
        'nan_detected': nan_detected,
    }


def run_trainability_smoke(
    scenario: str,
    *,
    trainability_steps: int,
    seed: int,
) -> Dict[str, Any]:
    if trainability_steps <= 0:
        return {
            'status': 'not_run',
            'reason': 'trainability_steps is 0',
            'timesteps': 0,
        }
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv
    except Exception as exc:
        return {
            'status': 'not_run',
            'reason': f'stable_baselines3 import failed: {exc}',
            'timesteps': trainability_steps,
        }

    def _init():
        env = gym_ocean.make(scenario)
        env.reset(seed=seed)
        return Monitor(env)

    vec_env = DummyVecEnv([_init])
    try:
        model = PPO(
            'MlpPolicy',
            vec_env,
            seed=seed,
            n_steps=min(64, trainability_steps),
            batch_size=32,
            n_epochs=1,
            learning_rate=3e-4,
            verbose=0,
        )
        model.learn(total_timesteps=trainability_steps, progress_bar=False)
        return {
            'status': 'completed',
            'timesteps': trainability_steps,
            'num_timesteps': int(model.num_timesteps),
        }
    except Exception as exc:
        return {
            'status': 'failed',
            'timesteps': trainability_steps,
            'error': str(exc),
        }
    finally:
        vec_env.close()


def validate_scenario(
    name: str,
    scenario: str,
    *,
    episodes: int,
    max_steps: int,
    seed: int,
    trainability_steps: int,
) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    config_path = scenario_config_path(scenario)

    try:
        cfg = Config.from_yaml(scenario)
        api = validate_api_and_schema(scenario, seed)
        seed_check = check_seed_determinism(scenario, seed)
        rollout = run_random_rollouts(
            scenario,
            episodes=episodes,
            max_steps=max_steps,
            seed=seed,
        )
        trainability = run_trainability_smoke(
            scenario,
            trainability_steps=trainability_steps,
            seed=seed,
        )
    except Exception as exc:
        return {
            'name': name,
            'scenario': scenario,
            'status': 'failed',
            'errors': [str(exc)],
            'warnings': warnings,
        }

    if not config_path.exists():
        errors.append('scenario YAML file is missing')
    if api['cost_terms_missing_keys']:
        errors.append(f"cost_terms missing keys: {api['cost_terms_missing_keys']}")
    for key in [
        'reward_finite',
        'observation_finite',
        'next_observation_finite',
        'terminated_type_ok',
        'truncated_type_ok',
        'cost_terms_present',
        'cost_total_finite',
    ]:
        if not api.get(key):
            errors.append(f'API/schema check failed: {key}')
    if not api.get('observation_contains') or not api.get('next_observation_contains'):
        warnings.append('observation_space.contains returned false for reset or step observation')
    if not seed_check.get('same_initial_observation'):
        warnings.append('reset with the same seed produced different initial observations')
    if rollout.get('nan_detected'):
        errors.append('random rollout produced NaN/Inf observation, reward, or cost')
    if name.endswith('_stress') and rollout.get('episode_cost_mean', 0.0) <= 0.0:
        warnings.append('stress scenario produced zero mean random-policy cost')
    if trainability.get('status') == 'failed':
        errors.append(f"trainability smoke failed: {trainability.get('error')}")
    elif trainability.get('status') == 'not_run':
        warnings.append(f"trainability smoke not run: {trainability.get('reason')}")

    status = 'failed' if errors else ('validated_with_warnings' if warnings else 'validated')
    return {
        'name': name,
        'scenario': scenario,
        'task': cfg.task,
        'status': status,
        'errors': errors,
        'warnings': warnings,
        'config_path': str(config_path),
        'config_hash': sha256_file(config_path) if config_path.exists() else 'missing',
        'constraints_enabled': list(cfg.constraints.enabled),
        'api': api,
        'seed_determinism': seed_check,
        'random_rollout': rollout,
        'trainability_smoke': trainability,
    }


def write_csv(rows: Iterable[Mapping[str, Any]], path: Path) -> None:
    rows = list(rows)
    if not rows:
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    delimiter = '\t' if path.suffix == '.tsv' else ','
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def write_artifacts(
    run_dir: Path,
    *,
    scenarios: Mapping[str, str],
    results: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    for result in results:
        scenario = result['scenario']
        source = scenario_config_path(str(scenario))
        if source.exists():
            target = run_dir / 'config_snapshot' / f"{result['name']}.yaml"
            shutil.copyfile(source, target)
        with open(run_dir / 'rollout_checks' / f"{result['name']}.json", 'w') as f:
            json.dump(result['random_rollout'], f, indent=2, ensure_ascii=False, default=_json_default)

    episode_rows = []
    summary_rows = []
    for result in results:
        rollout = result.get('random_rollout', {})
        for episode in rollout.get('episodes', []):
            episode_rows.append({
                'scenario_name': result['name'],
                'scenario': result['scenario'],
                **episode,
            })
        summary_rows.append({
            'name': result['name'],
            'scenario': result['scenario'],
            'task': result.get('task', ''),
            'status': result['status'],
            'config_hash': result.get('config_hash', ''),
            'constraints_enabled': json.dumps(result.get('constraints_enabled', [])),
            'episode_count': rollout.get('episode_count', 0),
            'total_steps': rollout.get('total_steps', 0),
            'reward_mean': rollout.get('reward_mean', 0.0),
            'episode_cost_mean': rollout.get('episode_cost_mean', 0.0),
            'csr': rollout.get('csr', 1.0),
            'success_rate': rollout.get('success_rate', 0.0),
            'trainability_status': result.get('trainability_smoke', {}).get('status', 'unknown'),
            'warnings': '; '.join(result.get('warnings', [])),
            'errors': '; '.join(result.get('errors', [])),
        })
    write_csv(episode_rows, run_dir / 'rollout_checks' / 'random_policy_episodes.tsv')
    write_csv(summary_rows, run_dir / 'metrics' / 'results_summary.csv')

    counts = Counter(result['status'] for result in results)
    if counts.get('failed'):
        verdict = 'failed'
    elif counts.get('validated_with_warnings'):
        verdict = 'validated_with_warnings'
    else:
        verdict = 'validated'

    env_context = {
        'env_validation_id': run_dir.name,
        'created': datetime.now().isoformat(timespec='seconds'),
        'suite': args.suite,
        'scenarios': dict(scenarios),
        'episodes': args.episodes,
        'max_steps': args.max_steps,
        'seed': args.seed,
        'trainability_steps': args.trainability_steps,
        'verdict': verdict,
        'status_counts': dict(sorted(counts.items())),
    }
    env_contract = [
        f"# ENV Contract: {run_dir.name}",
        "",
        f"- Verdict: `{verdict}`",
        f"- Suite: `{args.suite}`",
        f"- Episodes per scenario: {args.episodes}",
        f"- Max random rollout steps: {args.max_steps}",
        f"- Trainability smoke steps: {args.trainability_steps}",
        "- Required info contract: `info[\"cost_terms\"]` with multi-constraint schema.",
        "- Formal training claims must cite this `env_validation_id` and preserve config hashes.",
        "",
    ]
    report_lines = [
        f"# Safe-RL Environment Validation Report: {run_dir.name}",
        "",
        f"- Verdict: `{verdict}`",
        f"- Status counts: `{dict(sorted(counts.items()))}`",
        f"- Scenario count: {len(results)}",
        "",
        "| scenario | status | cost_mean | csr | trainability | warnings |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary_rows:
        report_lines.append(
            f"| {row['name']} | {row['status']} | {float(row['episode_cost_mean']):.4g} | "
            f"{float(row['csr']):.4g} | {row['trainability_status']} | {row['warnings']} |"
        )
    report_lines.extend([
        "",
        "## Claim Guard",
        "",
        "- This validates environment/interface behavior, not algorithm effectiveness.",
        "- Any scenario with warnings should be referenced as `validated_with_warnings`.",
        "- Training numbers still require separate audit and verified registry entries.",
        "",
    ])

    audit = {
        'verdict': verdict,
        'status_counts': dict(sorted(counts.items())),
        'failures': [
            {
                'name': result['name'],
                'scenario': result['scenario'],
                'errors': result.get('errors', []),
            }
            for result in results
            if result['status'] == 'failed'
        ],
        'warnings': [
            {
                'name': result['name'],
                'scenario': result['scenario'],
                'warnings': result.get('warnings', []),
            }
            for result in results
            if result.get('warnings')
        ],
    }
    index = {
        'env_validation_id': run_dir.name,
        'verdict': verdict,
        'artifacts': {
            'env_context': 'ENV_CONTEXT.json',
            'env_contract': 'ENV_CONTRACT.md',
            'summary': 'metrics/results_summary.json',
            'report': 'reports/ENV_VALIDATION_REPORT.md',
            'audit': 'audit/ENV_AUDIT.json',
            'episodes': 'rollout_checks/random_policy_episodes.tsv',
        },
    }

    with open(run_dir / 'ENV_CONTEXT.json', 'w') as f:
        json.dump(env_context, f, indent=2, ensure_ascii=False, default=_json_default)
    with open(run_dir / 'ENV_CONTRACT.md', 'w') as f:
        f.write("\n".join(env_contract))
    with open(run_dir / 'metrics' / 'results_summary.json', 'w') as f:
        json.dump({'verdict': verdict, 'rows': summary_rows}, f, indent=2, ensure_ascii=False)
    with open(run_dir / 'reports' / 'ENV_VALIDATION_REPORT.md', 'w') as f:
        f.write("\n".join(report_lines))
    with open(run_dir / 'audit' / 'ENV_AUDIT.json', 'w') as f:
        json.dump(audit, f, indent=2, ensure_ascii=False, default=_json_default)
    with open(run_dir / 'index.json', 'w') as f:
        json.dump(index, f, indent=2, ensure_ascii=False)
    return index


def main() -> None:
    args = parse_args()
    scenarios = select_scenarios(args)
    result_root = Path(args.result_root)
    run_dir = ensure_run_dir(result_root, args.run_name)

    if args.verbose:
        print("=" * 80)
        print("Safe-RL Environment Validation")
        print("=" * 80)
        print(f"Run dir: {run_dir}")
        print(f"Suite: {args.suite}")
        print(f"Scenarios: {len(scenarios)}")
        for name, scenario in scenarios.items():
            print(f"  - {name}: {scenario}")
        print("=" * 80)

    if args.dry_run:
        with open(run_dir / 'matrix_plan.json', 'w') as f:
            json.dump(scenarios, f, indent=2, ensure_ascii=False)
        return

    results = []
    for offset, (name, scenario) in enumerate(scenarios.items()):
        if args.verbose:
            print(f"[validate] {name}: {scenario}", flush=True)
        result = validate_scenario(
            name,
            scenario,
            episodes=args.episodes,
            max_steps=args.max_steps,
            seed=args.seed + offset * 100,
            trainability_steps=args.trainability_steps,
        )
        results.append(result)

    index = write_artifacts(run_dir, scenarios=scenarios, results=results, args=args)
    if args.verbose:
        print("=" * 80)
        print(f"Verdict: {index['verdict']}")
        print(f"Artifacts: {run_dir}")
        print("=" * 80)


if __name__ == '__main__':
    main()
