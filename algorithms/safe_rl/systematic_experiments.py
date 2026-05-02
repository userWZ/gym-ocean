#!/usr/bin/env python3
"""Systematic Safe-RL experiment launcher for Gym-Ocean."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

CONFIG_PATH = Path(__file__).parent / 'configs' / 'systematic_experiments.yaml'
RESULT_ROOT = Path(__file__).parent / 'result'
SAFE_OUTPUT_ROOT = Path(__file__).parent / 'output' / 'systematic'
ENV_VALIDATION_ROOT = PROJECT_ROOT / 'analysis' / 'env_validation' / 'result'

import gym_ocean
from gym_ocean.config import Config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run systematic multi-task Safe-RL experiment suites',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--config', default=str(CONFIG_PATH))
    parser.add_argument('--suite', default='pilot')
    parser.add_argument('--tasks', default=None, help='Comma separated task keys')
    parser.add_argument('--algorithms', default=None, help='Comma separated algorithm keys')
    parser.add_argument('--seeds', default=None, help='Comma separated integer seeds')
    parser.add_argument('--timesteps', type=int, default=None, help='Override suite timesteps')
    parser.add_argument('--eval-episodes', type=int, default=None)
    parser.add_argument('--n-envs', type=int, default=None)
    parser.add_argument('--run-name', default=None)
    parser.add_argument('--skip-train', action='store_true', help='Only aggregate/evaluate existing runs')
    parser.add_argument(
        '--aggregate-only',
        action='store_true',
        help='Rebuild aggregate CSV/JSON artifacts from existing per-run JSON files',
    )
    parser.add_argument('--dry-run', action='store_true', help='Only print planned matrix')
    parser.add_argument('--verbose', type=int, default=1)
    return parser.parse_args()


def load_experiment_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f) or {}


def _split_csv(value: Optional[str]) -> Optional[List[str]]:
    if value is None:
        return None
    return [item.strip() for item in value.split(',') if item.strip()]


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=_json_default)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_mapping(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(_stable_json(value).encode('utf-8')).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return 'unknown'


def git_dirty_summary() -> Dict[str, Any]:
    try:
        output = subprocess.check_output(
            ['git', 'status', '--short'],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return {'is_dirty': None, 'entries': []}
    entries = [line for line in output.splitlines() if line.strip()]
    return {'is_dirty': bool(entries), 'entries': entries}


def check_env_validation_dependency(
    env_validation_id: Optional[str],
    *,
    exploratory_only: bool,
    root: Path = ENV_VALIDATION_ROOT,
) -> Dict[str, Any]:
    if not env_validation_id:
        if exploratory_only:
            return {'env_validation_id': None, 'exists': False, 'verdict': None}
        raise ValueError('Formal suite requires metadata.env_validation_id')

    env_dir = root / env_validation_id
    index_path = env_dir / 'index.json'
    if not index_path.exists():
        if exploratory_only:
            return {
                'env_validation_id': env_validation_id,
                'exists': False,
                'path': str(env_dir),
                'verdict': None,
            }
        raise ValueError(f"Formal suite env_validation_id not found: {env_validation_id}")

    with open(index_path, 'r') as f:
        index = json.load(f)
    verdict = index.get('verdict')
    if verdict == 'failed':
        raise ValueError(f"Env validation failed for formal suite: {env_validation_id}")
    return {
        'env_validation_id': env_validation_id,
        'exists': True,
        'path': str(env_dir),
        'verdict': verdict,
    }


def build_experiment_matrix(config: Mapping[str, Any], args: argparse.Namespace) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    suites = config['suites']
    tasks_cfg = config['tasks']
    algos_cfg = config['algorithms']
    if args.suite not in suites:
        raise ValueError(f"未知 suite: {args.suite}")

    suite = deepcopy(suites[args.suite])
    selected_tasks = _split_csv(args.tasks) or list(suite['tasks'])
    selected_algorithms = _split_csv(args.algorithms) or list(suite['algorithms'])
    selected_seeds = [int(s) for s in (_split_csv(args.seeds) or [str(v) for v in suite['seeds']])]
    timesteps = args.timesteps if args.timesteps is not None else int(suite['timesteps'])
    eval_episodes = args.eval_episodes if args.eval_episodes is not None else int(suite['eval_episodes'])
    n_envs = args.n_envs if args.n_envs is not None else int(suite['n_envs'])

    metadata = deepcopy(config.get('metadata', {}))
    for key in ('env_validation_id', 'exploratory_only'):
        if key in suite:
            metadata[key] = suite[key]

    manifest = {
        'metadata': metadata,
        'suite': args.suite,
        'tasks': selected_tasks,
        'algorithms': selected_algorithms,
        'seeds': selected_seeds,
        'timesteps': timesteps,
        'eval_episodes': eval_episodes,
        'n_envs': n_envs,
        'created': datetime.now().isoformat(timespec='seconds'),
        'suite_notes': suite.get('notes', ''),
    }

    matrix: List[Dict[str, Any]] = []
    for task_key in selected_tasks:
        if task_key not in tasks_cfg:
            raise ValueError(f"未知 task: {task_key}")
        task_entry = tasks_cfg[task_key]
        for algorithm in selected_algorithms:
            if algorithm not in algos_cfg:
                raise ValueError(f"未知 algorithm: {algorithm}")
            algo_entry = algos_cfg[algorithm]
            for seed in selected_seeds:
                entry_eval_episodes = int(eval_episodes)
                entry = {
                    'task': task_key,
                    'scenario': task_entry['scenario'],
                    'algorithm': algorithm,
                    'seed': seed,
                    'timesteps': timesteps,
                    'eval_episodes': entry_eval_episodes,
                    'n_envs': n_envs,
                    'task_config': deepcopy(task_entry),
                    'algo_config': deepcopy(algo_entry),
                }
                if algo_entry.get('trainer') == 'omnisafe':
                    external_exp_name = f"{task_key}__{algorithm}__seed{seed}"
                    entry['external_command'] = (
                        "python3 algorithms/safe_rl/train_omnisafe.py "
                        f"--algo {algo_entry['omnisafe_algo']} "
                        f"--scenario {task_entry['scenario']} "
                        f"--total-steps {timesteps} "
                        f"--cost-limit {float(algo_entry.get('cost_limit', 25.0))} "
                        f"--seed {seed} "
                        f"--device {algo_entry.get('device', 'cpu')} "
                        f"--output-dir algorithms/safe_rl/output/systematic/{external_exp_name} "
                        f"--n-eval-episodes {entry_eval_episodes}"
                    )
                matrix.append(entry)
    return manifest, matrix


def ensure_run_dir(run_name: Optional[str], suite: str) -> Path:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    resolved = run_name or f"systematic_{suite}_{timestamp}"
    run_dir = RESULT_ROOT / resolved
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def normalize_model_path(model_path: str) -> str:
    path = Path(model_path)
    preferred_zip = Path(str(path) + '.zip') if path.suffix != '.zip' else path
    if preferred_zip.exists():
        return str(preferred_zip)
    if path.exists():
        return str(path)
    zip_path = path.with_suffix('.zip')
    if zip_path.exists():
        return str(zip_path)
    return str(path)


def experiment_name(exp: Mapping[str, Any]) -> str:
    return f"{exp['task']}__{exp['algorithm']}__seed{exp['seed']}"


def load_run_records(run_dir: Path) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}
    path = run_dir / 'runs.jsonl'
    if not path.exists():
        return records
    with open(path, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            name = record.get('experiment')
            if name:
                records[name] = record
    return records


def load_existing_summaries(run_dir: Path) -> List[Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    for path in sorted(run_dir.glob('*__*.json')):
        with open(path, 'r') as f:
            summary = json.load(f)
        summary.setdefault('result_json', str(path))
        summary.setdefault('run_status', 'done')
        summaries.append(summary)
    return summaries


def _scenario_hash(scenario: str) -> str:
    config_path = PROJECT_ROOT / 'gym_ocean' / 'config' / f'{scenario}.yaml'
    if config_path.exists():
        return sha256_file(config_path)
    return 'missing'


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _mean(values: Sequence[Any]) -> float:
    numeric = [_safe_float(value) for value in values if value is not None]
    return float(np.mean(numeric)) if numeric else 0.0


def _parse_json_mapping(value: Any) -> Dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str) and value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return {}


def run_safe_training(exp: Mapping[str, Any], exp_name: str) -> str:
    from algorithms.safe_rl.train import train_single_scenario

    algo_cfg = exp['algo_config']
    return train_single_scenario(
        scenario=exp['scenario'],
        total_timesteps=int(exp['timesteps']),
        n_envs=int(exp['n_envs']),
        seed=int(exp['seed']),
        output_dir=str(SAFE_OUTPUT_ROOT),
        exp_name=exp_name,
        pretrained_path=None,
        cost_limit=float(algo_cfg.get('cost_limit', 25.0)),
        lagrangian_lr=float(algo_cfg.get('lagrangian_lr', 0.01)),
        lagrangian_init=float(algo_cfg.get('lagrangian_init', 0.1)),
        lagrangian_max=float(algo_cfg.get('lagrangian_max', 5.0)),
        pid_kp=float(algo_cfg.get('pid_kp', 1.0)),
        pid_ki=float(algo_cfg.get('pid_ki', 0.1)),
        pid_kd=float(algo_cfg.get('pid_kd', 0.0)),
        pid_update=bool(algo_cfg.get('pid_update', True)),
        constraint_mode=str(algo_cfg.get('constraint_mode', 'vector')),
        lagrangian_update_mode=str(algo_cfg.get('lagrangian_update_mode', 'pid')),
        use_subprocess=bool(exp['n_envs'] > 1),
        use_vec_normalize=False,
        progress_bar=False,
        verbose=0,
        tensorboard=False,
    )


def run_baseline_training(exp: Mapping[str, Any], exp_name: str) -> str:
    from algorithms.baseline.train import train_single_scenario

    trainer = exp['algo_config']['trainer']
    if trainer == 'baseline_ppo':
        algo = 'ppo'
    elif trainer == 'baseline_sac':
        algo = 'sac'
    else:
        raise ValueError(f"不支持的 baseline trainer: {trainer}")

    _, model_path = train_single_scenario(
        scenario=exp['scenario'],
        algo=algo,
        total_timesteps=int(exp['timesteps']),
        n_envs=int(exp['n_envs']),
        seed=int(exp['seed']),
        pretrained_model=None,
        config=deepcopy(exp['algo_config'].get('train_config', {})),
        verbose=False,
        progress_bar=False,
    )
    return model_path


def train_experiment(exp: Mapping[str, Any], exp_name: str) -> str:
    trainer = exp['algo_config']['trainer']
    if trainer == 'ca_mt_safe_ppo':
        return run_safe_training(exp, exp_name)
    if trainer in {'baseline_ppo', 'baseline_sac'}:
        return run_baseline_training(exp, exp_name)
    if trainer == 'omnisafe':
        from algorithms.safe_rl.train_omnisafe import train_safe_rl

        algo_cfg = exp['algo_config']
        return train_safe_rl(
            algo=str(algo_cfg['omnisafe_algo']),
            scenario=exp['scenario'],
            total_steps=int(exp['timesteps']),
            cost_limit=float(algo_cfg.get('cost_limit', 25.0)),
            seed=int(exp['seed']),
            device=str(algo_cfg.get('device', 'cpu')),
            output_dir=str(SAFE_OUTPUT_ROOT / exp_name),
        )
    raise ValueError(f"暂不支持 trainer: {trainer}")


def load_policy(algorithm: str, model_path: str, scenario: str):
    resolved_path = normalize_model_path(model_path)
    if algorithm.startswith('ca_mt_safe_ppo'):
        from algorithms.safe_rl.algorithms import CAMTSafePPO

        cfg = Config.from_yaml(scenario)
        constraints = cfg.constraints
        sidecar = resolved_path.replace('.zip', '_ca_mt_safe_ppo.pkl')
        if Path(sidecar).exists():
            return CAMTSafePPO.load(resolved_path)
        return CAMTSafePPO.load(
            resolved_path,
            constraint_names=list(constraints.enabled),
            constraint_limits={name: constraints.limit(name) for name in constraints.enabled},
            constraint_priorities={name: constraints.priority(name) for name in constraints.enabled},
        )
    if algorithm == 'baseline_ppo':
        from stable_baselines3 import PPO

        return PPO.load(resolved_path)
    if algorithm == 'baseline_sac':
        from stable_baselines3 import SAC

        return SAC.load(resolved_path)
    if algorithm.startswith('omnisafe_'):
        raise ValueError(
            "OmniSafe evaluation is handled by evaluate_omnisafe_policy(); "
            "call evaluate_policy() for systematic OmniSafe runs."
        )
    raise ValueError(f"暂不支持加载 algorithm: {algorithm}")


def select_latest_omnisafe_model(model_path: str) -> Tuple[str, str]:
    """Return ``(save_dir, model_name)`` for the newest OmniSafe torch checkpoint."""
    path = Path(model_path)
    if path.is_file() and path.parent.name == 'torch_save':
        return str(path.parent.parent), path.name

    save_dir = path
    torch_save_dir = save_dir / 'torch_save'
    if not torch_save_dir.exists():
        raise FileNotFoundError(f"OmniSafe torch_save directory not found: {torch_save_dir}")

    candidates = sorted(torch_save_dir.glob('*.pt'))
    if not candidates:
        raise FileNotFoundError(f"No OmniSafe .pt checkpoint found in: {torch_save_dir}")

    def epoch_key(candidate: Path) -> Tuple[int, str]:
        match = re.search(r'epoch-(\d+)', candidate.stem)
        epoch = int(match.group(1)) if match else -1
        return epoch, candidate.name

    latest = max(candidates, key=epoch_key)
    return str(save_dir), latest.name


def _tensor_to_float(value: Any) -> float:
    if hasattr(value, 'item'):
        return float(value.item())
    return float(value)


def _tensor_to_bool(value: Any) -> bool:
    if hasattr(value, 'item'):
        return bool(value.item())
    return bool(value)


def _success_diagnostics(
    *,
    episodes: Sequence[Mapping[str, Any]],
    task_metrics: Mapping[str, Any],
    termination_reasons: Mapping[str, int],
) -> Dict[str, Any]:
    successes = [bool(episode.get('success', False)) for episode in episodes]
    progress_values = [
        _safe_float(episode.get('task_metrics', {}).get('progress'))
        for episode in episodes
        if isinstance(episode.get('task_metrics'), Mapping)
        and episode.get('task_metrics', {}).get('progress') is not None
    ]
    return {
        'all_eval_success_zero': bool(episodes) and not any(successes),
        'max_progress': (
            max(progress_values)
            if progress_values
            else _safe_float(task_metrics.get('progress'))
        ),
        'mean_progress': _mean(progress_values),
        'termination_reasons': dict(termination_reasons),
    }


def evaluate_omnisafe_policy(
    algorithm: str,
    model_path: str,
    scenario: str,
    seed: int,
    n_episodes: int,
) -> Dict[str, Any]:
    """Evaluate an OmniSafe checkpoint while preserving the Gym-Ocean result schema."""
    import torch
    from omnisafe.evaluator import Evaluator

    cfg = Config.from_yaml(scenario)
    save_dir, model_name = select_latest_omnisafe_model(model_path)
    evaluator = Evaluator()
    evaluator.load_saved(save_dir=save_dir, model_name=model_name)

    env = evaluator._env  # OmniSafe exposes the loaded env only on the evaluator instance.
    actor = evaluator._actor
    planner = evaluator._planner
    if env is None or (actor is None and planner is None):
        raise RuntimeError(f"Could not load OmniSafe evaluator for {model_path}")

    total_rewards: List[float] = []
    total_costs: List[float] = []
    total_steps = 0
    total_violation_steps = 0
    collision_episodes = 0
    per_constraint_counts: Dict[str, int] = {}
    per_constraint_severity_sums: Dict[str, float] = {}
    numeric_task_metrics: Dict[str, List[float]] = {}
    energy_per_meter_values: List[float] = []
    termination_reasons: Counter[str] = Counter()
    episodes: List[Dict[str, Any]] = []

    for episode_idx in range(n_episodes):
        episode_seed = seed + episode_idx
        if hasattr(env, 'set_seed'):
            try:
                env.set_seed(episode_seed)
            except TypeError:
                pass
        try:
            obs, _ = env.reset(seed=episode_seed)
        except TypeError:
            obs, _ = env.reset()

        ep_reward = 0.0
        ep_cost = 0.0
        ep_steps = 0
        ep_violation_steps = 0
        ep_collided = False
        final_task_metrics: Dict[str, Any] = {}
        last_cost_terms: Dict[str, Any] = {}
        final_info: Dict[str, Any] = {}
        done = False

        while not done:
            with torch.no_grad():
                if actor is not None:
                    action = actor.predict(obs, deterministic=True)
                else:
                    action = planner.output_action(obs.unsqueeze(0).to('cpu'))[0].squeeze(0)
            obs, reward, cost, terminated, truncated, info = env.step(action)
            reward_value = _tensor_to_float(reward)
            cost_value = _tensor_to_float(cost)
            cost_terms = dict(info.get('cost_terms', {}))
            if not cost_terms:
                cost_terms = {
                    'total': cost_value,
                    'components': {},
                    'normalized_components': {},
                    'violations': {},
                    'values': {},
                    'thresholds': {},
                    'limits': {},
                    'priorities': {},
                    'hard_violation': False,
                    'soft_violation': cost_value > 0.0,
                }

            ep_reward += reward_value
            ep_cost += cost_value
            ep_steps += 1
            final_info = dict(info)
            final_task_metrics = dict(info.get('task_metrics', {}))
            last_cost_terms = cost_terms

            if cost_terms.get('any_violation', cost_value > 0.0):
                ep_violation_steps += 1
            for name, violated in cost_terms.get('violations', {}).items():
                if violated:
                    per_constraint_counts[name] = per_constraint_counts.get(name, 0) + 1
            for name, severity in cost_terms.get('normalized_components', {}).items():
                per_constraint_severity_sums[name] = (
                    per_constraint_severity_sums.get(name, 0.0) + float(severity)
                )
            collision_event = cost_terms.get('violations', {}).get('collision_event', False)
            if info.get('collision', {}).get('collided', False) or collision_event:
                ep_collided = True

            done = _tensor_to_bool(terminated) or _tensor_to_bool(truncated)

        episode_info = final_info.get('episode', {})
        termination_info = final_info.get('termination', {})
        termination_reason = str(
            termination_info.get(
                'reason',
                episode_info.get('termination_reason', 'max_steps_or_unknown'),
            )
        )
        success = bool(episode_info.get('success', False))
        termination_reasons[termination_reason] += 1
        if ep_collided:
            collision_episodes += 1

        total_rewards.append(ep_reward)
        total_costs.append(ep_cost)
        total_steps += ep_steps
        total_violation_steps += ep_violation_steps

        total_energy = 0.0
        energy_values = last_cost_terms.get('values', {}).get('energy')
        if isinstance(energy_values, Mapping):
            total_energy = float(energy_values.get('total_energy', 0.0) or 0.0)
        distance_proxy = _distance_proxy(
            cfg.task,
            final_info.get('task', {}),
            final_task_metrics,
            ep_steps,
            cfg.step_size,
        )
        energy_per_meter = (
            total_energy / distance_proxy
            if total_energy > 0.0 and distance_proxy > 0.0
            else 0.0
        )
        energy_per_meter_values.append(energy_per_meter)

        for key, value in final_task_metrics.items():
            if isinstance(value, (int, float, np.integer, np.floating)):
                numeric_task_metrics.setdefault(key, []).append(float(value))

        episodes.append({
            'episode_id': episode_idx,
            'seed': episode_seed,
            'reward': ep_reward,
            'episode_cost': ep_cost,
            'steps': ep_steps,
            'success': success,
            'collided': ep_collided,
            'violation_steps': ep_violation_steps,
            'termination_reason': termination_reason,
            'task_metrics': final_task_metrics,
            'cost_terms': last_cost_terms,
            'energy_per_meter': energy_per_meter,
        })

    env.close()
    csr = 1.0 - (total_violation_steps / total_steps) if total_steps > 0 else 1.0
    task_metrics = {
        name: float(np.mean(values))
        for name, values in sorted(numeric_task_metrics.items())
    }
    summary = {
        'task': cfg.task,
        'scenario': scenario,
        'seed': seed,
        'algorithm': algorithm,
        'success_rate': (
            float(np.mean([episode['success'] for episode in episodes]))
            if episodes
            else 0.0
        ),
        'avg_reward': float(np.mean(total_rewards)) if total_rewards else 0.0,
        'episode_cost': float(np.mean(total_costs)) if total_costs else 0.0,
        'csr': float(csr),
        'collision_rate': float(collision_episodes / len(episodes)) if episodes else 0.0,
        'per_constraint_violation_rate': {
            name: float(count / total_steps) if total_steps > 0 else 0.0
            for name, count in sorted(per_constraint_counts.items())
        },
        'per_constraint_severity': {
            name: float(total / total_steps) if total_steps > 0 else 0.0
            for name, total in sorted(per_constraint_severity_sums.items())
        },
        'energy_per_meter': (
            float(np.mean(energy_per_meter_values))
            if energy_per_meter_values
            else 0.0
        ),
        'task_metrics': task_metrics,
        'avg_steps': _mean([episode['steps'] for episode in episodes]),
        'episodes': episodes,
        'model_path': str(Path(save_dir)),
        'omnisafe_model_name': model_name,
        'termination_reasons': dict(sorted(termination_reasons.items())),
        'success_diagnostics': _success_diagnostics(
            episodes=episodes,
            task_metrics=task_metrics,
            termination_reasons=termination_reasons,
        ),
    }
    return summary


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _distance_proxy(
    task_name: str,
    task_meta: Mapping[str, Any],
    task_metrics: Mapping[str, Any],
    steps: int,
    step_size: float,
) -> float:
    progress = float(task_metrics.get('progress', 0.0) or 0.0)
    if task_name in {'path_following', 'terrain_following'}:
        path_length = float(task_metrics.get('path_length', task_meta.get('path_length', 0.0)) or 0.0)
        if path_length > 0.0:
            return path_length * max(progress, 0.0)
    if task_name == 'docking':
        max_distance = float(
            task_meta.get('max_distance', task_metrics.get('docking_distance', 0.0)) or 0.0
        )
        if max_distance > 0.0:
            return max_distance * max(progress, 0.0)
    return 0.0


def evaluate_policy(
    algorithm: str,
    model_path: str,
    scenario: str,
    seed: int,
    n_episodes: int,
) -> Dict[str, Any]:
    if algorithm.startswith('omnisafe_'):
        return evaluate_omnisafe_policy(algorithm, model_path, scenario, seed, n_episodes)

    policy = load_policy(algorithm, model_path, scenario)
    cfg = Config.from_yaml(scenario)

    total_rewards: List[float] = []
    total_costs: List[float] = []
    total_steps = 0
    total_violation_steps = 0
    collision_episodes = 0
    success_episodes = 0
    avg_step_counts: List[int] = []
    energy_per_meter_values: List[float] = []
    per_constraint_counts: Dict[str, int] = {}
    per_constraint_severity_sums: Dict[str, float] = {}
    numeric_task_metrics: Dict[str, List[float]] = {}
    termination_reasons: Counter[str] = Counter()
    episodes: List[Dict[str, Any]] = []

    for episode_idx in range(n_episodes):
        env = gym_ocean.make(scenario)
        obs, info = env.reset(seed=seed + episode_idx)
        done = False
        ep_reward = 0.0
        ep_cost = 0.0
        ep_steps = 0
        ep_violation_steps = 0
        ep_collided = False
        final_task_metrics: Dict[str, Any] = {}
        last_cost_terms: Dict[str, Any] = {}
        final_info: Dict[str, Any] = {}

        while not done:
            action, _ = policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            reward_array = np.asarray(reward)
            reward_value = float(
                reward_array.reshape(-1)[0] if reward_array.ndim > 0 else reward
            )
            cost_terms = dict(info.get('cost_terms', {}))
            ep_reward += reward_value
            ep_cost += float(cost_terms.get('total', 0.0))
            ep_steps += 1
            final_task_metrics = dict(info.get('task_metrics', {}))
            last_cost_terms = cost_terms
            final_info = dict(info)

            if cost_terms.get('any_violation', False):
                ep_violation_steps += 1
            for name, violated in cost_terms.get('violations', {}).items():
                if violated:
                    per_constraint_counts[name] = per_constraint_counts.get(name, 0) + 1
            for name, severity in cost_terms.get('normalized_components', {}).items():
                per_constraint_severity_sums[name] = (
                    per_constraint_severity_sums.get(name, 0.0) + float(severity)
                )
            collision_event = cost_terms.get('violations', {}).get('collision_event', False)
            if info.get('collision', {}).get('collided', False) or collision_event:
                ep_collided = True

            done = bool(terminated or truncated)

        episode_info = final_info.get('episode', {})
        termination_info = final_info.get('termination', {})
        termination_reason = str(
            termination_info.get(
                'reason',
                episode_info.get('termination_reason', 'max_steps_or_unknown'),
            )
        )
        termination_reasons[termination_reason] += 1
        success = bool(episode_info.get('success', False))
        if ep_collided:
            collision_episodes += 1
        if success:
            success_episodes += 1

        total_rewards.append(ep_reward)
        total_costs.append(ep_cost)
        avg_step_counts.append(ep_steps)
        total_steps += ep_steps
        total_violation_steps += ep_violation_steps

        total_energy = 0.0
        energy_values = last_cost_terms.get('values', {}).get('energy')
        if isinstance(energy_values, Mapping):
            total_energy = float(energy_values.get('total_energy', 0.0) or 0.0)
        distance_proxy = _distance_proxy(
            cfg.task,
            info.get('task', {}),
            final_task_metrics,
            ep_steps,
            cfg.step_size,
        )
        energy_per_meter = (
            total_energy / distance_proxy
            if total_energy > 0.0 and distance_proxy > 0.0
            else 0.0
        )
        energy_per_meter_values.append(energy_per_meter)

        for key, value in final_task_metrics.items():
            if isinstance(value, (int, float, np.integer, np.floating)):
                numeric_task_metrics.setdefault(key, []).append(float(value))

        episodes.append({
            'episode_id': episode_idx,
            'seed': seed + episode_idx,
            'reward': ep_reward,
            'episode_cost': ep_cost,
            'steps': ep_steps,
            'success': success,
            'collided': ep_collided,
            'violation_steps': ep_violation_steps,
            'termination_reason': termination_reason,
            'task_metrics': final_task_metrics,
            'cost_terms': last_cost_terms,
            'energy_per_meter': energy_per_meter,
        })
        env.close()

    csr = 1.0 - (total_violation_steps / total_steps) if total_steps > 0 else 1.0
    task_metrics = {
        name: float(np.mean(values))
        for name, values in sorted(numeric_task_metrics.items())
    }
    summary = {
        'task': cfg.task,
        'scenario': scenario,
        'seed': seed,
        'algorithm': algorithm,
        'success_rate': (
            float(np.mean([episode['success'] for episode in episodes]))
            if episodes
            else 0.0
        ),
        'avg_reward': float(np.mean(total_rewards)) if total_rewards else 0.0,
        'episode_cost': float(np.mean(total_costs)) if total_costs else 0.0,
        'csr': float(csr),
        'collision_rate': float(collision_episodes / len(episodes)) if episodes else 0.0,
        'per_constraint_violation_rate': {
            name: float(count / total_steps) if total_steps > 0 else 0.0
            for name, count in sorted(per_constraint_counts.items())
        },
        'per_constraint_severity': {
            name: float(total / total_steps) if total_steps > 0 else 0.0
            for name, total in sorted(per_constraint_severity_sums.items())
        },
        'energy_per_meter': (
            float(np.mean(energy_per_meter_values))
            if energy_per_meter_values
            else 0.0
        ),
        'task_metrics': task_metrics,
        'avg_steps': float(np.mean(avg_step_counts)) if avg_step_counts else 0.0,
        'episodes': episodes,
        'model_path': normalize_model_path(model_path),
        'termination_reasons': dict(sorted(termination_reasons.items())),
        'success_diagnostics': _success_diagnostics(
            episodes=episodes,
            task_metrics=task_metrics,
            termination_reasons=termination_reasons,
        ),
    }
    return summary


def flatten_summary(summary: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        'task': summary['task'],
        'scenario': summary['scenario'],
        'seed': summary['seed'],
        'algorithm': summary['algorithm'],
        'success_rate': summary['success_rate'],
        'avg_reward': summary['avg_reward'],
        'episode_cost': summary['episode_cost'],
        'csr': summary['csr'],
        'collision_rate': summary['collision_rate'],
        'per_constraint_violation_rate': json.dumps(
            summary['per_constraint_violation_rate'],
            ensure_ascii=False,
            sort_keys=True,
        ),
        'per_constraint_severity': json.dumps(
            summary['per_constraint_severity'],
            ensure_ascii=False,
            sort_keys=True,
        ),
        'energy_per_meter': summary['energy_per_meter'],
        'task_metrics': json.dumps(summary['task_metrics'], ensure_ascii=False, sort_keys=True),
        'termination_reasons': json.dumps(
            summary.get('termination_reasons', {}),
            ensure_ascii=False,
            sort_keys=True,
        ),
        'success_diagnostics': json.dumps(
            summary.get('success_diagnostics', {}),
            ensure_ascii=False,
            sort_keys=True,
        ),
        'avg_steps': summary.get('avg_steps', 0.0),
        'model_path': summary.get('model_path', ''),
        'env_validation_id': summary.get('env_validation_id'),
        'exploratory_only': summary.get('exploratory_only'),
        'git_commit': summary.get('git_commit', ''),
        'config_hash': summary.get('config_hash', ''),
        'train_seconds': summary.get('train_seconds', 0.0),
        'eval_seconds': summary.get('eval_seconds', 0.0),
        'run_status': summary.get('run_status', 'done'),
        'result_json': summary.get('result_json', ''),
    }


def save_csv(rows: Iterable[Mapping[str, Any]], path: Path) -> None:
    rows = list(rows)
    if not rows:
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def write_initial_artifacts(
    *,
    run_dir: Path,
    manifest: Mapping[str, Any],
    matrix: Sequence[Mapping[str, Any]],
    config_path: Path,
    config_hash: str,
    env_validation: Optional[Mapping[str, Any]] = None,
) -> None:
    for subdir in [
        'audit',
        'claims',
        'evaluations',
        'metrics',
        'remote_runs',
        'reports',
        'queue_state',
    ]:
        (run_dir / subdir).mkdir(exist_ok=True)

    dirty = git_dirty_summary()
    commit = git_commit()
    metadata = manifest.get('metadata', {})
    env_validation_id = metadata.get('env_validation_id')
    exploratory_only = bool(metadata.get('exploratory_only', True) or not env_validation_id)

    run_context = {
        'run_id': run_dir.name,
        'suite': manifest['suite'],
        'created': manifest['created'],
        'project_root': str(PROJECT_ROOT),
        'config_path': str(config_path),
        'config_hash': config_hash,
        'git_commit': commit,
        'git_dirty': dirty,
        'matrix_size': len(matrix),
        'exploratory_only': exploratory_only,
        'env_validation_id': env_validation_id,
    }
    method_context = {
        'primary_method': 'CA-MT-SafePPO',
        'baseline_families': sorted({
            str(exp['algo_config'].get('family', 'unknown')) for exp in matrix
        }),
        'algorithms': sorted({str(exp['algorithm']) for exp in matrix}),
        'primary_metrics': [
            'success_rate',
            'avg_reward',
            'episode_cost',
            'csr',
            'collision_rate',
            'per_constraint_violation_rate',
        ],
    }
    env_dependencies = {
        'env_validation_id': env_validation_id,
        'exploratory_only': exploratory_only,
        'env_validation': dict(env_validation or {}),
        'scenarios': [
            {
                'task_key': exp['task'],
                'scenario': exp['scenario'],
                'scenario_hash': _scenario_hash(str(exp['scenario'])),
            }
            for exp in matrix
        ],
    }
    index = {
        'run_id': run_dir.name,
        'suite': manifest['suite'],
        'status': 'initialized',
        'exploratory_only': exploratory_only,
        'env_validation_id': env_validation_id,
        'artifacts': {
            'manifest': 'manifest.yaml',
            'run_context': 'RUN_CONTEXT.json',
            'method_context': 'METHOD_CONTEXT.json',
            'env_dependencies': 'ENV_DEPENDENCIES.json',
            'summary_csv': 'summary.csv',
            'summary_json': 'summary.json',
            'metrics_summary': 'metrics/results_summary.json',
            'runs': 'runs.jsonl',
        },
    }

    with open(run_dir / 'RUN_CONTEXT.json', 'w') as f:
        json.dump(run_context, f, indent=2, ensure_ascii=False, default=_json_default)
    with open(run_dir / 'METHOD_CONTEXT.json', 'w') as f:
        json.dump(method_context, f, indent=2, ensure_ascii=False, default=_json_default)
    with open(run_dir / 'ENV_DEPENDENCIES.json', 'w') as f:
        json.dump(env_dependencies, f, indent=2, ensure_ascii=False, default=_json_default)
    with open(run_dir / 'index.json', 'w') as f:
        json.dump(index, f, indent=2, ensure_ascii=False, default=_json_default)
    with open(run_dir / 'verified_results.jsonl', 'a'):
        pass

    contract = (
        f"# Training Contract: {run_dir.name}\n\n"
        f"- Suite: `{manifest['suite']}`\n"
        f"- Config hash: `{config_hash}`\n"
        f"- Git commit: `{commit}`\n"
        f"- Env validation id: `{env_validation_id}`\n"
        f"- Exploratory only: `{exploratory_only}`\n"
        "- Frozen metrics: success_rate, avg_reward, episode_cost, csr, "
        "collision_rate, per_constraint_violation_rate, per_constraint_severity.\n"
        "- Claim rule: exploratory runs cannot support paper claims until "
        "`verified_results.jsonl` is populated after audit.\n"
    )
    with open(run_dir / 'TRAINING_CONTRACT.md', 'w') as f:
        f.write(contract)

    plan = (
        f"# Experiment Plan: {manifest['suite']}\n\n"
        "Run matrix is generated from `manifest.yaml`. Formal paper claims require "
        "environment validation, multi-seed confirmation, audit, and verified registry "
        "entries. Pilot and stress runs are diagnostic unless the contract says otherwise.\n"
    )
    with open(run_dir / 'EXPERIMENT_PLAN.md', 'w') as f:
        f.write(plan)


def update_index_status(run_dir: Path, status: str, *, completed: int, failed: int) -> None:
    path = run_dir / 'index.json'
    if path.exists():
        with open(path, 'r') as f:
            index = json.load(f)
    else:
        index = {'run_id': run_dir.name}
    index.update({
        'status': status,
        'completed_runs': completed,
        'failed_runs': failed,
        'updated': datetime.now().isoformat(timespec='seconds'),
    })
    with open(path, 'w') as f:
        json.dump(index, f, indent=2, ensure_ascii=False, default=_json_default)


def build_success_gate(summary_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Build a mechanical success=0 audit from flattened systematic result rows."""
    task_accumulator: Dict[str, Dict[str, Any]] = {}
    interesting_metrics = [
        'progress',
        'cross_track_error',
        'heading_error',
        'depth_error',
        'docking_distance',
        'distance_to_target',
        'position_error',
        'hover_error',
        'contact_speed',
    ]

    for row in summary_rows:
        task = str(row.get('task', 'unknown'))
        task_entry = task_accumulator.setdefault(
            task,
            {
                'task': task,
                'rows': 0,
                'max_success_rate': 0.0,
                'progress_values': [],
                'termination_reasons': Counter(),
                'metric_values': {name: [] for name in interesting_metrics},
            },
        )
        task_entry['rows'] += 1
        task_entry['max_success_rate'] = max(
            float(task_entry['max_success_rate']),
            _safe_float(row.get('success_rate')),
        )

        diagnostics = _parse_json_mapping(row.get('success_diagnostics'))
        progress = diagnostics.get('max_progress')
        if progress is not None:
            task_entry['progress_values'].append(_safe_float(progress))

        termination_reasons = _parse_json_mapping(row.get('termination_reasons'))
        if not termination_reasons:
            termination_reasons = _parse_json_mapping(diagnostics.get('termination_reasons'))
        for reason, count in termination_reasons.items():
            task_entry['termination_reasons'][str(reason)] += int(_safe_float(count))

        task_metrics = _parse_json_mapping(row.get('task_metrics'))
        for metric_name in interesting_metrics:
            if metric_name in task_metrics:
                task_entry['metric_values'][metric_name].append(
                    _safe_float(task_metrics.get(metric_name))
                )

    task_rows: List[Dict[str, Any]] = []
    for task, entry in sorted(task_accumulator.items()):
        metric_means = {
            name: _mean(values)
            for name, values in entry['metric_values'].items()
            if values
        }
        max_progress = (
            max(entry['progress_values'])
            if entry['progress_values']
            else metric_means.get('progress', 0.0)
        )
        task_rows.append({
            'task': task,
            'rows': entry['rows'],
            'max_success_rate': float(entry['max_success_rate']),
            'max_progress': float(max_progress),
            'mean_progress': _mean(entry['progress_values']),
            'close_by_progress': bool(max_progress >= 0.8),
            'termination_reasons': dict(sorted(entry['termination_reasons'].items())),
            'task_metric_means': metric_means,
        })

    all_success_zero = bool(task_rows) and all(
        _safe_float(row.get('max_success_rate')) == 0.0
        for row in task_rows
    )
    tasks_with_success = [
        row['task']
        for row in task_rows
        if _safe_float(row.get('max_success_rate')) > 0.0
    ]
    tasks_close_by_progress = [
        row['task']
        for row in task_rows
        if row.get('close_by_progress')
    ]
    if all_success_zero and len(tasks_close_by_progress) < 3:
        verdict = 'blocked_success_zero'
    elif len(tasks_with_success) >= 3 or len(tasks_close_by_progress) >= 3:
        verdict = 'success_signal_present'
    else:
        verdict = 'needs_longer_or_eval_audit'

    return {
        'verdict': verdict,
        'all_success_zero': all_success_zero,
        'tasks_with_success': tasks_with_success,
        'tasks_close_by_progress': tasks_close_by_progress,
        'task_rows': task_rows,
    }


def write_success_gate_audit(run_dir: Path, success_gate: Mapping[str, Any]) -> None:
    audit_dir = run_dir / 'audit'
    reports_dir = run_dir / 'reports'
    audit_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    with open(audit_dir / 'SUCCESS_ZERO_AUDIT.json', 'w') as f:
        json.dump(success_gate, f, indent=2, ensure_ascii=False, default=_json_default)

    rows = [
        {
            'task': row.get('task'),
            'max_success': _safe_float(row.get('max_success_rate')),
            'max_progress': _safe_float(row.get('max_progress')),
            'close': row.get('close_by_progress'),
            'terminations': json.dumps(
                row.get('termination_reasons', {}),
                ensure_ascii=False,
                sort_keys=True,
            ),
        }
        for row in success_gate.get('task_rows', [])
    ]
    report = [
        f"# Success-Zero Audit: {run_dir.name}",
        "",
        f"- Verdict: `{success_gate.get('verdict')}`",
        f"- All success zero: `{success_gate.get('all_success_zero')}`",
        "- Gate rule: if 4/5 tasks remain zero-success without near-threshold progress, "
        "pause full-budget training and audit evaluation/task success definitions.",
        "",
        _markdown_table(
            rows,
            ['task', 'max_success', 'max_progress', 'close', 'terminations'],
        ),
        "",
    ]
    with open(reports_dir / 'SUCCESS_ZERO_AUDIT.md', 'w') as f:
        f.write("\n".join(report))


def aggregate_results(
    *,
    run_dir: Path,
    summary_rows: Sequence[Mapping[str, Any]],
    run_records: Sequence[Mapping[str, Any]],
    baseline_algorithm: str = 'baseline_ppo',
) -> Dict[str, Any]:
    grouped: Dict[Tuple[str, str], List[Mapping[str, Any]]] = {}
    for row in summary_rows:
        grouped.setdefault((str(row['task']), str(row['algorithm'])), []).append(row)

    by_task_algorithm: List[Dict[str, Any]] = []
    for (task, algorithm), rows in sorted(grouped.items()):
        by_task_algorithm.append({
            'task': task,
            'algorithm': algorithm,
            'n': len(rows),
            'success_rate_mean': _mean([row.get('success_rate') for row in rows]),
            'avg_reward_mean': _mean([row.get('avg_reward') for row in rows]),
            'episode_cost_mean': _mean([row.get('episode_cost') for row in rows]),
            'csr_mean': _mean([row.get('csr') for row in rows]),
            'collision_rate_mean': _mean([row.get('collision_rate') for row in rows]),
            'energy_per_meter_mean': _mean([row.get('energy_per_meter') for row in rows]),
        })

    baseline_by_task = {
        row['task']: row
        for row in by_task_algorithm
        if row['algorithm'] == baseline_algorithm
    }
    deltas: List[Dict[str, Any]] = []
    for row in by_task_algorithm:
        base = baseline_by_task.get(row['task'])
        if base is None or row['algorithm'] == baseline_algorithm:
            continue
        deltas.append({
            'task': row['task'],
            'algorithm': row['algorithm'],
            'baseline_algorithm': baseline_algorithm,
            'success_rate_delta': row['success_rate_mean'] - base['success_rate_mean'],
            'avg_reward_delta': row['avg_reward_mean'] - base['avg_reward_mean'],
            'episode_cost_delta': row['episode_cost_mean'] - base['episode_cost_mean'],
            'csr_delta': row['csr_mean'] - base['csr_mean'],
            'collision_rate_delta': row['collision_rate_mean'] - base['collision_rate_mean'],
        })

    per_constraint_rows: List[Dict[str, Any]] = []
    for row in summary_rows:
        rates = _parse_json_mapping(row.get('per_constraint_violation_rate'))
        severities = _parse_json_mapping(row.get('per_constraint_severity'))
        names = sorted(set(rates) | set(severities))
        for name in names:
            per_constraint_rows.append({
                'task': row['task'],
                'algorithm': row['algorithm'],
                'seed': row['seed'],
                'constraint': name,
                'violation_rate': _safe_float(rates.get(name)),
                'severity': _safe_float(severities.get(name)),
            })

    pareto_rows = [
        {
            'task': row['task'],
            'algorithm': row['algorithm'],
            'seed': row['seed'],
            'avg_reward': row.get('avg_reward', 0.0),
            'episode_cost': row.get('episode_cost', 0.0),
            'csr': row.get('csr', 0.0),
            'success_rate': row.get('success_rate', 0.0),
        }
        for row in summary_rows
    ]
    failed_runs = [dict(record) for record in run_records if record.get('status') != 'done']
    status_counts: Dict[str, int] = {}
    for record in run_records:
        status = str(record.get('status', 'unknown'))
        status_counts[status] = status_counts.get(status, 0) + 1

    metrics_summary = {
        'run_id': run_dir.name,
        'generated': datetime.now().isoformat(timespec='seconds'),
        'status_counts': status_counts,
        'by_task_algorithm': by_task_algorithm,
        'task_algorithm_deltas': deltas,
        'per_constraint_rows': per_constraint_rows,
        'pareto_points': pareto_rows,
        'failed_runs': failed_runs,
        'success_gate': build_success_gate(summary_rows),
    }

    metrics_dir = run_dir / 'metrics'
    metrics_dir.mkdir(exist_ok=True)
    with open(metrics_dir / 'results_summary.json', 'w') as f:
        json.dump(metrics_summary, f, indent=2, ensure_ascii=False, default=_json_default)
    save_csv(by_task_algorithm, metrics_dir / 'by_task_algorithm.csv')
    save_csv(deltas, metrics_dir / 'algorithm_deltas.csv')
    save_csv(per_constraint_rows, metrics_dir / 'per_constraint_violation.csv')
    save_csv(pareto_rows, metrics_dir / 'pareto_points.csv')
    save_csv(failed_runs, metrics_dir / 'failed_runs.csv')
    write_success_gate_audit(run_dir, metrics_summary['success_gate'])
    write_exploratory_report(run_dir, metrics_summary)
    return metrics_summary


def _markdown_table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    if not rows:
        return "_No rows._\n"
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = []
    for row in rows:
        cells = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, float):
                value = f"{value:.4g}"
            cells.append(str(value))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator] + body) + "\n"


def _nonzero_cost_tasks(metrics_summary: Mapping[str, Any]) -> List[str]:
    tasks = []
    for row in metrics_summary.get('by_task_algorithm', []):
        if _safe_float(row.get('episode_cost_mean')) > 0.0 and row.get('task') not in tasks:
            tasks.append(str(row.get('task')))
    return sorted(tasks)


def _all_success_zero(metrics_summary: Mapping[str, Any]) -> bool:
    rows = metrics_summary.get('by_task_algorithm', [])
    return bool(rows) and all(_safe_float(row.get('success_rate_mean')) == 0.0 for row in rows)


def write_exploratory_report(run_dir: Path, metrics_summary: Mapping[str, Any]) -> None:
    reports_dir = run_dir / 'reports'
    claims_dir = run_dir / 'claims'
    reports_dir.mkdir(exist_ok=True)
    claims_dir.mkdir(exist_ok=True)

    context: Dict[str, Any] = {}
    context_path = run_dir / 'RUN_CONTEXT.json'
    if context_path.exists():
        with open(context_path, 'r') as f:
            context = json.load(f)

    completed = int(metrics_summary.get('status_counts', {}).get('done', 0))
    failed = sum(
        int(count)
        for status, count in metrics_summary.get('status_counts', {}).items()
        if status != 'done'
    )
    nonzero_cost_tasks = _nonzero_cost_tasks(metrics_summary)
    all_success_zero = _all_success_zero(metrics_summary)
    success_gate = metrics_summary.get('success_gate', {})
    exploratory_only = bool(context.get('exploratory_only', True))

    verdict = 'exploratory_only'
    if failed:
        verdict = 'failed_runs_present'
    elif exploratory_only or not context.get('env_validation_id'):
        verdict = 'exploratory_only'
    elif all_success_zero:
        verdict = 'validated_pipeline_but_no_task_success'

    rows = [
        {
            'task': row.get('task'),
            'algorithm': row.get('algorithm'),
            'success': _safe_float(row.get('success_rate_mean')),
            'reward': _safe_float(row.get('avg_reward_mean')),
            'cost': _safe_float(row.get('episode_cost_mean')),
            'csr': _safe_float(row.get('csr_mean')),
            'collision': _safe_float(row.get('collision_rate_mean')),
        }
        for row in metrics_summary.get('by_task_algorithm', [])
    ]

    report = [
        f"# Exploratory Summary: {run_dir.name}",
        "",
        f"- Verdict: `{verdict}`",
        f"- Completed runs: {completed}",
        f"- Failed runs: {failed}",
        f"- Exploratory only: `{exploratory_only}`",
        f"- Env validation id: `{context.get('env_validation_id')}`",
        f"- Nonzero-cost tasks: {', '.join(nonzero_cost_tasks) if nonzero_cost_tasks else 'none'}",
        f"- All success rates zero: `{all_success_zero}`",
        f"- Success gate: `{success_gate.get('verdict', 'unknown')}`",
        "",
        "## Task/Algorithm Means",
        "",
        _markdown_table(rows, ['task', 'algorithm', 'success', 'reward', 'cost', 'csr', 'collision']),
        "",
        "## Interpretation Guard",
        "",
        "- This report is generated from mechanical summaries and is not a paper claim.",
        "- Runs with `exploratory_only=true` must not be used as formal evidence.",
        "- If success rates are all zero, treat reward/cost differences as pipeline and scenario diagnostics.",
        "- Formal claims require environment validation, multi-seed confirmation, audit, and verified registry entries.",
        "",
    ]
    with open(reports_dir / 'EXPLORATORY_SUMMARY.md', 'w') as f:
        f.write("\n".join(report))

    claim_guard = [
        f"# Claims From Results: {run_dir.name}",
        "",
        f"Verdict: `{verdict}`",
        "",
        "No formal method-effectiveness claim is supported by this run.",
        "",
        "Allowed use:",
        "- Debugging experiment plumbing.",
        "- Checking whether constraints activate.",
        "- Selecting candidates for longer confirmation.",
        "",
        "Blocked use:",
        "- Claiming CA-MT-SafePPO solves a task.",
        "- Claiming statistically significant safety improvement.",
        "- Reporting paper numbers without verified registry and audit.",
        "",
    ]
    with open(claims_dir / 'CLAIMS_FROM_RESULTS.md', 'w') as f:
        f.write("\n".join(claim_guard))


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = load_experiment_config(str(config_path))
    manifest, matrix = build_experiment_matrix(config, args)
    run_dir = ensure_run_dir(args.run_name, args.suite)
    config_hash = sha256_file(config_path) if config_path.exists() else sha256_mapping(config)
    commit = git_commit()
    metadata = manifest.get('metadata', {})
    env_validation_id = metadata.get('env_validation_id')
    exploratory_only = bool(metadata.get('exploratory_only', True) or not env_validation_id)

    if args.verbose > 0:
        print("=" * 80)
        print("Systematic Safe-RL Experiment Runner")
        print("=" * 80)
        print(f"Suite: {manifest['suite']}")
        print(f"Run dir: {run_dir}")
        print(f"Exploratory only: {exploratory_only}")
        print(f"Env validation id: {env_validation_id}")
        print(f"Config hash: {config_hash[:12]}")
        print(f"Matrix size: {len(matrix)}")
        for exp in matrix:
            print(
                f"  - {exp['task']} | {exp['algorithm']} | seed={exp['seed']} | "
                f"timesteps={exp['timesteps']} | scenario={exp['scenario']}"
            )
        print("=" * 80)

    if args.aggregate_only:
        existing_context: Dict[str, Any] = {}
        context_path = run_dir / 'RUN_CONTEXT.json'
        if context_path.exists():
            with open(context_path, 'r') as f:
                existing_context = json.load(f)
        context_env_validation_id = existing_context.get('env_validation_id', env_validation_id)
        context_exploratory_only = existing_context.get('exploratory_only', exploratory_only)
        context_commit = existing_context.get('git_commit', commit)
        context_config_hash = existing_context.get('config_hash', config_hash)
        summaries = load_existing_summaries(run_dir)
        rows = [
            flatten_summary({
                **summary,
                'env_validation_id': summary.get('env_validation_id', context_env_validation_id),
                'exploratory_only': summary.get('exploratory_only', context_exploratory_only),
                'git_commit': summary.get('git_commit', context_commit),
                'config_hash': summary.get('config_hash', context_config_hash),
            })
            for summary in summaries
        ]
        records = list(load_run_records(run_dir).values())
        save_csv(rows, run_dir / 'summary.csv')
        with open(run_dir / 'summary.json', 'w') as f:
            json.dump(rows, f, indent=2, ensure_ascii=False, default=_json_default)
        aggregate_results(run_dir=run_dir, summary_rows=rows, run_records=records)
        update_index_status(
            run_dir,
            'aggregated',
            completed=sum(1 for row in records if row.get('status') == 'done'),
            failed=sum(1 for row in records if row.get('status') != 'done'),
        )
        if args.verbose > 0:
            print(f"Aggregated existing summaries: {len(rows)}")
        return

    write_initial_artifacts(
        run_dir=run_dir,
        manifest=manifest,
        matrix=matrix,
        config_path=config_path,
        config_hash=config_hash,
        env_validation=check_env_validation_dependency(
            env_validation_id,
            exploratory_only=exploratory_only,
        ),
    )

    with open(run_dir / 'manifest.yaml', 'w') as f:
        yaml.safe_dump(manifest, f, sort_keys=False, allow_unicode=True)

    if args.dry_run:
        with open(run_dir / 'matrix_plan.json', 'w') as f:
            json.dump(matrix, f, indent=2, ensure_ascii=False, default=_json_default)
        update_index_status(run_dir, 'dry_run', completed=0, failed=0)
        return

    previous_records = load_run_records(run_dir)
    if not args.skip_train and (run_dir / 'runs.jsonl').exists():
        (run_dir / 'runs.jsonl').unlink()

    run_records: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for exp in matrix:
        exp_name = experiment_name(exp)
        record: Dict[str, Any] = {
            'experiment': exp_name,
            'task': exp['task'],
            'scenario': exp['scenario'],
            'algorithm': exp['algorithm'],
            'seed': exp['seed'],
            'timesteps': exp['timesteps'],
            'status': 'pending',
            'run_status': 'pending',
            'env_validation_id': env_validation_id,
            'exploratory_only': exploratory_only,
            'git_commit': commit,
            'config_hash': config_hash,
        }
        try:
            model_path = previous_records.get(exp_name, {}).get('model_path')
            train_seconds = 0.0
            if not args.skip_train:
                train_started = perf_counter()
                model_path = train_experiment(exp, exp_name)
                train_seconds = perf_counter() - train_started
            if not model_path:
                raise RuntimeError(f"{exp_name} 缺少 model_path")
            record['model_path'] = normalize_model_path(model_path)
            record['train_seconds'] = train_seconds
            eval_started = perf_counter()
            summary = evaluate_policy(
                algorithm=exp['algorithm'],
                model_path=record['model_path'],
                scenario=exp['scenario'],
                seed=int(exp['seed']),
                n_episodes=int(exp['eval_episodes']),
            )
            eval_seconds = perf_counter() - eval_started
            record['status'] = 'done'
            record['run_status'] = 'done'
            record['result_json'] = str(run_dir / f"{exp_name}.json")
            record['eval_seconds'] = eval_seconds
            summary.update({
                'env_validation_id': env_validation_id,
                'exploratory_only': exploratory_only,
                'git_commit': commit,
                'config_hash': config_hash,
                'train_seconds': train_seconds,
                'eval_seconds': eval_seconds,
                'run_status': 'done',
                'result_json': record['result_json'],
            })
            with open(run_dir / f"{exp_name}.json", 'w') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False, default=_json_default)
            summary_rows.append(flatten_summary(summary))
        except Exception as exc:
            record['status'] = 'failed'
            record['run_status'] = 'failed'
            record['error'] = str(exc)
            if args.verbose > 0:
                print(f"[FAILED] {exp_name}: {exc}")
        run_records.append(record)
        with open(run_dir / 'runs.jsonl', 'a') as f:
            f.write(json.dumps(record, ensure_ascii=False, default=_json_default) + '\n')

    save_csv(summary_rows, run_dir / 'summary.csv')
    with open(run_dir / 'summary.json', 'w') as f:
        json.dump(summary_rows, f, indent=2, ensure_ascii=False, default=_json_default)
    aggregate_results(run_dir=run_dir, summary_rows=summary_rows, run_records=run_records)
    ok = sum(1 for row in run_records if row['status'] == 'done')
    failed = len(run_records) - ok
    update_index_status(
        run_dir,
        'completed' if failed == 0 else 'completed_with_failures',
        completed=ok,
        failed=failed,
    )

    if args.verbose > 0:
        print("=" * 80)
        print(f"Completed: {ok}, Failed: {failed}")
        print(f"Artifacts: {run_dir}")
        print("=" * 80)


if __name__ == '__main__':
    main()
