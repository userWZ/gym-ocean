#!/usr/bin/env python3
"""CA-MT-SafePPO training entry point for Gym-Ocean."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Type

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_ROOT = Path(__file__).parent / 'output'

from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from algorithms.safe_rl.algorithms import CAMTSafePPO
from algorithms.safe_rl.algorithms.callbacks import (
    ConstraintViolationCallback,
    LagrangianCallback,
    SafeRLLogger,
)
from gym_ocean.config import Config
from gym_ocean.envs import (
    DepthTrackingEnv,
    DockingEnv,
    HoverEnv,
    PathFollowingEnv,
    TerrainFollowingEnv,
)
from gym_ocean.envs.wrappers.safe_rl_wrapper import SafeRLWrapper


TASK_ENV_CLASSES: Dict[str, Type] = {
    'terrain_following': TerrainFollowingEnv,
    'path_following': PathFollowingEnv,
    'hover': HoverEnv,
    'docking': DockingEnv,
    'depth_tracking': DepthTrackingEnv,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train CA-MT-SafePPO on Gym-Ocean CMDP scenarios',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--scenario', '-s',
        default='terrain_following/safe_rl/stage4_obstacles',
        help='Gym-Ocean YAML scenario path',
    )
    parser.add_argument(
        '--algo',
        choices=['ca-mt-safe-ppo'],
        default='ca-mt-safe-ppo',
        help='Safe-RL algorithm entry point',
    )
    parser.add_argument('--timesteps', '-t', type=int, default=500_000)
    parser.add_argument('--n-envs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cost-limit', type=float, default=None)
    parser.add_argument('--lagrangian-lr', type=float, default=None)
    parser.add_argument('--lagrangian-init', type=float, default=None)
    parser.add_argument('--lagrangian-max', type=float, default=None)
    parser.add_argument('--pid-kp', type=float, default=None)
    parser.add_argument('--pid-ki', type=float, default=None)
    parser.add_argument('--pid-kd', type=float, default=None)
    parser.add_argument(
        '--constraint-mode',
        choices=['vector', 'scalar'],
        default='vector',
        help='Use vector per-constraint costs or collapse to a scalar total-cost ablation',
    )
    parser.add_argument('--no-pid-update', dest='pid_update', action='store_false')
    parser.set_defaults(pid_update=True)
    parser.add_argument('--no-subprocess', action='store_true')
    parser.add_argument('--no-vec-normalize', action='store_true')
    parser.add_argument('--progress-bar', action='store_true')
    parser.add_argument('--output-dir', '-o', default=str(OUTPUT_ROOT))
    parser.add_argument('--exp-name', default=None)
    parser.add_argument('--pretrained', default=None, help='Path to a CA-MT-SafePPO checkpoint')
    parser.add_argument('--verbose', '-v', type=int, default=1)
    parser.add_argument('--tensorboard', action='store_true', default=True)
    parser.add_argument('--no-tensorboard', dest='tensorboard', action='store_false')
    return parser.parse_args()


def load_algorithm_config() -> Dict[str, Any]:
    config_path = Path(__file__).parent / 'configs' / 'lagrangian_ppo.yaml'
    if config_path.exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f) or {}
    return {}


def resolve_env_class(config: Config) -> Type:
    if config.task not in TASK_ENV_CLASSES:
        supported = ', '.join(sorted(TASK_ENV_CLASSES))
        raise ValueError(f"Unsupported Safe-RL task '{config.task}'. Supported: {supported}")
    return TASK_ENV_CLASSES[config.task]


def constraint_metadata(
    config: Config,
    fallback_limit: float,
    *,
    constraint_mode: str = 'vector',
) -> Dict[str, Dict[str, float]]:
    if constraint_mode == 'scalar':
        return {
            'names': ['total_cost'],
            'limits': {'total_cost': fallback_limit},
            'priorities': {'total_cost': 1.0},
            'weights': {'total_cost': 1.0},
        }
    constraints = config.constraints
    names = list(constraints.enabled)
    return {
        'names': names,
        'limits': {name: constraints.limit(name) for name in names},
        'priorities': {name: constraints.priority(name) for name in names},
        'weights': {name: constraints.weight(name) for name in names},
    }


def make_safe_env(
    scenario: str,
    *,
    cost_limit: float,
    seed: int,
    rank: int,
    log_dir: Optional[str] = None,
):
    def _init():
        config = Config.from_yaml(scenario)
        env_cls = resolve_env_class(config)
        env = env_cls(env_config=config)
        env = SafeRLWrapper(env, cost_limit=cost_limit, auto_detect_limits=True)
        monitor_path = None
        if log_dir is not None:
            monitor_path = os.path.join(log_dir, f'monitor_{rank}')
        env = Monitor(env, filename=monitor_path)
        env.reset(seed=seed + rank)
        return env

    return _init


def create_vec_env(
    scenario: str,
    *,
    n_envs: int,
    cost_limit: float,
    seed: int,
    use_subprocess: bool,
    normalize_obs: bool,
    normalize_reward: bool,
    log_dir: Optional[str],
):
    env_fns = [
        make_safe_env(scenario, cost_limit=cost_limit, seed=seed, rank=i, log_dir=log_dir)
        for i in range(n_envs)
    ]
    vec_env = SubprocVecEnv(env_fns) if use_subprocess and n_envs > 1 else DummyVecEnv(env_fns)
    if normalize_obs or normalize_reward:
        vec_env = VecNormalize(
            vec_env,
            norm_obs=normalize_obs,
            norm_reward=normalize_reward,
            clip_obs=10.0,
        )
    return vec_env


def train_single_scenario(
    *,
    scenario: str,
    total_timesteps: int,
    n_envs: int,
    seed: int,
    output_dir: str,
    exp_name: Optional[str],
    pretrained_path: Optional[str],
    cost_limit: Optional[float],
    lagrangian_lr: Optional[float],
    lagrangian_init: Optional[float],
    lagrangian_max: Optional[float],
    pid_kp: Optional[float],
    pid_ki: Optional[float],
    pid_kd: Optional[float],
    pid_update: bool = True,
    constraint_mode: str = 'vector',
    lagrangian_update_mode: str = 'pid',
    use_subprocess: bool = True,
    use_vec_normalize: bool = True,
    progress_bar: bool = False,
    verbose: int = 1,
    tensorboard: bool = True,
) -> str:
    np.random.seed(seed)

    env_config = Config.from_yaml(scenario)
    cost_limit = float(cost_limit if cost_limit is not None else 25.0)
    meta = constraint_metadata(env_config, fallback_limit=cost_limit, constraint_mode=constraint_mode)
    algo_config = load_algorithm_config()
    lagrangian_cfg = algo_config.get('lagrangian', {})
    ppo_cfg = algo_config.get('ppo', {})
    training_cfg = algo_config.get('training', {})
    logging_cfg = algo_config.get('logging', {})

    cost_limit = float(cost_limit if cost_limit is not None else lagrangian_cfg.get('cost_limit', 25.0))
    lagrangian_lr = float(
        lagrangian_lr if lagrangian_lr is not None else lagrangian_cfg.get('learning_rate', 0.01))
    lagrangian_init = float(
        lagrangian_init if lagrangian_init is not None else lagrangian_cfg.get('init_value', 0.1))
    lagrangian_max = float(
        lagrangian_max if lagrangian_max is not None else lagrangian_cfg.get('max_value', 5.0))
    pid_kp = float(pid_kp if pid_kp is not None else lagrangian_cfg.get('pid_kp', 1.0))
    pid_ki = float(pid_ki if pid_ki is not None else lagrangian_cfg.get('pid_ki', 0.1))
    pid_kd = float(pid_kd if pid_kd is not None else lagrangian_cfg.get('pid_kd', 0.0))

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    scenario_name = scenario.replace('/', '_')
    exp_name = exp_name or f"ca_mt_safe_ppo_{scenario_name}_{timestamp}"
    exp_dir = os.path.join(output_dir, exp_name)
    log_dir = os.path.join(exp_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    tensorboard_log = log_dir if tensorboard else None

    if verbose > 0:
        print("\n" + "=" * 72)
        print("CA-MT-SafePPO Training")
        print("=" * 72)
        print(f"Task: {env_config.task}")
        print(f"Scenario: {scenario}")
        print(f"Constraints: {', '.join(meta['names'])}")
        print(f"Cost limit: {cost_limit}")
        print(f"Timesteps: {total_timesteps:,}")
        print(f"Output: {exp_dir}")
        print("=" * 72 + "\n")

    env = create_vec_env(
        scenario,
        n_envs=n_envs,
        cost_limit=cost_limit,
        seed=seed,
        use_subprocess=use_subprocess,
        normalize_obs=use_vec_normalize and bool(training_cfg.get('normalize_obs', True)),
        normalize_reward=use_vec_normalize and bool(training_cfg.get('normalize_reward', False)),
        log_dir=log_dir,
    )

    model_kwargs = dict(
        env=env,
        constraint_names=meta['names'],
        constraint_limits=meta['limits'],
        constraint_priorities=meta['priorities'],
        cost_limit=cost_limit,
        lagrangian_lr=lagrangian_lr,
        lagrangian_init=lagrangian_init,
        lagrangian_max=lagrangian_max,
        lagrangian_update_mode=lagrangian_update_mode,
        pid_update=pid_update,
        pid_kp=pid_kp,
        pid_ki=pid_ki,
        pid_kd=pid_kd,
        learning_rate=float(ppo_cfg.get('learning_rate', 3e-4)),
        n_steps=int(ppo_cfg.get('n_steps', 2048)),
        batch_size=int(ppo_cfg.get('batch_size', 64)),
        n_epochs=int(ppo_cfg.get('n_epochs', 10)),
        gamma=float(ppo_cfg.get('gamma', 0.99)),
        gae_lambda=float(ppo_cfg.get('gae_lambda', 0.95)),
        clip_range=float(ppo_cfg.get('clip_range', 0.2)),
        ent_coef=float(ppo_cfg.get('ent_coef', 0.01)),
        vf_coef=float(ppo_cfg.get('vf_coef', 0.5)),
        max_grad_norm=float(ppo_cfg.get('max_grad_norm', 0.5)),
        tensorboard_log=tensorboard_log,
        verbose=verbose,
        seed=seed,
    )

    if pretrained_path:
        model = CAMTSafePPO.load(pretrained_path, **model_kwargs)
    else:
        model = CAMTSafePPO('MlpPolicy', **model_kwargs)

    callbacks = [
        LagrangianCallback(cost_window=1000, verbose=verbose),
        SafeRLLogger(log_freq=int(logging_cfg.get('log_freq', 1000)), log_dir=exp_dir, verbose=verbose),
        ConstraintViolationCallback(
            violation_threshold=0.3,
            window_size=1000,
            stop_on_violation=False,
            verbose=verbose,
        ),
        CheckpointCallback(
            save_freq=max(total_timesteps // 10, 10000),
            save_path=os.path.join(exp_dir, 'checkpoints'),
            name_prefix='ca_mt_safe_ppo',
        ),
    ]

    model.learn(
        total_timesteps=total_timesteps,
        callback=CallbackList(callbacks),
        progress_bar=progress_bar,
    )

    model_path = os.path.join(exp_dir, 'final_model')
    model.save(model_path)
    if isinstance(env, VecNormalize):
        env.save(os.path.join(exp_dir, 'vec_normalize.pkl'))

    run_config = {
        'algorithm': 'CA-MT-SafePPO',
        'task': env_config.task,
        'scenario': scenario,
        'seed': seed,
        'total_timesteps': total_timesteps,
        'n_envs': n_envs,
        'cost_limit': cost_limit,
        'lagrangian_lr': lagrangian_lr,
        'lagrangian_init': lagrangian_init,
        'lagrangian_max': lagrangian_max,
        'constraint_names': meta['names'],
        'constraint_limits': meta['limits'],
        'constraint_priorities': meta['priorities'],
        'constraint_weights': meta['weights'],
        'constraint_mode': constraint_mode,
        'pid_update': pid_update,
        'lagrangian_update_mode': lagrangian_update_mode,
        'final_stats': model.get_safe_rl_stats(),
    }
    with open(os.path.join(exp_dir, 'config.yaml'), 'w') as f:
        yaml.safe_dump(run_config, f, sort_keys=False, allow_unicode=True)

    if verbose > 0:
        print("\n" + "=" * 72)
        print("Training completed")
        print(f"Final stats: {model.get_safe_rl_stats()}")
        print(f"Model saved to: {model_path}")
        print("=" * 72 + "\n")

    env.close()
    return model_path


def main() -> None:
    args = parse_args()
    train_single_scenario(
        scenario=args.scenario,
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        seed=args.seed,
        output_dir=args.output_dir,
        exp_name=args.exp_name,
        pretrained_path=args.pretrained,
        cost_limit=args.cost_limit,
        lagrangian_lr=args.lagrangian_lr,
        lagrangian_init=args.lagrangian_init,
        lagrangian_max=args.lagrangian_max,
        pid_kp=args.pid_kp,
        pid_ki=args.pid_ki,
        pid_kd=args.pid_kd,
        pid_update=args.pid_update,
        constraint_mode=args.constraint_mode,
        lagrangian_update_mode='pid' if args.pid_update else 'batch',
        use_subprocess=not args.no_subprocess,
        use_vec_normalize=not args.no_vec_normalize,
        progress_bar=args.progress_bar,
        verbose=args.verbose,
        tensorboard=args.tensorboard,
    )


if __name__ == '__main__':
    main()
