#!/usr/bin/env python3
"""
Safe RL 训练脚本 (Wrapper 模式)。

设计原则：
- 使用 SafeRLWrapper 将 Safe RL 与任务解耦
- 任务环境 (TerrainFollowingEnv) 只关注任务完成
- SafeRLWrapper 负责计算约束成本
- 地形跟踪任务默认使用 terrain clearance / gradient / closing-rate cost

支持：
- 单场景 TDC-LPPO 训练
- CACRL 双维度课程训练
- 从普通 PPO actor warm-start
- 详细的 Safe RL 指标记录

使用示例:
    # 单阶段 TDC-LPPO
    python3 algorithms/safe_rl/train.py \
        --scenario terrain_following/safe_rl/stage4_complex \
        --total-timesteps 800000
    
    # 从普通 PPO actor warm-start
    python3 algorithms/safe_rl/train.py \
        --scenario terrain_following/safe_rl/stage4_complex \
        --pretrained algorithms/baseline/output/best_model.zip \
        --total-timesteps 800000
    
    # CACRL 课程训练
    python3 algorithms/safe_rl/train.py \
        --curriculum cacrl \
        --total-timesteps 3100000

Author: Wang Zihao
Date: 2026-01-12
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_ROOT = Path(__file__).parent / 'output'

from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

from algorithms.safe_rl.algorithms import TDCLPPO
from algorithms.safe_rl.curriculum import (
    CACRLManager,
    CACRLStage,
    DEFAULT_CACRL_STAGES,
    StageEvaluation,
)


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description='Safe RL Training for AUV Terrain Following (Wrapper Mode)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # 场景配置
    parser.add_argument(
        '--scenario', '-s',
        type=str,
        default='terrain_following/safe_rl/stage4_complex',
        help='场景配置路径（推荐使用地形动态安全课程场景）',
    )
    parser.add_argument(
        '--curriculum', '-c',
        type=str,
        choices=['none', 'cacrl', 'terrain', 'constraint'],
        default='none',
        help='课程学习模式',
    )
    
    # TDC-LPPO 参数
    parser.add_argument(
        '--cost-limit', '-cl',
        type=float,
        default=None,
        help='约束限制（覆盖配置）',
    )
    parser.add_argument(
        '--lagrangian-lr',
        type=float,
        default=None,
        help='拉格朗日乘数学习率',
    )
    parser.add_argument(
        '--lambda-max',
        type=float,
        default=None,
        help='拉格朗日乘数上限',
    )
    
    # 训练参数
    parser.add_argument(
        '--timesteps', '--total-timesteps', '-t',
        dest='timesteps',
        type=int,
        default=500_000,
        help='总训练步数',
    )
    parser.add_argument(
        '--n-envs',
        type=int,
        default=8,
        help='并行环境数',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子',
    )
    
    # 输出配置
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default=str(OUTPUT_ROOT),
        help='输出目录',
    )
    parser.add_argument(
        '--exp-name',
        type=str,
        default=None,
        help='实验名称',
    )
    
    # 恢复训练
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='从检查点恢复训练',
    )
    parser.add_argument(
        '--pretrained',
        type=str,
        default=None,
        help='预训练模型路径（迁移学习）',
    )
    
    # 日志
    parser.add_argument(
        '--verbose', '-v',
        type=int,
        default=1,
        help='输出详细程度',
    )
    parser.add_argument(
        '--tensorboard',
        action='store_true',
        default=True,
        help='启用 TensorBoard',
    )
    
    return parser.parse_args()


def make_safe_env(
    scenario: str,
    constraint_config: Optional[Dict[str, Any]] = None,
    cost_limit: float = 25.0,
    seed: int = 0,
    rank: int = 0,
    log_dir: Optional[str] = None,
):
    """
    创建 Safe RL 环境 (使用 Wrapper 模式)。
    
    设计原则：
    - TerrainFollowingEnv 负责任务 (路径跟踪、高度保持)
    - SafeRLWrapper 负责约束 (碰撞避免、速度限制、姿态限制)
    - 物理约束（速度、姿态）从 AUV 配置自动读取
    - 环境配置中只包含约束参数，算法参数通过函数参数传入
    
    Args:
        scenario: 场景配置路径
        constraint_config: 约束配置字典（可选，会与 YAML 配置合并）
        cost_limit: 每回合最大成本（算法参数，不在环境配置中）
        seed: 随机种子
        rank: 环境索引
        log_dir: 日志目录（用于 Monitor）
    """
    def _init():
        from gym_ocean.config import Config
        from gym_ocean.envs.terrain_following import TerrainFollowingEnv
        from gym_ocean.envs.wrappers.safe_rl_wrapper import SafeRLWrapper, ConstraintConfig
        
        # 加载配置
        config = Config.from_yaml(scenario)
        
        # 创建任务环境
        env = TerrainFollowingEnv(env_config=config)
        
        # 从配置读取约束参数（环境配置，不是算法配置）
        constraints_cfg = config.extra.get('constraints', {}) if hasattr(config, 'extra') else {}
        
        # 创建约束配置
        if constraint_config is not None:
            cfg = ConstraintConfig(**constraint_config)
        else:
            # 从环境配置读取约束参数
            collision_cfg = constraints_cfg.get('collision', {})
            velocity_cfg = constraints_cfg.get('velocity', {})
            attitude_cfg = constraints_cfg.get('attitude', {})
            
            cfg = ConstraintConfig(
                # 碰撞约束
                safety_distance=collision_cfg.get('safety_distance', 5.0),
                critical_distance=collision_cfg.get('critical_distance', 2.0),
                collision_cost=collision_cfg.get('cost', 10.0),
                # 物理约束（设为 None，自动从 AUV 配置读取）
                max_linear_velocity=velocity_cfg.get('max_linear'),  # None = auto
                max_angular_velocity=velocity_cfg.get('max_angular'),  # None = auto
                max_roll=attitude_cfg.get('max_roll'),  # None = auto
                max_pitch=attitude_cfg.get('max_pitch'),  # None = auto
                # 约束权重
                weights=constraints_cfg.get('weights', {
                    'collision': 1.0,
                    'velocity': 0.3,
                    'attitude': 0.3,
                }),
                # 启用的约束
                enabled_constraints=constraints_cfg.get('enabled', [
                    'collision', 'velocity', 'attitude'
                ]),
            )
        
        # 包装为 Safe RL 环境（cost_limit 作为算法参数传入）
        env = SafeRLWrapper(env, cost_limit=cost_limit, constraint_config=cfg, auto_detect_limits=True)
        
        # 使用 Monitor wrapper 记录 episode 信息
        monitor_path = None
        if log_dir is not None:
            monitor_path = os.path.join(log_dir, f'monitor_{rank}')
        env = Monitor(env, filename=monitor_path)
        
        env.reset(seed=seed + rank)
        return env
    
    return _init


def create_vec_env(
    scenario: str,
    n_envs: int = 8,
    constraint_config: Optional[Dict[str, Any]] = None,
    cost_limit: float = 25.0,
    seed: int = 0,
    use_subprocess: bool = True,
    log_dir: Optional[str] = None,
) -> VecNormalize:
    """创建向量化环境。"""
    env_fns = [
        make_safe_env(scenario, constraint_config, cost_limit, seed, rank=i, log_dir=log_dir)
        for i in range(n_envs)
    ]
    
    if use_subprocess and n_envs > 1:
        vec_env = SubprocVecEnv(env_fns)
    else:
        vec_env = DummyVecEnv(env_fns)
    
    # 应用归一化
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=False,  # Safe RL 不归一化奖励
        clip_obs=10.0,
    )
    
    return vec_env


def train_single_scenario(
    scenario: str,
    cost_limit: float = 25.0,
    lagrangian_lr: float = 0.01,
    lagrangian_max: float = 5.0,
    total_timesteps: int = 500_000,
    n_envs: int = 8,
    seed: int = 42,
    output_dir: str = str(OUTPUT_ROOT),
    exp_name: Optional[str] = None,
    pretrained_path: Optional[str] = None,
    verbose: int = 1,
    tensorboard: bool = True,
) -> str:
    """
    训练单个场景。
    
    Args:
        scenario: 场景配置路径
        cost_limit: 约束限制
        lagrangian_lr: 拉格朗日学习率
        lagrangian_max: 拉格朗日乘数上限
        total_timesteps: 训练步数
        n_envs: 并行环境数
        seed: 随机种子
        output_dir: 输出目录
        exp_name: 实验名称
        pretrained_path: 预训练模型路径
        verbose: 输出详细程度
        tensorboard: 是否使用 TensorBoard
    
    Returns:
        模型保存路径
    """
    # 设置随机种子
    np.random.seed(seed)
    
    # 创建输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    scenario_name = scenario.replace('/', '_')
    exp_name = exp_name or f"{scenario_name}_{timestamp}"
    exp_dir = os.path.join(output_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    
    # 日志目录
    log_dir = os.path.join(exp_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    tensorboard_log = log_dir if tensorboard else None
    
    if verbose > 0:
        print(f"\n{'='*60}")
        print(f"Safe RL Training (Wrapper Mode)")
        print(f"{'='*60}")
        print(f"Scenario: {scenario}")
        print(f"Cost limit: {cost_limit}")
        print(f"Lagrangian LR: {lagrangian_lr}")
        print(f"Lagrangian Max: {lagrangian_max}")
        print(f"Total timesteps: {total_timesteps:,}")
        print(f"Output: {exp_dir}")
        print(f"{'='*60}\n")
    
    # 创建环境
    env = create_vec_env(scenario, n_envs=n_envs, cost_limit=cost_limit, seed=seed, log_dir=log_dir)
    
    # 创建模型；pretrained 只作为普通 PPO actor warm-start，不等同于恢复训练。
    model = TDCLPPO(
        'MlpPolicy',
        env,
        cost_limit=cost_limit,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        cost_gamma=0.99,
        cost_gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        cost_vf_coef=0.5,
        max_grad_norm=0.5,
        lambda_init=0.0,
        lambda_max=lagrangian_max,
        pid_kp=lagrangian_lr,
        pid_ki=max(lagrangian_lr * 0.1, 1e-6),
        pid_kd=max(lagrangian_lr * 0.2, 1e-6),
        tensorboard_log=tensorboard_log,
        policy_kwargs={'net_arch': [256, 256]},
        verbose=verbose,
        seed=seed,
    )
    if pretrained_path is not None and os.path.exists(pretrained_path):
        if verbose > 0:
            print(f"Warm-start from pretrained PPO actor: {pretrained_path}")
        model.warm_start_from_sb3(pretrained_path)
    
    # 训练
    model.learn(
        total_timesteps=total_timesteps,
        progress_bar=True,
    )
    
    # 保存最终模型
    model_path = os.path.join(exp_dir, 'final_model')
    model.save(model_path)
    
    # 保存归一化参数
    env.save(os.path.join(exp_dir, 'vec_normalize.pkl'))
    
    # 保存训练配置
    config = {
        'algorithm': 'TDC-LPPO',
        'scenario': scenario,
        'cost_limit': cost_limit,
        'pid_kp': lagrangian_lr,
        'pid_ki': max(lagrangian_lr * 0.1, 1e-6),
        'pid_kd': max(lagrangian_lr * 0.2, 1e-6),
        'lagrangian_max': lagrangian_max,
        'total_timesteps': total_timesteps,
        'n_envs': n_envs,
        'seed': seed,
        'final_lagrangian': float(model.lagrangian_multiplier),
        'final_avg_cost': float(model.last_stats.get('episode_cost', 0.0)),
        'last_stats': model.last_stats,
    }
    with open(os.path.join(exp_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    if verbose > 0:
        print(f"\n{'='*60}")
        print(f"Training completed!")
        print(f"Final Lagrangian multiplier: {model.lagrangian_multiplier:.4f}")
        print(f"Final average cost: {model.last_stats.get('episode_cost', 0.0):.4f}")
        print(f"Model saved to: {model_path}")
        print(f"{'='*60}\n")
    
    env.close()
    return model_path


def train_cacrl(
    stages: Optional[list] = None,
    total_timesteps: int = 2_500_000,
    n_envs: int = 8,
    seed: int = 42,
    output_dir: str = str(OUTPUT_ROOT),
    exp_name: Optional[str] = None,
    verbose: int = 1,
    tensorboard: bool = True,
    max_attempts_per_stage: int = 3,
) -> str:
    """
    CACRL 双维度课程训练。
    
    Args:
        stages: 课程阶段列表（默认使用 DEFAULT_CACRL_STAGES）
        total_timesteps: 总训练步数
        n_envs: 并行环境数
        seed: 随机种子
        output_dir: 输出目录
        exp_name: 实验名称
        verbose: 输出详细程度
        tensorboard: 是否使用 TensorBoard
    
    Returns:
        最终模型保存路径
    """
    # 创建课程管理器
    manager = CACRLManager(
        stages=stages or DEFAULT_CACRL_STAGES,
        verbose=verbose,
    )
    
    # 创建输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_name = exp_name or f"cacrl_{timestamp}"
    exp_dir = os.path.join(output_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    
    if verbose > 0:
        print(f"\n{'='*60}")
        print(f"CACRL Curriculum Training")
        print(f"{'='*60}")
        print(f"Total stages: {manager.total_stages}")
        print(f"Total timesteps budget: {total_timesteps:,}")
        print(f"Output: {exp_dir}")
        print(f"{'='*60}\n")
    
    last_model_path = None
    stage_attempts: Dict[int, int] = {}
    
    while not manager.is_completed:
        config = manager.get_current_config()
        stage_id = config['stage_id']
        stage_attempts[stage_id] = stage_attempts.get(stage_id, 0) + 1
        
        if verbose > 0:
            print(f"\n{'='*60}")
            print(f"Stage {stage_id}/{manager.total_stages}: {config['stage_name']}")
            print(f"Terrain: {config['terrain_config']}")
            print(f"Min clearance: {config['min_clearance']}m")
            print(f"Cost limit: {config['cost_limit']}")
            print(f"Timesteps: {config['timesteps']:,}")
            print(f"Attempt: {stage_attempts[stage_id]}/{max_attempts_per_stage}")
            print(f"{'='*60}\n")
        
        # 训练当前阶段
        stage_exp_name = f"stage{stage_id}"
        model_path = train_single_scenario(
            scenario=config['terrain_config'],
            cost_limit=config['cost_limit'],
            lagrangian_lr=0.01,
            total_timesteps=config['timesteps'],
            n_envs=n_envs,
            seed=seed + stage_id,
            output_dir=exp_dir,
            exp_name=stage_exp_name,
            pretrained_path=last_model_path,
            verbose=verbose,
            tensorboard=tensorboard,
        )
        
        last_model_path = model_path
        
        evaluation = evaluate_tdclppo_checkpoint(
            model_path=model_path,
            scenario=config['terrain_config'],
            cost_limit=config['cost_limit'],
            n_episodes=config['min_episodes'],
            seed=seed + stage_id * 100,
            verbose=verbose,
        )

        stage_eval = StageEvaluation(
            stage_id=stage_id,
            episodes=evaluation['episodes'],
            success_rate=evaluation['success_rate'],
            constraint_satisfaction_rate=evaluation['csr'],
            avg_cost=evaluation['avg_cost'],
            avg_reward=evaluation['avg_reward'],
            min_clearance=evaluation['min_clearance'],
            collision_rate=evaluation['collision_rate'],
        )

        if manager.should_advance(
            success_rate=stage_eval.success_rate,
            constraint_satisfaction_rate=stage_eval.constraint_satisfaction_rate,
            episodes=stage_eval.episodes,
        ):
            manager.advance(stage_eval)
        else:
            if stage_attempts[stage_id] >= max_attempts_per_stage:
                raise RuntimeError(
                    f"CACRL 阶段 {stage_id} 连续 {max_attempts_per_stage} 次未达标，"
                    f"success={stage_eval.success_rate:.2%}, csr={stage_eval.constraint_satisfaction_rate:.2%}"
                )
            if verbose > 0:
                print(
                    f"阶段 {stage_id} 未达标，将继续追加训练："
                    f"success={stage_eval.success_rate:.2%}, "
                    f"csr={stage_eval.constraint_satisfaction_rate:.2%}"
                )
    
    # 保存课程状态
    manager.save(os.path.join(exp_dir, 'curriculum_state.yaml'))
    
    if verbose > 0:
        print(f"\n{'='*60}")
        print(f"CACRL Training Completed!")
        print(f"Final model: {last_model_path}")
        print(f"{'='*60}\n")
    
    return last_model_path


def evaluate_tdclppo_checkpoint(
    model_path: str,
    scenario: str,
    cost_limit: float,
    n_episodes: int = 20,
    seed: int = 42,
    verbose: int = 0,
) -> Dict[str, float]:
    """轻量评估 TDC-LPPO checkpoint，用于 CACRL 进阶判断。"""
    from algorithms.safe_rl.algorithms import TDCLPPO

    env = DummyVecEnv([make_safe_env(scenario, cost_limit=cost_limit, seed=seed)])
    vec_normalize_path = Path(model_path).parent / 'vec_normalize.pkl'
    if vec_normalize_path.exists():
        env = VecNormalize.load(str(vec_normalize_path), env)
        env.training = False
        env.norm_reward = False

    model = TDCLPPO.load(model_path, env=env)
    rewards: List[float] = []
    costs: List[float] = []
    violations = 0
    total_steps = 0
    successes = 0
    collisions = 0
    min_clearances: List[float] = []

    for episode in range(n_episodes):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        ep_cost = 0.0
        ep_min_clearance = float('inf')
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done_arr, infos = env.step(action)
            done = bool(done_arr[0])
            info = infos[0]
            cost = float(info.get('cost', 0.0))
            ep_reward += float(reward[0])
            ep_cost += cost
            total_steps += 1
            if cost > 0:
                violations += 1
            constraint = info.get('constraint', {})
            clearance = constraint.get('clearance')
            if clearance is not None:
                ep_min_clearance = min(ep_min_clearance, float(clearance))
            collision = info.get('collision', {})
            if collision.get('collided', False):
                collisions += 1
            if done and info.get('episode', {}).get('success', False):
                successes += 1
        rewards.append(ep_reward)
        costs.append(ep_cost)
        min_clearances.append(ep_min_clearance if np.isfinite(ep_min_clearance) else 0.0)

    env.close()
    result = {
        'episodes': n_episodes,
        'success_rate': successes / max(n_episodes, 1),
        'csr': 1.0 - violations / max(total_steps, 1),
        'avg_cost': float(np.mean(costs)) if costs else 0.0,
        'avg_reward': float(np.mean(rewards)) if rewards else 0.0,
        'min_clearance': float(np.min(min_clearances)) if min_clearances else 0.0,
        'collision_rate': collisions / max(n_episodes, 1),
    }
    if verbose > 0:
        print(
            f"CACRL eval: success={result['success_rate']:.2%}, "
            f"csr={result['csr']:.2%}, avg_cost={result['avg_cost']:.2f}"
        )
    return result


def load_algorithm_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """加载算法配置文件。"""
    if config_path is None:
        config_path = str(Path(__file__).parent / 'configs' / 'lagrangian_ppo.yaml')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def main():
    """主函数。"""
    args = parse_args()
    
    if args.curriculum == 'none':
        # 加载算法配置（不是环境配置）
        algo_config = load_algorithm_config()
        lagrangian_cfg = algo_config.get('lagrangian', {})
        
        # 命令行参数优先，否则使用算法配置文件
        cost_limit = args.cost_limit
        lagrangian_lr = args.lagrangian_lr
        lagrangian_max = args.lambda_max or lagrangian_cfg.get('max_value', 20.0)
        
        if cost_limit is None:
            cost_limit = lagrangian_cfg.get('cost_limit', 25.0)
        if lagrangian_lr is None:
            lagrangian_lr = lagrangian_cfg.get('learning_rate', 0.05)
        
        train_single_scenario(
            scenario=args.scenario,
            cost_limit=cost_limit,
            lagrangian_lr=lagrangian_lr,
            lagrangian_max=lagrangian_max,
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            seed=args.seed,
            output_dir=args.output_dir,
            exp_name=args.exp_name,
            pretrained_path=args.pretrained,
            verbose=args.verbose,
            tensorboard=args.tensorboard,
        )
    elif args.curriculum == 'cacrl':
        # CACRL 课程训练
        train_cacrl(
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            seed=args.seed,
            output_dir=args.output_dir,
            exp_name=args.exp_name,
            verbose=args.verbose,
            tensorboard=args.tensorboard,
        )
    else:
        raise ValueError(f"Unsupported curriculum mode: {args.curriculum}")


if __name__ == '__main__':
    main()
