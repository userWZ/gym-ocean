#!/usr/bin/env python3
"""
Safe RL 训练脚本 (Wrapper 模式)。

设计原则：
- 使用 SafeRLWrapper 将 Safe RL 与任务解耦
- 任务环境 (TerrainFollowingEnv) 只关注任务完成
- SafeRLWrapper 负责计算约束成本
- 应在有障碍物的场景 (Stage 4-5) 测试

支持：
- 单场景训练
- CACRL 双维度课程训练
- 模型迁移学习
- 详细的 Safe RL 指标记录

使用示例:
    # Safe RL 在有障碍物场景训练 (推荐)
    python safe_rl/train.py \
        --scenario terrain_following/safe_rl/stage4_obstacles \
        --timesteps 500000
    
    # 从预训练模型开始
    python safe_rl/train.py \
        --scenario terrain_following/safe_rl/stage4_obstacles \
        --pretrained baselines/results/terrain_following/curriculum/stage4_ppo.zip \
        --timesteps 300000
    
    # CACRL 课程训练
    python safe_rl/train.py \
        --curriculum cacrl \
        --timesteps 2000000

Author: Wang Zihao
Date: 2026-01-12
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

from safe_rl.algorithms import LagrangianPPO
from safe_rl.algorithms.lagrangian_ppo import SafeRolloutBuffer
from safe_rl.algorithms.callbacks import (
    LagrangianCallback,
    SafeRLLogger,
    ConstraintViolationCallback,
)
from safe_rl.curriculum import CACRLManager, CACRLStage, DEFAULT_CACRL_STAGES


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
        default='terrain_following/safe_rl/stage4_obstacles',
        help='场景配置路径（推荐使用有障碍物的场景）',
    )
    parser.add_argument(
        '--curriculum', '-c',
        type=str,
        choices=['none', 'cacrl', 'terrain', 'constraint'],
        default='none',
        help='课程学习模式',
    )
    
    # Lagrangian PPO 参数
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
    
    # 训练参数
    parser.add_argument(
        '--timesteps', '-t',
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
        default='safe_rl/results',
        help='输出目录',
    )
    parser.add_argument(
        '--exp-name',
        type=str,
        default=None,
        help='实验名称',
    )
    
    # 配置文件
    parser.add_argument(
        '--algo-config',
        type=str,
        default=None,
        help='算法配置 YAML 路径 (e.g., safe_rl/configs/lagrangian_ppo_v2.yaml)',
    )
    parser.add_argument(
        '--stages-config',
        type=str,
        default=None,
        help='CACRL 阶段配置 YAML 路径 (e.g., safe_rl/configs/cacrl_v2_stages.yaml)',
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
        import gym_ocean
        from gym_ocean.config import Config
        from gym_ocean.envs.wrappers.safe_rl_wrapper import SafeRLWrapper, ConstraintConfig
        
        # 加载配置
        config = Config.from_yaml(scenario)
        
        # 创建任务环境（按 config.task 自动选择）
        env = gym_ocean.make(config)
        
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
    normalize_obs: bool = True,
    normalize_reward: bool = False,
    vec_normalize_path: Optional[str] = None,
):
    """创建向量化环境。
    
    Args:
        normalize_obs: 是否归一化观测（使用预训练模型时应与训练时一致）
        normalize_reward: 是否归一化奖励
        vec_normalize_path: 加载已有的 VecNormalize 参数
    """
    env_fns = [
        make_safe_env(scenario, constraint_config, cost_limit, seed, rank=i, log_dir=log_dir)
        for i in range(n_envs)
    ]
    
    if use_subprocess and n_envs > 1:
        vec_env = SubprocVecEnv(env_fns)
    else:
        vec_env = DummyVecEnv(env_fns)
    
    # 应用归一化（可选）
    if normalize_obs or normalize_reward:
        if vec_normalize_path and os.path.exists(vec_normalize_path):
            vec_env = VecNormalize.load(vec_normalize_path, vec_env)
        else:
            vec_env = VecNormalize(
                vec_env,
                norm_obs=normalize_obs,
                norm_reward=normalize_reward,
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
    output_dir: str = 'safe_rl/results',
    exp_name: Optional[str] = None,
    pretrained_path: Optional[str] = None,
    algo_config: Optional[Dict[str, Any]] = None,
    constraint_config: Optional[Dict[str, Any]] = None,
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
        algo_config: 完整算法配置（从 YAML 加载，优先级低于显式参数）
        constraint_config: 约束配置字典
        verbose: 输出详细程度
        tensorboard: 是否使用 TensorBoard
    
    Returns:
        模型保存路径
    """
    # 从 algo_config 提取 PPO 超参数
    ppo_cfg = {}
    if algo_config is not None:
        ppo_cfg = algo_config.get('ppo', {})
    
    # PPO 超参数（algo_config → 默认值）
    learning_rate = ppo_cfg.get('learning_rate', 3e-4)
    n_steps = ppo_cfg.get('n_steps', 2048)
    batch_size = ppo_cfg.get('batch_size', 64)
    n_epochs = ppo_cfg.get('n_epochs', 10)
    gamma = ppo_cfg.get('gamma', 0.99)
    gae_lambda = ppo_cfg.get('gae_lambda', 0.95)
    clip_range = ppo_cfg.get('clip_range', 0.2)
    ent_coef = ppo_cfg.get('ent_coef', 0.01)
    vf_coef = ppo_cfg.get('vf_coef', 0.5)
    max_grad_norm = ppo_cfg.get('max_grad_norm', 0.5)
    policy_kwargs = ppo_cfg.get('policy_kwargs', None)
    if policy_kwargs and 'net_arch' in policy_kwargs:
        policy_kwargs = {'net_arch': policy_kwargs['net_arch']}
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
    
    # 从 algo_config 获取归一化设置
    training_cfg = {}
    if algo_config is not None:
        training_cfg = algo_config.get('training', {})
    normalize_obs = training_cfg.get('normalize_obs', False)  # 默认不归一化（与 Phase 1 一致）
    normalize_reward = training_cfg.get('normalize_reward', False)
    
    # 创建环境
    env = create_vec_env(scenario, n_envs=n_envs, cost_limit=cost_limit,
                         constraint_config=constraint_config, seed=seed, log_dir=log_dir,
                         normalize_obs=normalize_obs, normalize_reward=normalize_reward)
    
    # 创建或加载模型
    if pretrained_path is not None and os.path.exists(pretrained_path):
        if verbose > 0:
            print(f"Loading pretrained model: {pretrained_path}")
        model = LagrangianPPO.load(
            pretrained_path,
            env=env,
            cost_limit=cost_limit,
            lagrangian_lr=lagrangian_lr,
            lagrangian_max=lagrangian_max,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
        )
        # 重设 PPO 超参数（加载的预训练模型可能有不同的设置）
        from stable_baselines3.common.utils import get_schedule_fn
        model.learning_rate = get_schedule_fn(learning_rate)
        model.lr_schedule = get_schedule_fn(learning_rate)
        model.n_steps = n_steps
        model.batch_size = batch_size
        model.n_epochs = n_epochs
        model.gamma = gamma
        model.gae_lambda = gae_lambda
        model.clip_range = get_schedule_fn(clip_range)
        model.ent_coef = ent_coef
        model.vf_coef = vf_coef
        model.max_grad_norm = max_grad_norm
        # 重建 rollout buffer 以匹配新的 n_steps
        model.rollout_buffer = SafeRolloutBuffer(
            n_steps, model.observation_space, model.action_space,
            device=model.device, gamma=gamma, gae_lambda=gae_lambda,
            n_envs=model.n_envs, cost_gamma=model.cost_gamma,
        )
        if verbose > 0:
            print(f"  Reset PPO hyperparams: lr={learning_rate}, n_steps={n_steps}, "
                  f"batch={batch_size}, epochs={n_epochs}, gamma={gamma}")
    else:
        model = LagrangianPPO(
            'MlpPolicy',
            env,
            cost_limit=cost_limit,
            lagrangian_lr=lagrangian_lr,
            lagrangian_max=lagrangian_max,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            policy_kwargs=policy_kwargs,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            seed=seed,
        )
    
    # 设置回调
    callbacks = [
        LagrangianCallback(cost_window=1000, verbose=verbose),
        SafeRLLogger(log_freq=1000, log_dir=exp_dir, verbose=verbose),
        ConstraintViolationCallback(
            violation_threshold=0.3,
            window_size=1000,
            stop_on_violation=False,
            verbose=verbose,
        ),
        CheckpointCallback(
            save_freq=max(total_timesteps // 10, 10000),
            save_path=os.path.join(exp_dir, 'checkpoints'),
            name_prefix='model',
        ),
    ]
    
    # 训练
    model.learn(
        total_timesteps=total_timesteps,
        callback=CallbackList(callbacks),
        progress_bar=True,
    )
    
    # 保存最终模型
    model_path = os.path.join(exp_dir, 'final_model')
    model.save(model_path)
    model_path = model_path + '.zip'  # SB3 自动加 .zip
    
    # 保存归一化参数（仅在使用 VecNormalize 时）
    if hasattr(env, 'save'):
        try:
            env.save(os.path.join(exp_dir, 'vec_normalize.pkl'))
        except AttributeError:
            pass
    
    # 保存训练配置
    config = {
        'scenario': scenario,
        'cost_limit': cost_limit,
        'lagrangian_lr': lagrangian_lr,
        'lagrangian_max': lagrangian_max,
        'total_timesteps': total_timesteps,
        'n_envs': n_envs,
        'seed': seed,
        'final_lagrangian': float(model.lagrangian_multiplier),
        'final_avg_cost': float(model._avg_cost),
    }
    with open(os.path.join(exp_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    if verbose > 0:
        print(f"\n{'='*60}")
        print(f"Training completed!")
        print(f"Final Lagrangian multiplier: {model.lagrangian_multiplier:.4f}")
        print(f"Final average cost: {model._avg_cost:.4f}")
        print(f"Model saved to: {model_path}")
        print(f"{'='*60}\n")
    
    env.close()
    return model_path


def load_cacrl_stages_from_yaml(config_path: str) -> list:
    """从 YAML 文件加载 CACRL 阶段配置。"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    stages = []
    for stage_data in config.get('stages', []):
        stages.append(CACRLStage(
            stage_id=stage_data['stage_id'],
            name=stage_data['name'],
            terrain_config=stage_data['terrain_config'],
            min_clearance=stage_data.get('min_clearance', 5.0),
            cost_limit=stage_data.get('cost_limit', 25.0),
            terrain_gradient_gain=stage_data.get('terrain_gradient_gain', 0.5),
            velocity_margin_time=stage_data.get('velocity_margin_time', 2.0),
            target_success_rate=stage_data.get('target_success_rate', 0.80),
            target_csr=stage_data.get('target_csr', 0.90),
            min_episodes=stage_data.get('min_episodes', 50),
            timesteps=stage_data.get('timesteps', 500_000),
        ))
    
    return stages


def train_cacrl(
    stages: Optional[list] = None,
    stages_config_path: Optional[str] = None,
    algo_config: Optional[Dict[str, Any]] = None,
    total_timesteps: int = 2_500_000,
    n_envs: int = 8,
    seed: int = 42,
    output_dir: str = 'safe_rl/results',
    exp_name: Optional[str] = None,
    pretrained_path: Optional[str] = None,
    verbose: int = 1,
    tensorboard: bool = True,
) -> str:
    """
    CACRL 双维度课程训练。
    
    Args:
        stages: 课程阶段列表（直接传入）
        stages_config_path: CACRL 阶段配置 YAML 路径（优先于 stages）
        algo_config: 算法配置字典
        total_timesteps: 总训练步数（当 stages 无各自 timesteps 时使用）
        n_envs: 并行环境数
        seed: 随机种子
        output_dir: 输出目录
        exp_name: 实验名称
        pretrained_path: 首阶段预训练模型路径
        verbose: 输出详细程度
        tensorboard: 是否使用 TensorBoard
    
    Returns:
        最终模型保存路径
    """
    # 加载阶段配置
    if stages_config_path is not None and os.path.exists(stages_config_path):
        stages = load_cacrl_stages_from_yaml(stages_config_path)
        if verbose > 0:
            print(f"Loaded {len(stages)} stages from {stages_config_path}")
    
    # 从 algo_config 提取 Lagrangian 参数作为默认值
    lagrangian_cfg = {}
    if algo_config is not None:
        lagrangian_cfg = algo_config.get('lagrangian', {})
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
        if pretrained_path:
            print(f"Pretrained: {pretrained_path}")
        print(f"{'='*60}\n")
    
    last_model_path = pretrained_path  # 首阶段可使用预训练模型
    
    while not manager.is_completed:
        config = manager.get_current_config()
        stage_id = config['stage_id']
        
        # 每个阶段使用各自的 cost_limit（覆盖 algo_config 中的默认值）
        stage_cost_limit = config['cost_limit']
        stage_lagrangian_lr = lagrangian_cfg.get('learning_rate', 0.005)
        stage_lagrangian_max = lagrangian_cfg.get('max_value', 10.0)
        
        if verbose > 0:
            print(f"\n{'='*60}")
            print(f"Stage {stage_id}/{manager.total_stages}: {config['stage_name']}")
            print(f"Terrain: {config['terrain_config']}")
            print(f"Min clearance: {config['min_clearance']}m")
            print(f"Cost limit: {stage_cost_limit}")
            print(f"Timesteps: {config['timesteps']:,}")
            if last_model_path:
                print(f"Pretrained: {last_model_path}")
            print(f"{'='*60}\n")
        
        # 构建约束配置
        stage_constraint = {
            'safety_distance': config['min_clearance'],
            'critical_distance': max(2.0, config['min_clearance'] - 3.0),
            'collision_cost': 10.0,
        }
        
        # 训练当前阶段
        stage_exp_name = f"stage{stage_id}"
        model_path = train_single_scenario(
            scenario=config['terrain_config'],
            cost_limit=stage_cost_limit,
            lagrangian_lr=stage_lagrangian_lr,
            lagrangian_max=stage_lagrangian_max,
            total_timesteps=config['timesteps'],
            n_envs=n_envs,
            seed=seed + stage_id,
            output_dir=exp_dir,
            exp_name=stage_exp_name,
            pretrained_path=last_model_path,
            algo_config=algo_config,
            constraint_config=stage_constraint,
            verbose=verbose,
            tensorboard=tensorboard,
        )
        
        last_model_path = model_path
        
        # 评估并决定是否进阶
        # TODO: 实现自动评估和进阶逻辑
        # 目前简单地直接进阶
        manager.advance()
    
    # 保存课程状态
    manager.save(os.path.join(exp_dir, 'curriculum_state.yaml'))
    
    if verbose > 0:
        print(f"\n{'='*60}")
        print(f"CACRL Training Completed!")
        print(f"Final model: {last_model_path}")
        print(f"{'='*60}\n")
    
    return last_model_path


def load_algorithm_config(config_path: str = 'safe_rl/configs/lagrangian_ppo.yaml') -> Dict[str, Any]:
    """加载算法配置文件。"""
    import os
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def main():
    """主函数。"""
    args = parse_args()
    
    # 加载算法配置
    algo_config_path = args.algo_config or 'safe_rl/configs/lagrangian_ppo.yaml'
    algo_config = load_algorithm_config(algo_config_path)
    lagrangian_cfg = algo_config.get('lagrangian', {})
    
    if args.verbose > 0 and args.algo_config:
        print(f"Using algo config: {algo_config_path}")
    
    if args.curriculum == 'none':
        # 命令行参数优先，否则使用算法配置文件
        cost_limit = args.cost_limit
        lagrangian_lr = args.lagrangian_lr
        lagrangian_max = lagrangian_cfg.get('max_value', 5.0)
        
        if cost_limit is None:
            cost_limit = lagrangian_cfg.get('cost_limit', 25.0)
        if lagrangian_lr is None:
            lagrangian_lr = lagrangian_cfg.get('learning_rate', 0.01)
        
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
            algo_config=algo_config,
            verbose=args.verbose,
            tensorboard=args.tensorboard,
        )
    elif args.curriculum == 'cacrl':
        # CACRL 课程训练
        train_cacrl(
            stages_config_path=args.stages_config,
            algo_config=algo_config,
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            seed=args.seed,
            output_dir=args.output_dir,
            exp_name=args.exp_name,
            pretrained_path=args.pretrained,
            verbose=args.verbose,
            tensorboard=args.tensorboard,
        )
    else:
        raise ValueError(f"Unsupported curriculum mode: {args.curriculum}")


if __name__ == '__main__':
    main()
