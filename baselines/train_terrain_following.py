"""
海底地形跟踪训练脚本 (2080Ti + i9-9900K 优化)

针对 terrain_following 课程学习的训练脚本:
- GPU: RTX 2080Ti (11GB VRAM)
- CPU: i9-9900K (8 核 16 线程)

优化策略:
1. batch_size=256 (适配 11GB 显存)
2. n_envs=8 (匹配 CPU 物理核心数)
3. 网络架构 [256, 256] (平衡性能和效率)
4. n_epochs=10 (适当的训练迭代)

Usage:
    python baselines/train_terrain_following.py
    python baselines/train_terrain_following.py --stage 3  # 单独训练 stage3
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import yaml
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from gym_ocean.config import create_env_from_config


# ============================================================================
# 2080Ti + i9-9900K 优化配置
# ============================================================================

# PPO 超参数 (针对 2080Ti 11GB 显存优化)
PPO_CONFIG = {
    'learning_rate': 3e-4,
    'n_steps': 2048,          # 每次收集步数
    'batch_size': 256,        # 适配 11GB 显存
    'n_epochs': 10,           # 每批数据训练轮数
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_range': 0.2,
    'ent_coef': 0.01,         # 熵系数，鼓励探索
    'vf_coef': 0.5,
    'max_grad_norm': 0.5,
    'policy_kwargs': {
        'net_arch': dict(pi=[256, 256], vf=[256, 256])  # 适中网络
    },
}

# 课程学习阶段
TERRAIN_FOLLOWING_STAGES = [
    ('stage1_basic', 'path_following/terrain_following/stage1_basic', 150_000),
    ('stage2_slope', 'path_following/terrain_following/stage2_slope', 200_000),
    ('stage3_rocky', 'path_following/terrain_following/stage3_rocky', 250_000),
    ('stage4_obstacles', 'path_following/terrain_following/stage4_obstacles', 300_000),
    ('stage5_full', 'path_following/terrain_following/stage5_full', 400_000),
]

# 并行环境数 (i9-9900K = 8 物理核心)
N_ENVS = 8


def make_env(scenario: str, seed: int = 0, rank: int = 0):
    """创建单个环境实例。"""
    def _init():
        env = create_env_from_config(scenario)
        env.reset(seed=seed + rank)
        return Monitor(env)
    set_random_seed(seed)
    return _init


def create_vec_env(scenario: str, n_envs: int = N_ENVS, seed: int = 0):
    """创建向量化环境。"""
    if n_envs == 1:
        return DummyVecEnv([make_env(scenario, seed=seed, rank=0)])
    else:
        return SubprocVecEnv([
            make_env(scenario, seed=seed, rank=i) 
            for i in range(n_envs)
        ])


def train_stage(
    stage_name: str,
    scenario: str,
    total_timesteps: int,
    pretrained_path: str = None,
    seed: int = 42,
    output_dir: Path = None,
):
    """训练单个阶段。"""
    
    # 创建输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if output_dir is None:
        output_dir = Path(__file__).parent / 'results' / f'terrain_following_{stage_name}_{timestamp}'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_dir = output_dir / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    log_dir = output_dir / 'logs'
    log_dir.mkdir(exist_ok=True)
    
    # 保存配置
    config_info = {
        'stage': stage_name,
        'scenario': scenario,
        'total_timesteps': total_timesteps,
        'n_envs': N_ENVS,
        'ppo_config': PPO_CONFIG,
        'pretrained': pretrained_path,
        'seed': seed,
        'platform': '2080Ti + i9-9900K',
    }
    with open(output_dir / 'config.yaml', 'w') as f:
        yaml.dump(config_info, f, default_flow_style=False)
    
    print("=" * 70)
    print(f"🎯 训练阶段: {stage_name}")
    print("=" * 70)
    print(f"场景: {scenario}")
    print(f"步数: {total_timesteps:,}")
    print(f"并行环境: {N_ENVS}")
    print(f"Batch size: {PPO_CONFIG['batch_size']}")
    if pretrained_path:
        print(f"🔄 继承模型: {pretrained_path}")
    print(f"输出目录: {output_dir}")
    print("=" * 70)
    
    # 创建环境 (使用相同类型避免警告)
    train_env = create_vec_env(scenario, n_envs=N_ENVS, seed=seed)
    # 评估环境也使用 SubprocVecEnv 保持类型一致
    eval_env = SubprocVecEnv([make_env(scenario, seed=seed + 1000, rank=0)])
    
    # 创建或加载模型
    if pretrained_path and Path(pretrained_path).exists():
        print(f"\n🔄 加载预训练模型: {pretrained_path}")
        model = PPO.load(
            pretrained_path,
            env=train_env,
            tensorboard_log=str(log_dir),
            seed=seed,
            learning_rate=1e-4,  # 微调使用较小学习率
        )
    else:
        model = PPO(
            policy='MlpPolicy',
            env=train_env,
            tensorboard_log=str(log_dir),
            seed=seed,
            verbose=1,
            **PPO_CONFIG
        )
    
    print(f"\n模型架构:")
    print(model.policy)
    
    # 回调
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir),
        log_path=str(log_dir),
        eval_freq=max(10000 // N_ENVS, 1),
        n_eval_episodes=5,
        deterministic=True,
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=max(50000 // N_ENVS, 1),
        save_path=str(checkpoint_dir),
        name_prefix='ppo_checkpoint',
    )
    
    callbacks = CallbackList([eval_callback, checkpoint_callback])
    
    # 训练
    print(f"\n开始训练...")
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n⚠️ 训练被中断")
    
    # 保存最终模型
    final_path = output_dir / 'final_model'
    model.save(str(final_path))
    
    best_model_path = output_dir / 'best_model.zip'
    if not best_model_path.exists():
        best_model_path = final_path
    
    train_env.close()
    eval_env.close()
    
    print(f"\n✅ 阶段 {stage_name} 训练完成!")
    print(f"   最佳模型: {best_model_path}")
    
    return str(best_model_path)


def train_curriculum(start_stage: int = 1, seed: int = 42):
    """训练完整课程 (带模型迁移)。"""
    
    print("\n" + "=" * 70)
    print("🎓 海底地形跟踪 - 课程学习训练")
    print("   平台: 2080Ti + i9-9900K")
    print("=" * 70)
    
    # 创建总输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    base_dir = Path(__file__).parent / 'results' / f'terrain_following_curriculum_{timestamp}'
    base_dir.mkdir(parents=True, exist_ok=True)
    
    pretrained_path = None
    results = {}
    
    for i, (stage_name, scenario, timesteps) in enumerate(TERRAIN_FOLLOWING_STAGES):
        stage_num = i + 1
        
        if stage_num < start_stage:
            print(f"\n⏭️ 跳过阶段 {stage_num}: {stage_name}")
            continue
        
        print(f"\n\n{'#' * 70}")
        print(f"# 阶段 {stage_num}/5: {stage_name}")
        print(f"{'#' * 70}")
        
        stage_dir = base_dir / f'stage{stage_num}_{stage_name}'
        
        best_model = train_stage(
            stage_name=stage_name,
            scenario=scenario,
            total_timesteps=timesteps,
            pretrained_path=pretrained_path,
            seed=seed,
            output_dir=stage_dir,
        )
        
        results[stage_name] = best_model
        pretrained_path = best_model  # 传递给下一阶段
    
    # 保存课程学习结果
    summary = {
        'stages': results,
        'final_model': pretrained_path,
        'timestamp': timestamp,
    }
    with open(base_dir / 'curriculum_summary.yaml', 'w') as f:
        yaml.dump(summary, f)
    
    print("\n" + "=" * 70)
    print("🎉 课程学习完成!")
    print(f"   最终模型: {pretrained_path}")
    print(f"   结果目录: {base_dir}")
    print("=" * 70)
    
    return pretrained_path


def main():
    parser = argparse.ArgumentParser(
        description='海底地形跟踪训练 (2080Ti + i9-9900K)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        '--stage',
        type=int,
        default=None,
        help='训练单个阶段 (1-5)，不指定则训练完整课程'
    )
    parser.add_argument(
        '--start-stage',
        type=int,
        default=1,
        help='课程学习从第几阶段开始 (1-5)'
    )
    parser.add_argument(
        '--timesteps',
        type=int,
        default=None,
        help='覆盖默认训练步数'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子'
    )
    parser.add_argument(
        '--pretrained',
        type=str,
        default=None,
        help='预训练模型路径'
    )
    
    args = parser.parse_args()
    
    if args.stage is not None:
        # 训练单个阶段
        if not 1 <= args.stage <= 5:
            print("错误: stage 必须在 1-5 之间")
            return
        
        stage_name, scenario, default_timesteps = TERRAIN_FOLLOWING_STAGES[args.stage - 1]
        timesteps = args.timesteps or default_timesteps
        
        train_stage(
            stage_name=stage_name,
            scenario=scenario,
            total_timesteps=timesteps,
            pretrained_path=args.pretrained,
            seed=args.seed,
        )
    else:
        # 训练完整课程
        train_curriculum(start_stage=args.start_stage, seed=args.seed)


if __name__ == '__main__':
    main()
