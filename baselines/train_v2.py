"""
使用场景配置训练PPO（支持gym_ocean配置系统）

这个脚本支持：
- 使用场景配置文件（curriculum, tests等）
- 批量训练多个场景
- 2D动作空间 [舵角, 升降舵]
- 推力由PI控制器自动控制

Usage:
    # 训练单个场景
    python baselines/train_v2.py --scenario path_following/tests/test_path
    
    # 训练所有test场景
    python baselines/train_v2.py --scenario-group tests
    
    # 训练curriculum场景
    python baselines/train_v2.py --scenario-group curriculum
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

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from gym_ocean.config import Config
from gym_ocean.envs import PathFollowingEnv


ALGORITHMS = {
    'ppo': PPO,
    'sac': SAC,
}

# 预定义的场景组
SCENARIO_GROUPS = {
    'tests': [
        'path_following/tests/test_path',
        'path_following/tests/test_path_current',
        'path_following/tests/test_with_obstacle',
        'path_following/tests/horizontal_wall',
        'path_following/tests/vertical_wall',
    ],
    'curriculum': [
        'path_following/curriculum/beginner',
        'path_following/curriculum/intermediate',
        'path_following/curriculum/proficient',
        'path_following/curriculum/advanced',
        'path_following/curriculum/expert',
    ],
    # 简化课程：无移动障碍物、无涡流
    'curriculum_simple': [
        'path_following/curriculum_simple/stage2_complex_path',
        'path_following/curriculum_simple/stage3_static_obstacles',
        'path_following/curriculum_simple/stage4_dense_obstacles',
        'path_following/curriculum_simple/stage5_light_current',
    ],
    # 海底地形跟踪课程：专注于贴近海底的导航
    'terrain_following': [
        'path_following/terrain_following/stage1_basic',
        'path_following/terrain_following/stage2_slope',
        'path_following/terrain_following/stage3_rocky',
        'path_following/terrain_following/stage4_obstacles',
        'path_following/terrain_following/stage5_full',
    ],
}


def make_env(scenario: str, seed: int = 0, rank: int = 0):
    """Create environment from scenario config."""
    def _init():
        config = Config.from_yaml(scenario)
        env = PathFollowingEnv(env_config=config)
        env.reset(seed=seed + rank)
        return Monitor(env)
    set_random_seed(seed)
    return _init


def create_vec_env(scenario: str, n_envs: int = 1, seed: int = 0):
    """Create vectorized environment."""
    if n_envs == 1:
        return DummyVecEnv([make_env(scenario, seed=seed, rank=0)])
    else:
        return SubprocVecEnv([
            make_env(scenario, seed=seed, rank=i) 
            for i in range(n_envs)
        ])


def train_single_scenario(scenario: str, args, pretrained_model_path: str = None):
    """Train on a single scenario.
    
    Args:
        scenario: Scenario config path
        args: Command line arguments
        pretrained_model_path: Path to pretrained model for curriculum transfer learning
    
    Returns:
        Tuple of (results_dir, best_model_path) for curriculum chaining
    """
    # PPO配置（针对 3090 GPU 优化）
    # 关键优化：
    # - 网络增大到 [512, 512]，提高 GPU 计算量
    # - n_epochs 增加到 15，更充分利用每次收集的数据
    # - batch_size=512，充分利用 GPU 显存
    algo_kwargs = {
        'learning_rate': 3e-4,
        'n_steps': 1024,      # 减少以加快收集循环
        'batch_size': 512,    # 增大以提高 GPU 利用率
        'n_epochs': 15,       # 增加训练轮次，多用 GPU
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'clip_range': 0.2,
        'ent_coef': 0.01,     # 鼓励探索
        'vf_coef': 0.5,
        'max_grad_norm': 0.5,
        'policy_kwargs': {
            'net_arch': {'pi': [512, 512], 'vf': [512, 512]}  # 更大网络
        },
        'verbose': 1,
    }
    
    # 课程学习：如果加载预训练模型，可以使用更小的学习率进行微调
    if pretrained_model_path:
        algo_kwargs['learning_rate'] = args.curriculum_lr if hasattr(args, 'curriculum_lr') else 1e-4
    
    # 创建结果目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    scenario_name = scenario.replace('/', '_')
    results_dir = Path(__file__).parent / 'results' / f'{scenario_name}_{args.algo}_{timestamp}'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_dir = results_dir / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    
    log_dir = results_dir / 'logs'
    log_dir.mkdir(exist_ok=True)
    
    # 保存配置
    with open(results_dir / 'config.yaml', 'w') as f:
        yaml.dump({
            'scenario': scenario,
            'algo': args.algo,
            'algo_kwargs': algo_kwargs,
            'total_timesteps': args.total_timesteps,
            'n_envs': args.n_envs,
            'seed': args.seed,
        }, f)
    
    print("=" * 70)
    print(f"Training Scenario: {scenario}")
    print("=" * 70)
    print(f"Algorithm: {args.algo.upper()}")
    print(f"Action space: 2D [rudder, elevator]")
    print(f"Thrust control: Automatic (PI controller)")
    print(f"Total timesteps: {args.total_timesteps:,}")
    print(f"Number of envs: {args.n_envs}")
    print(f"Results dir: {results_dir}")
    if pretrained_model_path:
        print(f"🔄 Curriculum Transfer: Loading from {pretrained_model_path}")
        print(f"   Learning rate: {algo_kwargs['learning_rate']}")
    print("=" * 70)
    
    # 创建环境
    train_env = create_vec_env(scenario, n_envs=args.n_envs, seed=args.seed)
    eval_env = create_vec_env(scenario, n_envs=1, seed=args.seed + 1000)
    
    # 创建或加载模型
    algo_class = ALGORITHMS[args.algo]
    
    if pretrained_model_path:
        # 课程学习：加载预训练模型并设置新环境
        print(f"\n🔄 Loading pretrained model from: {pretrained_model_path}")
        model = algo_class.load(
            pretrained_model_path,
            env=train_env,
            tensorboard_log=str(log_dir),
            seed=args.seed,
            learning_rate=algo_kwargs['learning_rate'],  # 使用新的学习率
        )
        print("✅ Pretrained model loaded successfully!")
    else:
        # 从头开始训练
        model = algo_class(
            policy='MlpPolicy',
            env=train_env,
            tensorboard_log=str(log_dir),
            seed=args.seed,
            **algo_kwargs
        )
    
    print(f"\nModel architecture:")
    print(model.policy)
    print()
    
    # 设置回调
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(results_dir),
        log_path=str(log_dir),
        eval_freq=max(5000 // args.n_envs, 1),   # 更频繁评估
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=max(20000 // args.n_envs, 1),  # 更频繁保存
        save_path=str(checkpoint_dir),
        name_prefix=f'{args.algo}_checkpoint',
    )
    
    callbacks = CallbackList([eval_callback, checkpoint_callback])
    
    # 训练
    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=callbacks,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    
    # 保存最终模型
    final_model_path = results_dir / 'final_model'
    model.save(str(final_model_path))
    print(f"\nFinal model saved to: {final_model_path}")
    
    # 确定最佳模型路径（用于课程学习传递）
    best_model_path = results_dir / 'best_model.zip'
    if not best_model_path.exists():
        best_model_path = final_model_path  # 如果没有best_model，使用final_model
    
    # 清理
    train_env.close()
    eval_env.close()
    
    print("\n" + "=" * 70)
    print("Training completed!")
    print(f"Best model: {results_dir}/best_model.zip")
    print(f"Checkpoints: {checkpoint_dir}")
    print(f"Logs: {log_dir}")
    print("=" * 70)
    print("\nTo view training progress:")
    print(f"  tensorboard --logdir {log_dir}")
    
    return str(results_dir), str(best_model_path)


def train(args):
    """Main training function - handles single or multiple scenarios."""
    if args.scenario_group:
        # 训练一组场景
        if args.scenario_group not in SCENARIO_GROUPS:
            print(f"错误: 未知的场景组 '{args.scenario_group}'")
            print(f"可用的场景组: {list(SCENARIO_GROUPS.keys())}")
            return
        
        scenarios = SCENARIO_GROUPS[args.scenario_group]
        
        # 课程学习模式检测
        is_curriculum = args.scenario_group == 'curriculum' and args.curriculum_transfer
        
        print(f"\n{'='*70}")
        print(f"批量训练场景组: {args.scenario_group}")
        print(f"包含 {len(scenarios)} 个场景")
        if is_curriculum:
            print(f"🎓 课程学习模式: 启用模型迁移")
            print(f"   每个阶段的模型将传递给下一阶段")
            print(f"   迁移学习率: {args.curriculum_lr}")
        print(f"{'='*70}\n")
        
        results = {}
        previous_model_path = None  # 用于课程学习的模型传递
        
        for i, scenario in enumerate(scenarios, 1):
            print(f"\n\n{'#'*70}")
            print(f"# 场景 {i}/{len(scenarios)}: {scenario}")
            if is_curriculum and previous_model_path:
                print(f"# 🔄 继承自: {Path(previous_model_path).parent.name}")
            print(f"{'#'*70}\n")
            
            try:
                # 课程学习：传递前一阶段的模型
                pretrained = previous_model_path if is_curriculum else None
                result_dir, best_model = train_single_scenario(scenario, args, pretrained)
                results[scenario] = {
                    'status': 'success', 
                    'dir': result_dir,
                    'model': best_model
                }
                
                # 更新模型路径，供下一阶段使用
                if is_curriculum:
                    previous_model_path = best_model
                    
            except Exception as e:
                print(f"\n❌ 场景 {scenario} 训练失败: {e}")
                import traceback
                traceback.print_exc()
                results[scenario] = {'status': 'failed', 'error': str(e)}
                if not args.continue_on_error:
                    break
        
        # 打印总结
        print(f"\n\n{'='*70}")
        print("训练总结")
        print(f"{'='*70}")
        for scenario, result in results.items():
            status = "✅" if result['status'] == 'success' else "❌"
            print(f"{status} {scenario}: {result['status']}")
            if result['status'] == 'success' and is_curriculum:
                print(f"   📁 Model: {result.get('model', 'N/A')}")
        
        if is_curriculum and previous_model_path:
            print(f"\n🎓 课程学习完成！")
            print(f"   最终模型: {previous_model_path}")
        print(f"{'='*70}\n")
        
    elif args.scenario:
        # 训练单个场景
        pretrained = args.pretrained_model if hasattr(args, 'pretrained_model') else None
        train_single_scenario(args.scenario, args, pretrained)
    else:
        print("错误: 必须指定 --scenario 或 --scenario-group")
        print("\n可用的场景组:")
        for group, scenarios in SCENARIO_GROUPS.items():
            print(f"  {group}:")
            for s in scenarios:
                print(f"    - {s}")


def main():
    parser = argparse.ArgumentParser(
        description='训练PPO on gym_ocean场景配置',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 训练单个场景
  python baselines/train_v2.py --scenario path_following/tests/test_path
  
  # 训练所有test场景
  python baselines/train_v2.py --scenario-group tests
  
  # 训练curriculum场景（更长时间）
  python baselines/train_v2.py --scenario-group curriculum --total_timesteps 1000000
        """
    )
    parser.add_argument(
        '--scenario',
        type=str,
        help='单个场景配置路径 (e.g., path_following/tests/test_path)'
    )
    parser.add_argument(
        '--scenario-group',
        type=str,
        choices=list(SCENARIO_GROUPS.keys()),
        help='场景组：tests 或 curriculum'
    )
    parser.add_argument(
        '--algo',
        type=str,
        default='ppo',
        choices=list(ALGORITHMS.keys()),
        help='强化学习算法'
    )
    parser.add_argument(
        '--total_timesteps',
        type=int,
        default=200000,
        help='每个场景的总训练步数'
    )
    parser.add_argument(
        '--n_envs',
        type=int,
        default=8,
        help='并行环境数量（推荐设为 CPU 物理核心数）'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子'
    )
    parser.add_argument(
        '--continue-on-error',
        action='store_true',
        help='批量训练时，遇到错误继续下一个场景'
    )
    
    # 课程学习参数
    parser.add_argument(
        '--curriculum-transfer',
        action='store_true',
        help='启用课程学习模型迁移：前一阶段的模型参数传递给下一阶段继续训练'
    )
    parser.add_argument(
        '--curriculum-lr',
        type=float,
        default=1e-4,
        help='课程学习迁移时的学习率（默认1e-4，比初始训练更小以保护已学知识）'
    )
    parser.add_argument(
        '--pretrained-model',
        type=str,
        default=None,
        help='预训练模型路径（用于单场景训练时的迁移学习）'
    )
    
    args = parser.parse_args()
    
    # 验证参数
    if not args.scenario and not args.scenario_group:
        parser.print_help()
        print("\n错误: 必须指定 --scenario 或 --scenario-group")
        sys.exit(1)
    
    train(args)


if __name__ == '__main__':
    main()

