#!/usr/bin/env python3
"""
使用 OmniSafe 训练 Safe RL 算法

OmniSafe 是北大开发的 Safe RL 标准库，发表于 JMLR 2024。
支持 30+ 种 Safe RL 算法，包括：
- Lagrangian 系列: PPOLag, TRPOLag, DDPGLag, SACLag
- Convex Optimization: CPO, PCPO, FOCOPS, CUP
- PID 控制: PPOPID, TRPOPID
- 其他: IPO, P3O, OnCRPO, etc.

使用示例:
    # 训练 PPOLag
    python train_omnisafe.py --algo PPOLag --scenario terrain_following/safe_rl/stage4_obstacles
    
    # 训练 CPO
    python train_omnisafe.py --algo CPO --scenario terrain_following/curriculum/stage3_rocky
    
    # 指定约束阈值
    python train_omnisafe.py --algo PPOLag --cost-limit 10.0 --total-steps 1000000

Author: Wang Zihao
Date: 2026-01-20
"""

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_ROOT = Path(__file__).parent / "output"

import gymnasium as gym
import omnisafe
from omnisafe.envs.core import CMDP, env_register


# ============================================================================
# 导入 gym_ocean 的 OmniSafe wrapper
# ============================================================================

from gym_ocean.envs.wrappers import GymOceanCMDP, OmniSafeWrapper  # noqa: F401


# ============================================================================
# 训练函数
# ============================================================================

def create_omnisafe_config(
    algo: str,
    scenario: str,
    total_steps: int = 1_000_000,
    cost_limit: float = 25.0,
    seed: int = 0,
    device: str = 'cpu',
    output_dir: Optional[str] = None,
    **kwargs,
) -> Dict[str, Any]:
    """
    创建 OmniSafe 配置。
    
    Args:
        algo: 算法名称 (PPOLag, CPO, FOCOPS, etc.)
        scenario: 场景名称
        total_steps: 总训练步数
        cost_limit: 约束阈值
        seed: 随机种子
        device: 设备
    
    Returns:
        OmniSafe 配置字典
    """
    steps_per_epoch = max(1, min(2048, int(total_steps)))
    batch_size = max(1, min(64, steps_per_epoch))
    log_dir = str(output_dir or (OUTPUT_ROOT / "omnisafe"))
    
    config = {
        'train_cfgs': {
            'total_steps': total_steps,
            'device': device,
        },
        'algo_cfgs': {
            'steps_per_epoch': steps_per_epoch,
            'update_iters': 10,
            'batch_size': batch_size,
            'entropy_coef': 0.01,
        },
        'lagrange_cfgs': {
            'cost_limit': cost_limit,
            'lagrangian_multiplier_init': 0.001,
            'lambda_lr': 0.035,
            'lambda_optimizer': 'Adam',
        },
        'logger_cfgs': {
            'use_wandb': False,
            'use_tensorboard': False,
            'save_model_freq': 1,
            'log_freq': 10,
            'log_dir': log_dir,
        },
        'model_cfgs': {
            'actor': {
                'hidden_sizes': [256, 256],
                'activation': 'tanh',
            },
            'critic': {
                'hidden_sizes': [256, 256],
                'activation': 'tanh',
            },
        },
        'seed': seed,
    }
    
    # 根据算法调整配置
    if algo in ['CPO', 'PCPO', 'FOCOPS', 'CUP']:
        # 凸优化方法的特定配置
        config['algo_cfgs']['cg_iters'] = 10
        config['algo_cfgs']['target_kl'] = 0.02
    
    return config


def _find_latest_omnisafe_model(log_dir: str) -> Optional[str]:
    """Return the newest OmniSafe checkpoint path inside a log directory."""
    torch_save_dir = Path(log_dir) / 'torch_save'
    if not torch_save_dir.exists():
        return None
    candidates = sorted(torch_save_dir.glob('*.pt'))
    if not candidates:
        return None

    def epoch_key(path: Path) -> Tuple[int, str]:
        match = re.search(r'epoch-(\d+)', path.stem)
        return (int(match.group(1)) if match else -1, path.name)

    return str(max(candidates, key=epoch_key))


def train_safe_rl(
    algo: str = 'PPOLag',
    scenario: str = 'terrain_following/safe_rl/stage4_obstacles',
    total_steps: int = 1_000_000,
    cost_limit: float = 25.0,
    seed: int = 0,
    device: str = 'cpu',
    output_dir: Optional[str] = None,
) -> str:
    """
    使用 OmniSafe 训练 Safe RL 算法。
    
    Args:
        algo: 算法名称
        scenario: 场景名称  
        total_steps: 总训练步数
        cost_limit: 约束阈值
        seed: 随机种子
        device: 设备
        output_dir: 输出目录
    
    Returns:
        模型保存路径
    """
    print("=" * 70)
    print(f"OmniSafe Safe RL Training")
    print("=" * 70)
    print(f"  Algorithm: {algo}")
    print(f"  Scenario:  {scenario}")
    print(f"  Steps:     {total_steps:,}")
    print(f"  Cost Limit: {cost_limit}")
    print(f"  Seed:      {seed}")
    print(f"  Device:    {device}")
    print("=" * 70)
    
    # 创建输出目录
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = str(
            OUTPUT_ROOT / "omnisafe" / f"{algo}_{scenario.replace('/', '_')}_{timestamp}"
        )
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 环境 ID
    env_id = f"GymOcean-{scenario}"
    
    # 创建配置
    custom_cfgs = create_omnisafe_config(
        algo=algo,
        scenario=scenario,
        total_steps=total_steps,
        cost_limit=cost_limit,
        seed=seed,
        device=device,
        output_dir=str(output_path),
    )
    
    # 创建 agent
    agent = omnisafe.Agent(
        algo=algo,
        env_id=env_id,
        custom_cfgs=custom_cfgs,
    )
    
    # 训练
    print("\n开始训练...")
    ep_ret, ep_cost, ep_len = agent.learn()

    log_dir = str(agent.agent.logger.log_dir)
    latest_model = _find_latest_omnisafe_model(log_dir)
    summary = {
        'algo': algo,
        'scenario': scenario,
        'total_steps': total_steps,
        'cost_limit': cost_limit,
        'seed': seed,
        'device': device,
        'output_dir': str(output_path),
        'log_dir': log_dir,
        'latest_model': latest_model,
        'final_episode_reward': float(ep_ret),
        'final_episode_cost': float(ep_cost),
        'final_episode_length': float(ep_len),
    }
    with open(output_path / 'omnisafe_training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"\n训练完成！OmniSafe log dir: {log_dir}")
    if latest_model:
        print(f"最新 checkpoint: {latest_model}")
    
    return log_dir


# ============================================================================
# 评估函数
# ============================================================================

def evaluate_safe_rl(
    model_path: str,
    scenario: str,
    n_episodes: int = 10,
    render: bool = False,
) -> Dict[str, float]:
    """
    评估 Safe RL 模型。
    
    Args:
        model_path: 模型路径
        scenario: 场景名称
        n_episodes: 评估 episode 数
        render: 是否渲染
    
    Returns:
        评估结果字典
    """
    print("=" * 70)
    print("OmniSafe Safe RL Evaluation")
    print("=" * 70)
    
    from omnisafe.evaluator import Evaluator

    model_path_obj = Path(model_path)
    if model_path_obj.is_file() and model_path_obj.parent.name == 'torch_save':
        save_dir = str(model_path_obj.parent.parent)
        model_name = model_path_obj.name
    else:
        save_dir = str(model_path_obj)
        latest_model = _find_latest_omnisafe_model(save_dir)
        if latest_model is None:
            raise FileNotFoundError(f"未找到 OmniSafe checkpoint: {model_path}")
        model_name = Path(latest_model).name

    evaluator = Evaluator()
    evaluator.load_saved(save_dir=save_dir, model_name=model_name)
    rewards, costs = evaluator.evaluate(num_episodes=n_episodes)

    results = {
        'reward_mean': float(np.mean(rewards)) if rewards else 0.0,
        'reward_std': float(np.std(rewards)) if rewards else 0.0,
        'cost_mean': float(np.mean(costs)) if costs else 0.0,
        'cost_std': float(np.std(costs)) if costs else 0.0,
        'model_path': save_dir,
        'model_name': model_name,
        'scenario': scenario,
    }
    
    print(f"\n评估结果 ({n_episodes} episodes):")
    print(f"  平均奖励:   {results['reward_mean']:.2f} ± {results['reward_std']:.2f}")
    print(f"  平均成本:   {results['cost_mean']:.2f} ± {results['cost_std']:.2f}")
    
    return results


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="OmniSafe Safe RL Training for gym_ocean",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
支持的算法:
  Lagrangian 系列:
    - PPOLag     Proximal Policy Optimization with Lagrangian
    - TRPOLag    Trust Region Policy Optimization with Lagrangian
    - DDPGLag    Deep Deterministic Policy Gradient with Lagrangian
    - SACLag     Soft Actor-Critic with Lagrangian
    
  PID 控制:
    - PPOPID     PPO with PID Lagrangian
    - TRPOPID    TRPO with PID Lagrangian
    
  凸优化:
    - CPO        Constrained Policy Optimization
    - PCPO       Projection-based CPO
    - FOCOPS     First Order CPO
    - CUP        Constrained Update Projection
    
  惩罚函数:
    - IPO        Interior-point Policy Optimization
    - P3O        Penalized Proximal Policy Optimization

示例:
  python train_omnisafe.py --algo PPOLag --scenario terrain_following/safe_rl/stage4_obstacles
  python train_omnisafe.py --algo CPO --cost-limit 10.0 --total-steps 2000000
  python train_omnisafe.py --algo FOCOPS --seed 42 --device cuda
        """,
    )
    
    parser.add_argument(
        '--algo', '-a',
        type=str,
        default='PPOLag',
        help='Safe RL 算法名称 (default: PPOLag)',
    )
    parser.add_argument(
        '--scenario', '-s',
        type=str,
        default='terrain_following/safe_rl/stage4_obstacles',
        help='场景配置名称',
    )
    parser.add_argument(
        '--total-steps', '-n',
        type=int,
        default=1_000_000,
        help='总训练步数 (default: 1000000)',
    )
    parser.add_argument(
        '--cost-limit', '-c',
        type=float,
        default=25.0,
        help='约束阈值 (default: 25.0)',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=0,
        help='随机种子 (default: 0)',
    )
    parser.add_argument(
        '--device', '-d',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda', 'mps'],
        help='计算设备 (default: cpu)',
    )
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default=None,
        help='输出目录',
    )
    parser.add_argument(
        '--eval-only',
        action='store_true',
        help='仅评估，不训练',
    )
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='评估时使用的模型路径',
    )
    parser.add_argument(
        '--n-eval-episodes',
        type=int,
        default=10,
        help='评估 episode 数 (default: 10)',
    )
    
    args = parser.parse_args()
    
    if args.eval_only:
        if args.model is None:
            print("错误: 评估模式需要指定 --model 参数")
            sys.exit(1)
        evaluate_safe_rl(
            model_path=args.model,
            scenario=args.scenario,
            n_episodes=args.n_eval_episodes,
        )
    else:
        train_safe_rl(
            algo=args.algo,
            scenario=args.scenario,
            total_steps=args.total_steps,
            cost_limit=args.cost_limit,
            seed=args.seed,
            device=args.device,
            output_dir=args.output_dir,
        )


if __name__ == '__main__':
    main()
