#!/usr/bin/env python3
"""
TP-SPO 消融研究训练脚本。

对 TP-SPO 的关键组件进行消融，验证每个组件的必要性：

1. E6_ablation_no_predictive:  移除前瞻性代价 (enable_predictive_cost=False)
2. E6_ablation_no_dual_critic: 移除双头Critic (enable_dual_critic=False)
3. E6_ablation_fixed_clearance: 移除自适应安全裕度 (enable_adaptive_margin=False)
4. E6_ablation_no_gradient:     移除地形梯度感知 (enable_gradient_aware=False)

使用示例:
    python safe_rl/train_tp_spo_ablation.py --ablation-type no_predictive --timesteps 600000
    python safe_rl/train_tp_spo_ablation.py --ablation-type no_dual_critic --timesteps 600000
    python safe_rl/train_tp_spo_ablation.py --ablation-type fixed_clearance --timesteps 600000
    python safe_rl/train_tp_spo_ablation.py --ablation-type no_gradient --timesteps 600000

Author: Wang Zihao
Date: 2026-02-28
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from safe_rl.algorithms.tp_spo import TPSPO
from safe_rl.train import make_safe_env


# ============================================================================
# 消融配置
# ============================================================================

ABLATION_CONFIGS = {
    "no_predictive": {
        "name": "E6a_ablation_no_predictive",
        "description": "Remove predictive cost term",
        "params": {
            "enable_predictive_cost": False,
            "enable_dual_critic": True,
            "enable_adaptive_margin": True,
            "enable_gradient_aware": True,
        }
    },
    "no_dual_critic": {
        "name": "E6b_ablation_no_dual_critic",
        "description": "Remove dual-critic (use only instant cost)",
        "params": {
            "enable_predictive_cost": True,
            "enable_dual_critic": False,
            "enable_adaptive_margin": True,
            "enable_gradient_aware": True,
        }
    },
    "fixed_clearance": {
        "name": "E6c_ablation_fixed_clearance",
        "description": "Remove adaptive safety margin (fixed clearance)",
        "params": {
            "enable_predictive_cost": True,
            "enable_dual_critic": True,
            "enable_adaptive_margin": False,
            "enable_gradient_aware": True,
        }
    },
    "no_gradient": {
        "name": "E6d_ablation_no_gradient",
        "description": "Remove terrain gradient awareness",
        "params": {
            "enable_predictive_cost": True,
            "enable_dual_critic": True,
            "enable_adaptive_margin": True,
            "enable_gradient_aware": False,
        }
    },
}


def train_ablation_model(
    ablation_type: str,
    timesteps: int = 600000,
    cost_limit: float = 0.35,
    predictive_beta: float = 0.20,
    base_safety_clearance: float = 6.0,
    lagrangian_lr: float = 0.003,
    verbose: int = 1,
    n_envs: int = 8,
) -> None:
    """
    训练消融模型。
    
    Args:
        ablation_type: 消融类型 ('no_predictive', 'no_dual_critic', etc.)
        timesteps: 训练步数
        cost_limit: 约束限制
        predictive_beta: 预测权重
        base_safety_clearance: 基础安全净空
        lagrangian_lr: 拉格朗日学习率
        verbose: 日志级别
        n_envs: 并行环境数
    """
    
    if ablation_type not in ABLATION_CONFIGS:
        raise ValueError(f"Unknown ablation type: {ablation_type}. Choose from {list(ABLATION_CONFIGS.keys())}")
    
    ablation_cfg = ABLATION_CONFIGS[ablation_type]
    exp_name = ablation_cfg["name"]
    
    print(f"\n{'='*80}")
    print(f"Ablation Study: {ablation_cfg['description']}")
    print(f"Experiment: {exp_name}")
    print(f"Ablation parameters: {ablation_cfg['params']}")
    print(f"{'='*80}\n")
    
    # 输出目录
    output_dir = f"safe_rl/results/{exp_name}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建环境
    print("Creating environments...")
    env_fns = [
        make_safe_env(
            scenario="terrain_following/curriculum_v2/level3_hard",
            seed=42,
            rank=i,
        )
        for i in range(n_envs)
    ]
    envs = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)
    
    # 加载预训练 Phase 1 PPO 模型
    ppo_path = "baselines/results/terrain_following/curriculum_v2/level3_hard_ppo_20260227_190255/final_model"
    print(f"Loading pretrained PPO from {ppo_path}...")
    ppo_model = PPO.load(ppo_path, env=envs, device="auto")
    
    # 创建 TP-SPO 模型（使用消融参数）
    print("Creating TP-SPO model with ablation parameters...")
    policy_kwargs = {'net_arch': [128, 128]}  # 匹配预训练PPO的网络架构
    model = TPSPO(
        policy="MlpPolicy",
        env=envs,
        # TP-SPO 特有参数
        cost_limit=cost_limit,
        lagrangian_lr=lagrangian_lr,
        predictive_beta=predictive_beta,
        base_safety_clearance=base_safety_clearance,
        **ablation_cfg["params"],  # 消融标志位
        # PPO 标准参数
        learning_rate=3e-4,
        n_steps=4096,
        batch_size=256,
        n_epochs=5,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.02,
        vf_coef=0.5,
        policy_kwargs=policy_kwargs,
        verbose=verbose,
        device="auto",
        tensorboard_log=f"{output_dir}/tb_logs",
    )
    
    # 从 PPO 模型复制参数
    print("Copying weights from pretrained PPO...")
    model.policy.load_state_dict(ppo_model.policy.state_dict())
    
    # 回调
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path=output_dir,
        name_prefix="checkpoint",
    )
    
    # 训练
    print(f"Training for {timesteps} steps...")
    model.learn(
        total_timesteps=timesteps,
        callback=CallbackList([checkpoint_callback]),
        log_interval=1,
    )
    
    # 保存模型
    print(f"Saving model to {output_dir}/final_model...")
    model.save(f"{output_dir}/final_model")
    
    # 标记 TP-SPO 模型
    with open(f"{output_dir}/_tpspo.pkl", "wb") as f:
        import pickle
        pickle.dump({"tpspo": True, "ablation_type": ablation_type}, f)
    
    # 保存配置
    config_dict = {
        "experiment": exp_name,
        "ablation_type": ablation_type,
        "ablation_description": ablation_cfg["description"],
        "ablation_parameters": ablation_cfg["params"],
        "training_parameters": {
            "timesteps": timesteps,
            "cost_limit": cost_limit,
            "predictive_beta": predictive_beta,
            "base_safety_clearance": base_safety_clearance,
            "lagrangian_lr": lagrangian_lr,
            "n_envs": n_envs,
        },
        "model_file": f"{output_dir}/final_model.zip",
    }
    
    with open(f"{output_dir}/config.yaml", "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False)
    
    print(f"\n✓ Training completed!")
    print(f"Output: {output_dir}")
    print(f"Config: {output_dir}/config.yaml")


def main():
    parser = argparse.ArgumentParser(
        description="TP-SPO Ablation Study Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run specific ablation
  python safe_rl/train_tp_spo_ablation.py --ablation-type no_predictive --timesteps 600000
  
  # List all ablations
  python safe_rl/train_tp_spo_ablation.py --list
        """
    )
    
    parser.add_argument(
        "--ablation-type",
        type=str,
        choices=list(ABLATION_CONFIGS.keys()),
        required=True,
        help="Which ablation to run: no_predictive, no_dual_critic, fixed_clearance, no_gradient"
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=600000,
        help="Number of training steps (default: 600000)"
    )
    parser.add_argument(
        "--cost-limit",
        type=float,
        default=0.35,
        help="Cost limit for constraint (default: 0.35)"
    )
    parser.add_argument(
        "--predictive-beta",
        type=float,
        default=0.20,
        help="Predictive weight β (default: 0.20)"
    )
    parser.add_argument(
        "--base-safety-clearance",
        type=float,
        default=6.0,
        help="Base safety clearance in meters (default: 6.0)"
    )
    parser.add_argument(
        "--lagrangian-lr",
        type=float,
        default=0.003,
        help="Lagrangian learning rate (default: 0.003)"
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=8,
        help="Number of parallel environments (default: 8)"
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=1,
        choices=[0, 1, 2],
        help="Verbosity level (default: 1)"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available ablations and exit"
    )
    
    args = parser.parse_args()
    
    if args.list:
        print("\nAvailable ablation studies:\n")
        for ablation_type, cfg in ABLATION_CONFIGS.items():
            print(f"  {ablation_type:20s} - {cfg['description']}")
            print(f"                         Parameters: {cfg['params']}\n")
        return
    
    train_ablation_model(
        ablation_type=args.ablation_type,
        timesteps=args.timesteps,
        cost_limit=args.cost_limit,
        predictive_beta=args.predictive_beta,
        base_safety_clearance=args.base_safety_clearance,
        lagrangian_lr=args.lagrangian_lr,
        verbose=args.verbose,
        n_envs=args.n_envs,
    )


if __name__ == "__main__":
    main()
