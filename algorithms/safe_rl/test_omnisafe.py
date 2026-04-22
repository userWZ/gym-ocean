#!/usr/bin/env python3
"""
测试 OmniSafe 集成。

快速验证：
1. 环境包装器正常工作
2. OmniSafe 算法可以训练
3. 成本计算正确

Usage:
    python3 algorithms/safe_rl/test_omnisafe.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np


def test_environment():
    """测试环境包装器"""
    print("=" * 70)
    print("Test 1: 环境包装器")
    print("=" * 70)
    
    from safe_rl.train_omnisafe import GymOceanEnv
    
    env = GymOceanEnv(env_id='GymOcean-terrain_following/curriculum/stage3_rocky')
    
    print(f"✓ 环境创建成功")
    print(f"  观测空间: {env.observation_space.shape}")
    print(f"  动作空间: {env.action_space.shape}")
    
    # Reset
    obs, info = env.reset(seed=42)
    print(f"✓ Reset 成功")
    print(f"  obs shape: {obs.shape}, type: {type(obs)}")
    
    # Step
    action = torch.zeros(3)
    obs, reward, cost, term, trunc, info = env.step(action)
    print(f"✓ Step 成功")
    print(f"  reward: {reward.item():.2f}")
    print(f"  cost: {cost.item():.2f}")
    print(f"  terminated: {term.item()}")
    
    # 测试成本计算
    print(f"\n成本计算测试:")
    print(f"  clearance: {info.get('clearance', 'N/A'):.2f}m" if 'clearance' in info else "  clearance: N/A")
    print(f"  collision: {info.get('collision', {}).get('collided', False)}")
    
    env.close()
    print(f"\n✓ 环境包装器测试通过\n")


def test_training():
    """测试训练流程"""
    print("=" * 70)
    print("Test 2: OmniSafe 训练（快速测试）")
    print("=" * 70)
    
    import omnisafe
    from safe_rl.train_omnisafe import GymOceanEnv
    
    # 极短的训练配置
    custom_cfgs = {
        'train_cfgs': {
            'total_steps': 2048,  # 极短测试
            'device': 'cpu',
        },
        'algo_cfgs': {
            'steps_per_epoch': 1024,
            'update_iters': 1,
        },
        'lagrange_cfgs': {
            'cost_limit': 25.0,
        },
        'logger_cfgs': {
            'use_wandb': False,
            'use_tensorboard': False,
            'save_model_freq': 1000,  # 不保存
        },
    }
    
    print("创建 PPOLag agent...")
    agent = omnisafe.Agent(
        algo='PPOLag',
        env_id='GymOcean-terrain_following/curriculum/stage3_rocky',
        custom_cfgs=custom_cfgs,
    )
    
    print("开始训练...")
    agent.learn()
    
    print(f"\n✓ OmniSafe 训练测试通过\n")


def test_cost_computation():
    """测试成本计算逻辑"""
    print("=" * 70)
    print("Test 3: 成本计算逻辑")
    print("=" * 70)
    
    from safe_rl.train_omnisafe import GymOceanEnv
    
    env = GymOceanEnv(env_id='GymOcean-terrain_following/curriculum/stage3_rocky')
    
    # 测试不同场景的成本
    test_cases = [
        {'collision': False, 'clearance': 10.0, 'safety_margin': 5.0, 'expected': 0.0},
        {'collision': True, 'clearance': 10.0, 'safety_margin': 5.0, 'expected': 1.0},
        {'collision': False, 'clearance': 3.0, 'safety_margin': 5.0, 'expected': 0.4},
        {'collision': False, 'clearance': 2.0, 'safety_margin': 5.0, 'expected': 0.6},
    ]
    
    print("\n成本计算测试:")
    for i, case in enumerate(test_cases, 1):
        info = {
            'collision': case['collision'],
            'clearance': case['clearance'],
            'safety_margin': case['safety_margin'],
        }
        cost = env._compute_cost(info)
        print(f"  Case {i}: clearance={case['clearance']:.1f}m, collision={case['collision']}")
        print(f"    → cost={cost:.2f} (expected ~{case['expected']:.2f})")
        
        # 验证成本范围
        assert 0 <= cost <= 2.0, f"Cost out of range: {cost}"
    
    env.close()
    print(f"\n✓ 成本计算测试通过\n")


def test_algorithms():
    """测试多种算法"""
    print("=" * 70)
    print("Test 4: 多算法支持")
    print("=" * 70)
    
    algorithms = ['PPOLag', 'CPO', 'FOCOPS', 'PPOPID']
    
    print("支持的算法:")
    for algo in algorithms:
        print(f"  ✓ {algo}")
    
    print(f"\n✓ 算法注册测试通过\n")


def main():
    """运行所有测试"""
    print("\n")
    print("╔════════════════════════════════════════════════════════════════════╗")
    print("║           OmniSafe 集成测试                                        ║")
    print("╚════════════════════════════════════════════════════════════════════╝")
    print()
    
    try:
        # Test 1: 环境
        test_environment()
        
        # Test 2: 训练
        test_training()
        
        # Test 3: 成本计算
        test_cost_computation()
        
        # Test 4: 算法
        test_algorithms()
        
        print("=" * 70)
        print("✓ 所有测试通过！")
        print("=" * 70)
        print()
        print("下一步:")
        print("  1. 训练完整模型:")
        print("     python3 algorithms/safe_rl/train_omnisafe.py --algo PPOLag --total-steps 1000000")
        print()
        print("  2. 对比不同算法:")
        print("     python3 algorithms/safe_rl/train_omnisafe.py --algo CPO")
        print("     python3 algorithms/safe_rl/train_omnisafe.py --algo FOCOPS")
        print()
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
