#!/usr/bin/env python3
"""
Safe RL 环境和算法快速验证脚本。

运行方式:
    python safe_rl/test_safe_rl.py

验证内容:
1. SafeTerrainFollowingEnv 是否正常创建和运行
2. cost 信号是否正确返回
3. LagrangianPPO 是否能正常训练
4. CACRL Manager 是否正常工作
"""

import sys
from pathlib import Path

# 添加项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np


def test_safe_env():
    """测试 Safe 环境。"""
    print("\n" + "="*60)
    print("测试 1: SafeTerrainFollowingEnv")
    print("="*60)
    
    from gym_ocean.envs.terrain_following.safe_env import (
        SafeTerrainFollowingEnv,
        SafetyConfig,
        make_safe_env,
    )
    from gym_ocean.config import Config
    
    # 创建环境
    print("创建环境...")
    try:
        env = make_safe_env(
            scenario='terrain_following/safe_rl/stage1_loose',
            safety_config=SafetyConfig(min_clearance=10.0),
        )
        print(f"  ✅ 环境创建成功")
        print(f"  观测空间: {env.observation_space}")
        print(f"  动作空间: {env.action_space}")
    except Exception as e:
        print(f"  ❌ 环境创建失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 重置环境
    print("\n重置环境...")
    try:
        obs, info = env.reset(seed=42)
        print(f"  ✅ 重置成功")
        print(f"  观测形状: {obs.shape}")
        print(f"  安全配置: {info.get('safety_config', 'N/A')}")
    except Exception as e:
        print(f"  ❌ 重置失败: {e}")
        return False
    
    # 运行几步
    print("\n运行 10 步测试...")
    costs = []
    clearances = []
    
    for step in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        cost = info.get('cost', None)
        constraint = info.get('constraint', {})
        
        if cost is None:
            print(f"  ❌ 步骤 {step}: 未返回 cost")
            return False
        
        costs.append(cost)
        clearances.append(constraint.get('clearance', 0))
        
        if terminated or truncated:
            obs, info = env.reset()
    
    print(f"  ✅ 10 步运行成功")
    print(f"  Cost 范围: [{min(costs):.4f}, {max(costs):.4f}]")
    print(f"  Clearance 范围: [{min(clearances):.2f}m, {max(clearances):.2f}m]")
    
    # 检查约束统计
    stats = env.get_constraint_stats()
    print(f"\n约束统计:")
    print(f"  总步数: {stats['total_steps']}")
    print(f"  约束满足率: {stats['constraint_satisfaction_rate']:.2%}")
    print(f"  最小 clearance: {stats['min_clearance_recorded']:.2f}m")
    
    env.close()
    return True


def test_lagrangian_ppo():
    """测试 Lagrangian PPO。"""
    print("\n" + "="*60)
    print("测试 2: Lagrangian PPO (短训练)")
    print("="*60)
    
    from stable_baselines3.common.vec_env import DummyVecEnv
    from safe_rl.algorithms import LagrangianPPO
    from gym_ocean.envs.terrain_following.safe_env import make_safe_env, SafetyConfig
    
    # 创建向量化环境
    print("创建向量化环境 (2 envs)...")
    try:
        env_fns = [
            lambda: make_safe_env(
                'terrain_following/safe_rl/stage1_loose',
                SafetyConfig(min_clearance=10.0)
            )
            for _ in range(2)
        ]
        vec_env = DummyVecEnv(env_fns)
        print(f"  ✅ 向量化环境创建成功")
    except Exception as e:
        print(f"  ❌ 创建失败: {e}")
        return False
    
    # 创建 Lagrangian PPO
    print("\n创建 Lagrangian PPO...")
    try:
        model = LagrangianPPO(
            'MlpPolicy',
            vec_env,
            cost_limit=0.2,
            lagrangian_lr=0.01,
            n_steps=64,  # 减少步数加快测试
            batch_size=32,
            verbose=0,
        )
        print(f"  ✅ 模型创建成功")
        print(f"  Cost limit: {model.cost_limit}")
        print(f"  初始 λ: {model.lagrangian_multiplier:.4f}")
    except Exception as e:
        print(f"  ❌ 创建失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 短训练
    print("\n开始短训练 (512 步)...")
    try:
        model.learn(total_timesteps=512, progress_bar=False)
        print(f"  ✅ 训练完成")
        print(f"  最终 λ: {model.lagrangian_multiplier:.4f}")
        print(f"  平均 cost: {model._avg_cost:.4f}")
    except Exception as e:
        print(f"  ❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    vec_env.close()
    return True


def test_cacrl_manager():
    """测试 CACRL 课程管理器。"""
    print("\n" + "="*60)
    print("测试 3: CACRL 课程管理器")
    print("="*60)
    
    from safe_rl.curriculum import CACRLManager, DEFAULT_CACRL_STAGES
    
    # 创建管理器
    print("创建 CACRL 管理器...")
    manager = CACRLManager(stages=DEFAULT_CACRL_STAGES, verbose=0)
    
    print(f"  ✅ 创建成功")
    print(f"  总阶段数: {manager.total_stages}")
    print(f"  当前阶段: {manager.current_stage}")
    
    # 获取配置
    config = manager.get_current_config()
    print(f"\n当前阶段配置:")
    print(f"  名称: {config['stage_name']}")
    print(f"  地形: {config['terrain_config']}")
    print(f"  min_clearance: {config['min_clearance']}m")
    print(f"  cost_limit: {config['cost_limit']}")
    
    # 测试进阶条件
    print(f"\n测试进阶条件:")
    should_advance = manager.should_advance(
        success_rate=0.90,
        constraint_satisfaction_rate=0.95,
        episodes=100,
    )
    print(f"  成功率=90%, CSR=95%, episodes=100: {'应该进阶' if should_advance else '不应进阶'}")
    
    should_advance = manager.should_advance(
        success_rate=0.70,
        constraint_satisfaction_rate=0.95,
        episodes=100,
    )
    print(f"  成功率=70%, CSR=95%, episodes=100: {'应该进阶' if should_advance else '不应进阶'}")
    
    return True


def test_all():
    """运行所有测试。"""
    print("\n" + "="*60)
    print("🔬 Safe RL 环境验证")
    print("="*60)
    
    results = {}
    
    # 测试 1: Safe 环境
    results['safe_env'] = test_safe_env()
    
    # 测试 2: Lagrangian PPO
    results['lagrangian_ppo'] = test_lagrangian_ppo()
    
    # 测试 3: CACRL Manager
    results['cacrl_manager'] = test_cacrl_manager()
    
    # 汇总
    print("\n" + "="*60)
    print("📊 测试汇总")
    print("="*60)
    
    all_passed = True
    for name, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False
    
    if all_passed:
        print("\n🎉 所有测试通过！可以开始实验。")
    else:
        print("\n⚠️ 部分测试失败，请先修复问题。")
    
    return all_passed


if __name__ == '__main__':
    success = test_all()
    sys.exit(0 if success else 1)

