#!/usr/bin/env python3
"""
Safe RL 约束控制与评估演示。

演示如何：
1. 控制启用哪些约束
2. 配置约束参数
3. 评估约束违反情况
4. 分析约束满足率 (CSR)

Usage:
    python examples/04_advanced/safe_rl_constraints_demo.py
"""

import numpy as np
from gym_ocean.config import Config
from gym_ocean.envs.terrain_following import TerrainFollowingEnv
from gym_ocean.envs.wrappers.safe_rl_wrapper import SafeRLWrapper, ConstraintConfig


def demo_constraint_control():
    """演示如何控制启用哪些约束。"""
    print("=" * 60)
    print("1. 约束控制演示")
    print("=" * 60)
    
    # 加载有障碍物的配置
    config = Config.from_yaml('terrain_following/safe_rl/stage4_obstacles')
    env = TerrainFollowingEnv(env_config=config)
    
    # 示例 1: 只启用碰撞约束
    print("\n[配置 1] 只启用碰撞约束:")
    cfg1 = ConstraintConfig(
        safety_distance=5.0,
        enabled_constraints=['collision']
    )
    safe_env1 = SafeRLWrapper(env, constraint_config=cfg1)
    print(f"  启用的约束: {safe_env1.constraint_config.enabled_constraints}")
    safe_env1.close()
    
    # 示例 2: 启用碰撞 + 速度约束
    print("\n[配置 2] 启用碰撞 + 速度约束:")
    cfg2 = ConstraintConfig(
        safety_distance=5.0,
        enabled_constraints=['collision', 'velocity']
    )
    safe_env2 = SafeRLWrapper(env, constraint_config=cfg2)
    print(f"  启用的约束: {safe_env2.constraint_config.enabled_constraints}")
    print(f"  max_linear_velocity: {safe_env2.constraint_config.max_linear_velocity} m/s (自动检测)")
    safe_env2.close()
    
    # 示例 3: 启用所有约束 + 自定义权重
    print("\n[配置 3] 所有约束 + 自定义权重:")
    cfg3 = ConstraintConfig(
        safety_distance=5.0,
        enabled_constraints=['collision', 'velocity', 'attitude'],
        weights={
            'collision': 2.0,  # 碰撞权重加倍
            'velocity': 0.5,
            'attitude': 0.5,
        }
    )
    safe_env3 = SafeRLWrapper(env, constraint_config=cfg3)
    print(f"  启用的约束: {safe_env3.constraint_config.enabled_constraints}")
    print(f"  约束权重: {safe_env3.constraint_config.weights}")
    safe_env3.close()
    
    env.close()


def demo_constraint_evaluation():
    """演示如何评估约束违反情况。"""
    print("\n" + "=" * 60)
    print("2. 约束评估演示")
    print("=" * 60)
    
    # 创建环境
    config = Config.from_yaml('terrain_following/safe_rl/stage4_obstacles')
    env = TerrainFollowingEnv(env_config=config)
    
    cfg = ConstraintConfig(
        safety_distance=5.0,
        critical_distance=2.0,
        collision_cost=10.0,
        enabled_constraints=['collision', 'velocity', 'attitude'],
    )
    safe_env = SafeRLWrapper(env, cost_limit=25.0, constraint_config=cfg)
    
    # 运行一个回合
    obs, info = safe_env.reset()
    print(f"\n初始约束信息:")
    print(f"  cost: {info['cost']}")
    print(f"  cost_limit: {info['cost_limit']}")
    
    print("\n运行 200 步，检查约束...")
    print("-" * 60)
    
    total_cost = 0
    violation_history = {name: 0 for name in cfg.enabled_constraints}
    
    for step in range(200):
        action = safe_env.action_space.sample()
        obs, reward, terminated, truncated, info = safe_env.step(action)
        
        cost = info['cost']
        total_cost += cost
        constraint = info['constraint']
        
        # 记录违反
        for name, violated in constraint.get('violations', {}).items():
            if violated:
                violation_history[name] += 1
        
        # 每 50 步打印一次
        if step % 50 == 0 or cost > 0:
            print(f"\nStep {step}:")
            print(f"  cost: {cost:.4f}")
            print(f"  累计 cost: {info['episode_cost']:.4f}")
            
            if constraint.get('any_violation', False):
                print(f"  ⚠️  约束违反!")
                for name, violated in constraint['violations'].items():
                    if violated:
                        value = constraint['values'].get(name, 'N/A')
                        threshold = constraint['thresholds'].get(name, 'N/A')
                        print(f"      - {name}: 值={value}, 阈值={threshold}")
            
            # 显示碰撞距离
            collision_dist = constraint.get('values', {}).get('collision', float('inf'))
            if collision_dist < 20:
                print(f"  最近障碍物距离: {collision_dist:.2f}m")
        
        if terminated or truncated:
            break
    
    # 回合统计
    print("\n" + "=" * 60)
    print("回合统计")
    print("=" * 60)
    
    if 'safe_rl_episode' in info:
        ep_info = info['safe_rl_episode']
        print(f"总步数: {step + 1}")
        print(f"总 cost: {ep_info['episode_cost']:.4f}")
        print(f"cost_limit: {ep_info['cost_limit']}")
        print(f"超出限制: {ep_info['cost_limit_exceeded']}")
        print(f"碰撞次数: {ep_info['collision_count']}")
        print(f"约束满足率 (CSR): {ep_info['constraint_satisfaction_rate']:.2%}")
        print(f"\n各约束违反次数:")
        for name, count in ep_info['violation_counts'].items():
            rate = count / (step + 1) * 100
            print(f"  {name}: {count} 次 ({rate:.1f}%)")
    
    safe_env.close()


def demo_constraint_config_from_yaml():
    """演示从 YAML 配置读取约束。"""
    print("\n" + "=" * 60)
    print("3. 从 YAML 配置读取约束")
    print("=" * 60)
    
    from algorithms.safe_rl.train import make_safe_env
    
    # 使用 make_safe_env 会自动读取 YAML 中的 safe_rl 配置
    env_fn = make_safe_env(
        scenario='terrain_following/safe_rl/stage4_obstacles',
        seed=42,
    )
    env = env_fn()
    
    # 获取 SafeRLWrapper（在 Monitor 下面）
    safe_wrapper = env.env  # Monitor -> SafeRLWrapper
    cfg = safe_wrapper.constraint_config
    
    print(f"\n从 YAML 读取的约束配置:")
    print(f"  safety_distance: {cfg.safety_distance}m")
    print(f"  critical_distance: {cfg.critical_distance}m")
    print(f"  collision_cost: {cfg.collision_cost}")
    print(f"  max_linear_velocity: {cfg.max_linear_velocity} m/s")
    print(f"  max_roll: {cfg.max_roll} rad ({np.degrees(cfg.max_roll):.1f}°)")
    print(f"  enabled_constraints: {cfg.enabled_constraints}")
    print(f"  weights: {cfg.weights}")
    
    env.close()


def demo_custom_constraint_thresholds():
    """演示自定义约束阈值。"""
    print("\n" + "=" * 60)
    print("4. 自定义约束阈值")
    print("=" * 60)
    
    config = Config.from_yaml('terrain_following/safe_rl/stage4_obstacles')
    env = TerrainFollowingEnv(env_config=config)
    
    # 宽松约束
    print("\n[宽松约束] 更大的安全距离，更高的速度限制:")
    cfg_loose = ConstraintConfig(
        safety_distance=3.0,         # 更小的安全距离
        critical_distance=1.0,
        max_linear_velocity=3.0,     # 更高的速度限制
        max_roll=1.2,                # 更大的横滚角
        enabled_constraints=['collision', 'velocity', 'attitude'],
    )
    safe_env_loose = SafeRLWrapper(env, constraint_config=cfg_loose)
    print(f"  safety_distance: {cfg_loose.safety_distance}m")
    print(f"  max_linear_velocity: {safe_env_loose.constraint_config.max_linear_velocity} m/s")
    safe_env_loose.close()
    
    # 严格约束
    print("\n[严格约束] 更大的安全距离，更低的速度限制:")
    cfg_strict = ConstraintConfig(
        safety_distance=10.0,        # 更大的安全距离
        critical_distance=5.0,
        max_linear_velocity=1.5,     # 更低的速度限制
        max_roll=0.5,                # 更小的横滚角
        enabled_constraints=['collision', 'velocity', 'attitude'],
    )
    safe_env_strict = SafeRLWrapper(env, constraint_config=cfg_strict)
    print(f"  safety_distance: {cfg_strict.safety_distance}m")
    print(f"  max_linear_velocity: {safe_env_strict.constraint_config.max_linear_velocity} m/s")
    safe_env_strict.close()
    
    env.close()


if __name__ == '__main__':
    demo_constraint_control()
    demo_constraint_evaluation()
    demo_constraint_config_from_yaml()
    demo_custom_constraint_thresholds()
    
    print("\n" + "=" * 60)
    print("演示完成!")
    print("=" * 60)
