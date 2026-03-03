#!/usr/bin/env python3
"""
v2 地形跟踪环境冒烟测试。

验证 v2 改动后环境能否正常运行：
- 观测空间维度正确（28 维）
- 奖励组件正常计算
- 碰撞缓冲机制正常
- 终止条件正常
"""

import sys
from pathlib import Path

# Add project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import gym_ocean


def test_env_creation():
    """测试环境创建。"""
    print("=" * 60)
    print("测试 1: 环境创建")
    print("=" * 60)
    
    env = gym_ocean.make('terrain_following/curriculum_v2/level1_basic')
    print(f"✅ 环境创建成功")
    print(f"   观测空间: {env.observation_space.shape}")
    print(f"   动作空间: {env.action_space.shape}")
    
    expected_obs_dim = 28  # 9+3+2+10+2+1+1
    actual_dim = env.observation_space.shape[0]
    assert actual_dim == expected_obs_dim, \
        f"观测维度错误: 期望 {expected_obs_dim}, 实际 {actual_dim}"
    print(f"   ✅ 观测维度正确: {actual_dim}")
    
    env.close()
    return True


def test_reset_and_step():
    """测试 reset 和 step。"""
    print("\n" + "=" * 60)
    print("测试 2: Reset + Step")
    print("=" * 60)
    
    env = gym_ocean.make('terrain_following/curriculum_v2/level1_basic')
    obs, info = env.reset(seed=42)
    
    print(f"✅ Reset 成功")
    print(f"   初始观测: shape={obs.shape}, range=[{obs.min():.3f}, {obs.max():.3f}]")
    
    # 运行 100 步
    total_reward = 0.0
    for step in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if terminated or truncated:
            print(f"   Episode 在第 {step+1} 步结束 (terminated={terminated}, truncated={truncated})")
            break
    
    print(f"✅ 100 步执行成功")
    print(f"   总奖励: {total_reward:.2f}")
    print(f"   最终观测: shape={obs.shape}, range=[{obs.min():.3f}, {obs.max():.3f}]")
    
    # 检查奖励组件
    if 'rewards' in info:
        print(f"   奖励组件:")
        for key, val in info['rewards'].items():
            if key.startswith('raw_') or key == 'total':
                print(f"     {key}: {val:.4f}")
    
    env.close()
    return True


def test_terrain_profile():
    """测试前视地形剖面观测。"""
    print("\n" + "=" * 60)
    print("测试 3: 前视地形剖面")
    print("=" * 60)
    
    env = gym_ocean.make('terrain_following/curriculum_v2/level2_moderate')
    obs, info = env.reset(seed=42)
    
    # 提取地形剖面部分 (index 14-23, 即 9+3+2 之后的 10 维)
    terrain_start = 14  # 9 + 3 + 2
    terrain_end = terrain_start + 10
    terrain_profile = obs[terrain_start:terrain_end]
    
    print(f"✅ 地形剖面观测:")
    print(f"   维度: {terrain_profile.shape}")
    print(f"   值: {terrain_profile}")
    print(f"   范围: [{terrain_profile.min():.3f}, {terrain_profile.max():.3f}]")
    
    # Level 2 有岩石，地形应有变化
    has_variation = np.std(terrain_profile) > 0.001
    print(f"   地形变化: {'✅ 有变化' if has_variation else '⚠️ 无变化（可能是平坦区域）'}")
    
    env.close()
    return True


def test_collision_buffer():
    """测试碰撞缓冲机制。"""
    print("\n" + "=" * 60)
    print("测试 4: 碰撞缓冲机制")
    print("=" * 60)
    
    env = gym_ocean.make('terrain_following/curriculum_v2/level1_basic')
    obs, info = env.reset(seed=42)
    
    # 连续运行直到 episode 结束
    max_steps = 500
    collision_count = 0
    
    for step in range(max_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        # 检查碰撞
        if 'collision' in info:
            if info['collision'].get('collided', False) or info['collision'].get('seafloor_collision', False):
                collision_count += 1
                print(f"   碰撞 #{collision_count} 在步骤 {step+1}")
        
        if terminated or truncated:
            print(f"   Episode 在第 {step+1} 步结束")
            break
    
    print(f"✅ 碰撞缓冲测试完成")
    print(f"   碰撞次数: {collision_count}")
    
    env.close()
    return True


def test_all_levels():
    """测试所有 Level 配置。"""
    print("\n" + "=" * 60)
    print("测试 5: 所有 Level 配置")
    print("=" * 60)
    
    levels = [
        'terrain_following/curriculum_v2/level1_basic',
        'terrain_following/curriculum_v2/level2_moderate',
        'terrain_following/curriculum_v2/level3_hard',
    ]
    
    for level_name in levels:
        try:
            env = gym_ocean.make(level_name)
            obs, info = env.reset(seed=42)
            
            # 运行 10 步
            for _ in range(10):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            
            print(f"✅ {level_name}: obs={obs.shape}, ok")
            env.close()
        except Exception as e:
            print(f"❌ {level_name}: {e}")
            return False
    
    return True


def main():
    print("=" * 60)
    print("  地形跟踪 v2 冒烟测试")
    print("=" * 60)
    
    tests = [
        ("环境创建", test_env_creation),
        ("Reset + Step", test_reset_and_step),
        ("前视地形剖面", test_terrain_profile),
        ("碰撞缓冲", test_collision_buffer),
        ("所有 Level", test_all_levels),
    ]
    
    results = []
    for name, test_fn in tests:
        try:
            success = test_fn()
            results.append((name, success))
        except Exception as e:
            print(f"\n❌ {name} 失败: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
    
    print("\n" + "=" * 60)
    print("  测试结果汇总")
    print("=" * 60)
    for name, success in results:
        status = "✅" if success else "❌"
        print(f"  {status} {name}")
    
    all_passed = all(s for _, s in results)
    print(f"\n{'✅ 全部通过！' if all_passed else '❌ 存在失败'}")
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
