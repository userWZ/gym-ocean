#!/usr/bin/env python3
"""验证地形跟踪课程阶段配置"""
import gym_ocean


def main():
    scenarios = [
        'terrain_following/curriculum/stage1_basic',
        'terrain_following/curriculum/stage2_slope',
        'terrain_following/curriculum/stage3_rocky',
        'terrain_following/curriculum/stage4_complex',
        'terrain_following/curriculum/stage5_full',
    ]
    
    print('地形跟踪课程阶段验证:')
    print('='*70)
    
    for i, scenario in enumerate(scenarios, 1):
        try:
            env = gym_ocean.make(scenario)
            obs, _ = env.reset(seed=0)
            
            # 简单验证环境可以运行
            for _ in range(5):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
            
            print(f'Stage {i}: {scenario.split("/")[-1]} ✓')
            print(f'  观测维度: {obs.shape}, 单步奖励: {reward:.2f}')
            
            # 检查是否有 obstacle_avoidance 在加权奖励中
            rewards = info.get('reward_terms', {})
            has_obstacle = 'weighted_obstacle_avoidance' in rewards and rewards.get('weighted_obstacle_avoidance', 0) != 0
            if has_obstacle:
                print(f'  警告: 仍有障碍物避障奖励!')
            else:
                print(f'  ✓ 无独立障碍物奖励')
            
            env.close()
        except Exception as e:
            print(f'Stage {i}: 错误 - {e}')
        print()
    
    print('='*70)
    print('设计理念: 地形跟踪任务中，挑战来自地形本身（山丘、岩石）')
    print('         而不是独立的悬浮障碍物')


if __name__ == "__main__":
    main()
