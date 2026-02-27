#!/usr/bin/env python3
"""测试 Stage 5 v6 模型（修复 clearance 奖励后）"""
import gym_ocean
import numpy as np
from stable_baselines3 import PPO


def main():
    print("="*60)
    print("Stage 5 v6 评估（修复 clearance 奖励后）")
    print("="*60)
    
    env = gym_ocean.make('terrain_following/curriculum/stage5_full')
    model = PPO.load('baselines/results/terrain_following/curriculum/stage5_full_ppo_20260115_221811/best_model.zip')

    stats = {'seafloor': 0, 'obstacle': 0, 'other': 0, 'success': 0, 'timeout': 0}
    all_rewards = []
    all_clearances = []
    
    for ep in range(10):
        obs, info = env.reset(seed=ep)
        total_reward = 0
        clearances = []
        
        for i in range(5000):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            if 'clearance' in info:
                clearances.append(info['clearance'])
            
            if terminated or truncated:
                collision_info = info.get('collision', {})
                if collision_info.get('seafloor_collision', False):
                    stats['seafloor'] += 1
                    reason = 'seafloor'
                elif collision_info.get('obstacle_id') is not None:
                    stats['obstacle'] += 1
                    reason = 'obstacle'
                elif info.get('success', False):
                    stats['success'] += 1
                    reason = 'success'
                elif truncated:
                    stats['timeout'] += 1
                    reason = 'timeout'
                else:
                    stats['other'] += 1
                    reason = 'other'
                
                all_rewards.append(total_reward)
                all_clearances.extend(clearances)
                
                if clearances:
                    min_clr = np.min(clearances)
                    avg_clr = np.mean(clearances)
                    danger_pct = np.sum(np.array(clearances) < 3.0) / len(clearances) * 100
                    print(f'Ep{ep+1:2d}: {i+1:4d} steps, R={total_reward:7.0f}, {reason:8s}')
                    print(f'        min_clr={min_clr:.1f}m, avg_clr={avg_clr:.1f}m, danger={danger_pct:.1f}%')
                else:
                    print(f'Ep{ep+1:2d}: {i+1:4d} steps, R={total_reward:7.0f}, {reason:8s}')
                break
    
    env.close()
    
    print('\n' + '='*60)
    print('Stage 5 v6 统计:')
    print(f'  成功: {stats["success"]}/10 ({stats["success"]*10}%)')
    print(f'  超时: {stats["timeout"]}/10 ({stats["timeout"]*10}%)')
    print(f'  海底碰撞: {stats["seafloor"]}/10 ({stats["seafloor"]*10}%)')
    print(f'  障碍物碰撞: {stats["obstacle"]}/10 ({stats["obstacle"]*10}%)')
    print(f'  其他: {stats["other"]}/10')
    print()
    print(f'平均奖励: {np.mean(all_rewards):.1f} ± {np.std(all_rewards):.1f}')
    if all_clearances:
        clr = np.array(all_clearances)
        print(f'海底间隙:')
        print(f'  平均: {np.mean(clr):.2f}m')
        print(f'  最小: {np.min(clr):.2f}m')
        print(f'  危险区(<3m)占比: {np.sum(clr<3)/len(clr)*100:.1f}%')
    print('='*60)


if __name__ == "__main__":
    main()
