#!/usr/bin/env python3
"""测试 Stage 4 v6 模型（修复 clearance 奖励后）"""
import gym_ocean
import numpy as np
from stable_baselines3 import PPO


def main():
    print("="*60)
    print("Stage 4 v6 评估（修复 clearance 奖励后）")
    print("="*60)
    
    env = gym_ocean.make('terrain_following/curriculum/stage4_obstacles')
    model = PPO.load('baselines/results/terrain_following/curriculum/stage4_obstacles_ppo_20260115_221142/best_model.zip')

    stats = {'seafloor': 0, 'obstacle': 0, 'other': 0, 'success': 0, 'timeout': 0}
    
    for ep in range(5):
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
                
                if clearances:
                    min_clr = np.min(clearances)
                    avg_clr = np.mean(clearances)
                    danger_pct = np.sum(np.array(clearances) < 3.0) / len(clearances) * 100
                    print(f'Ep{ep+1}: {i+1} steps, R={total_reward:.0f}, {reason}')
                    print(f'       min_clr={min_clr:.1f}m, avg_clr={avg_clr:.1f}m, danger_zone={danger_pct:.1f}%')
                else:
                    print(f'Ep{ep+1}: {i+1} steps, R={total_reward:.0f}, {reason}')
                break
    
    env.close()
    print('\n' + '='*60)
    print('Stage 4 v6 统计:', stats)
    print('='*60)


if __name__ == "__main__":
    main()
