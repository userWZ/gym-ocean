#!/usr/bin/env python3
"""分析碰撞详情"""
import gym_ocean
import numpy as np
from stable_baselines3 import PPO


def main():
    env = gym_ocean.make('terrain_following/curriculum/stage5_full')
    model = PPO.load('baselines/results/terrain_following/curriculum/stage5_full_ppo_20260115_150652/best_model.zip')

    stats = {'seafloor': 0, 'obstacle': 0, 'other': 0, 'success': 0, 'timeout': 0}
    
    for ep in range(5):
        obs, info = env.reset(seed=ep)
        total_reward = 0
        
        for i in range(5000):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                collision_info = info.get('collision', {})
                term_info = info.get('termination', {})
                
                collided = collision_info.get('collided', False)
                seafloor = collision_info.get('seafloor_collision', False)
                obstacle_id = collision_info.get('obstacle_id', None)
                closest = collision_info.get('closest_distance', None)
                clearance = collision_info.get('seafloor_clearance', None)
                
                if seafloor:
                    stats['seafloor'] += 1
                    reason = 'seafloor_collision'
                elif obstacle_id is not None:
                    stats['obstacle'] += 1
                    reason = f'obstacle_collision (id={obstacle_id})'
                elif truncated:
                    stats['timeout'] += 1
                    reason = 'timeout'
                elif info.get('success', False):
                    stats['success'] += 1
                    reason = 'success'
                else:
                    stats['other'] += 1
                    reason = f'other (term={terminated})'
                
                print(f"Ep{ep+1}: {i+1} steps, R={total_reward:.0f}, {reason}")
                if closest is not None:
                    print(f"       closest_obs={closest:.1f}m, seafloor_clearance={clearance:.1f}m")
                break
    
    env.close()
    
    print("\n统计:")
    for k, v in stats.items():
        if v > 0:
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
