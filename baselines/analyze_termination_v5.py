#!/usr/bin/env python3
"""分析 Stage 5 v5 模型的终止原因"""

import numpy as np
import gym_ocean
from stable_baselines3 import PPO


def main():
    model_path = 'baselines/results/terrain_following/curriculum/stage5_full_ppo_20260115_150652/best_model.zip'
    scenario = 'terrain_following/curriculum/stage5_full'
    n_episodes = 10
    
    print(f"加载模型: {model_path}")
    model = PPO.load(model_path)
    
    print(f"创建环境: {scenario}")
    env = gym_ocean.make(scenario)
    
    episode_stats = []
    
    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        total_reward = 0
        step = 0
        done = False
        
        # 记录轨迹信息
        positions = []
        rewards_detail = {
            'terrain_following': [],
            'obstacle_avoidance': [],
            'stability': [],
            'progress': [],
            'efficiency': [],
        }
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1
            done = terminated or truncated
            
            # 记录位置
            if 'position' in info:
                positions.append(info['position'].copy())
            
            # 记录奖励分量
            if 'rewards' in info:
                for key in rewards_detail:
                    if f'raw_{key}' in info['rewards']:
                        rewards_detail[key].append(info['rewards'][f'raw_{key}'])
        
        # 判断终止原因
        term_reason = 'unknown'
        collision_type = None
        if info.get('collision', False):
            term_reason = 'collision'
            # 尝试获取碰撞类型
            if info.get('terrain_collision', False):
                collision_type = 'terrain'
            elif info.get('obstacle_collision', False):
                collision_type = 'obstacle'
            else:
                collision_type = 'unknown_collision_type'
        elif info.get('success', False):
            term_reason = 'success'
        elif truncated:
            term_reason = 'timeout'
        elif info.get('out_of_bounds', False):
            term_reason = 'out_of_bounds'
        elif step >= env.unwrapped._config.max_steps:
            term_reason = 'max_steps'
        else:
            term_reason = f'terminated_other'
        
        # 汇总奖励分量
        reward_summary = {}
        for key, values in rewards_detail.items():
            if values:
                reward_summary[key] = np.sum(values)
        
        collision_info = f" ({collision_type})" if collision_type else ""
        print(f"\nEpisode {ep+1}: {step} steps, reward={total_reward:.1f}, reason={term_reason}{collision_info}")
        if reward_summary:
            print(f"  奖励分量:")
            for key, val in reward_summary.items():
                print(f"    {key}: {val:.1f}")
        
        if positions:
            pos = np.array(positions)
            print(f"  位置范围: x=[{pos[:,0].min():.0f}, {pos[:,0].max():.0f}], "
                  f"y=[{pos[:,1].min():.0f}, {pos[:,1].max():.0f}], "
                  f"z=[{pos[:,2].min():.0f}, {pos[:,2].max():.0f}]")
        
        episode_stats.append({
            'steps': step, 
            'reward': total_reward, 
            'reason': term_reason,
            'reward_summary': reward_summary
        })
    
    env.close()
    
    print("\n" + "="*60)
    print("终止原因统计:")
    reasons = [s['reason'] for s in episode_stats]
    for r in set(reasons):
        count = reasons.count(r)
        print(f"  {r}: {count} ({count/len(reasons)*100:.0f}%)")
    
    print("\n平均奖励分量:")
    for key in rewards_detail:
        values = [s['reward_summary'].get(key, 0) for s in episode_stats if s['reward_summary']]
        if values:
            print(f"  {key}: {np.mean(values):.1f} ± {np.std(values):.1f}")


if __name__ == "__main__":
    main()
