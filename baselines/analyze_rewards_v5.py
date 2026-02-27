#!/usr/bin/env python3
"""分析 Stage 5 v5 模型的奖励分量"""
import gym_ocean
import numpy as np
from stable_baselines3 import PPO


def main():
    env = gym_ocean.make('terrain_following/curriculum/stage5_full')
    model = PPO.load('baselines/results/terrain_following/curriculum/stage5_full_ppo_20260115_150652/best_model.zip')
    
    obs, info = env.reset(seed=0)
    # 打印配置信息
    if hasattr(env.unwrapped, 'config'):
        cfg = env.unwrapped.config
        print('目标高度:', cfg.task_config.get('target_altitude', 'N/A'))
        print('高度容差:', cfg.task_config.get('altitude_tolerance', 'N/A'))
    else:
        print('(无法获取配置)')
    
    # 跑一个 episode 收集奖励分量
    rewards_sum = {}
    clearances = []
    
    for i in range(2500):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        if 'rewards' in info:
            for k, v in info['rewards'].items():
                if k.startswith('raw_'):
                    key = k[4:]
                    rewards_sum[key] = rewards_sum.get(key, 0) + v
        
        # 记录 clearance
        if 'clearance' in info:
            clearances.append(info['clearance'])
        
        if terminated or truncated:
            print(f"\n终止于步骤 {i+1}")
            collision_info = info.get('collision', {})
            if collision_info.get('seafloor_collision', False):
                print("  终止原因: 海底碰撞")
            elif collision_info.get('collided', False):
                print("  终止原因: 障碍物碰撞")
            break
    
    print(f'\n奖励分量总和 ({i+1} 步):')
    for k, v in sorted(rewards_sum.items()):
        print(f'  {k}: {v:.1f}')
    
    if clearances:
        clearances = np.array(clearances)
        print(f'\n海底间隙统计:')
        print(f'  平均: {np.mean(clearances):.2f}m')
        print(f'  最小: {np.min(clearances):.2f}m')
        print(f'  最大: {np.max(clearances):.2f}m')
        print(f'  标准差: {np.std(clearances):.2f}m')
        
        # 计算危险区域（<3m）的占比
        danger_count = np.sum(clearances < 3.0)
        print(f'  危险区域(<3m): {danger_count}/{len(clearances)} ({danger_count/len(clearances)*100:.1f}%)')
    
    env.close()


if __name__ == "__main__":
    main()
