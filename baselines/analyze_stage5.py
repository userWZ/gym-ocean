#!/usr/bin/env python3
"""快速分析 Stage 5 模型的奖励分布"""
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from stable_baselines3 import PPO
import gym_ocean


def analyze_stage5():
    model_path = "baselines/results/terrain_following/curriculum/stage5_full_ppo_20260114_162747/best_model.zip"
    scenario = "terrain_following/curriculum/stage5_full"
    
    print(f"\n{'='*80}")
    print(f"Stage 5 奖励分析")
    print(f"{'='*80}")
    
    model = PPO.load(model_path)
    env = gym_ocean.make(scenario, render_mode=None)
    
    for ep in range(2):
        obs, info = env.reset(seed=42 + ep)
        
        print(f"\n--- Episode {ep+1} ---")
        
        reward_sums = defaultdict(float)
        sensor_min_readings = []
        episode_reward = 0
        done = False
        step = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step += 1
            episode_reward += reward
            
            # 收集奖励组件 (在 info['rewards'] 中)
            reward_info = info.get('rewards', {})
            for key in ['tracking', 'clearance', 'obstacle_avoidance', 'roll_stability', 'smoothness', 'energy', 'completion']:
                raw_key = f'raw_{key}'
                if raw_key in reward_info:
                    reward_sums[raw_key] += reward_info[raw_key]
            
            # 收集传感器读数 (在 info['collision'] 中或需要从环境获取)
            collision_info = info.get('collision', {})
            
            # 打印前5步和最后1步
            if step <= 5 or done:
                print(f"  Step {step:4d}: reward={reward:>8.4f}, cumulative={episode_reward:>10.2f}")
                for key in ['tracking', 'clearance', 'obstacle_avoidance']:
                    raw_key = f'raw_{key}'
                    if raw_key in reward_info:
                        print(f"           └─ {key}: {reward_info[raw_key]:.4f}")
        
        print(f"\n  📊 Episode {ep+1} 统计:")
        print(f"     总步数: {step}")
        print(f"     总奖励: {episode_reward:.2f}")
        print(f"     平均步奖励: {episode_reward/step:.4f}")
        print(f"     终止原因: {info.get('termination_reason', 'unknown')}")
        
        print(f"\n     奖励组件汇总:")
        for key, val in sorted(reward_sums.items(), key=lambda x: x[1]):
            print(f"       {key:28s}: {val:>10.2f} (平均: {val/step:>8.4f}/步)")
        
        if sensor_min_readings:
            arr = np.array(sensor_min_readings)
            print(f"\n     传感器读数分析:")
            print(f"       平均最小距离: {arr.mean():.3f}")
            print(f"       最小距离: {arr.min():.3f}")
            print(f"       危险区域 (<0.35) 比例: {(arr < 0.35).mean()*100:.1f}%")
            print(f"       接近碰撞 (<0.1) 比例: {(arr < 0.1).mean()*100:.1f}%")
    
    env.close()


if __name__ == "__main__":
    analyze_stage5()
