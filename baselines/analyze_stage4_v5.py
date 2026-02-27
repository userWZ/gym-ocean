#!/usr/bin/env python3
"""使用修复后的奖励函数分析 Stage 4 环境"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import gym_ocean


def analyze_env():
    scenario = "terrain_following/curriculum/stage4_obstacles"
    
    print(f"\n{'='*80}")
    print(f"Stage 4 环境分析（修复后的奖励函数）")
    print(f"{'='*80}")
    
    env = gym_ocean.make(scenario, render_mode=None)
    unwrapped = env.unwrapped
    
    obs, info = env.reset(seed=42)
    
    print(f"\n环境配置:")
    print(f"  obstacles count: {len(unwrapped.obstacles)}")
    print(f"  vehicle position: {unwrapped.vehicle.position}")
    print(f"  sonar_range: {unwrapped.sensor_system.sonar_range}")
    
    # 运行一个 episode
    done = False
    step = 0
    cumulative_reward = 0
    reward_components_sum = {}
    
    print(f"\n前 30 步的奖励分析:")
    print("-" * 100)
    
    while not done and step < 200:
        action = env.action_space.sample()  # 随机动作
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step += 1
        cumulative_reward += reward
        
        # 收集奖励组件
        reward_info = info.get('rewards', {})
        for key in ['raw_tracking', 'raw_clearance', 'raw_obstacle_avoidance', 
                    'raw_roll_stability', 'raw_smoothness', 'raw_energy']:
            if key in reward_info:
                reward_components_sum[key] = reward_components_sum.get(key, 0) + reward_info[key]
        
        if step <= 10 or step % 30 == 0 or done:
            print(f"Step {step:3d}: reward={reward:>8.4f}, cumulative={cumulative_reward:>10.2f}")
            obs_rew = reward_info.get('raw_obstacle_avoidance', 0)
            track_rew = reward_info.get('raw_tracking', 0)
            clear_rew = reward_info.get('raw_clearance', 0)
            print(f"         obs_avoid={obs_rew:.3f}, tracking={track_rew:.3f}, clearance={clear_rew:.3f}")
    
    print(f"\n{'='*80}")
    print(f"Episode 结束统计")
    print(f"{'='*80}")
    print(f"  总步数: {step}")
    print(f"  总奖励: {cumulative_reward:.2f}")
    print(f"  平均步奖励: {cumulative_reward/step:.4f}")
    print(f"  终止原因: terminated={terminated}, truncated={truncated}")
    
    if 'termination_reason' in info:
        print(f"  详细原因: {info['termination_reason']}")
    
    print(f"\n奖励组件累计:")
    for key, val in sorted(reward_components_sum.items(), key=lambda x: x[1]):
        avg = val / step
        print(f"  {key:30s}: {val:>10.2f} (平均: {avg:>8.4f}/步)")
    
    env.close()


if __name__ == "__main__":
    analyze_env()
