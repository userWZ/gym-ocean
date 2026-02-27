#!/usr/bin/env python3
"""
详细分析各阶段的奖励组成和终止原因

运行方式：
    python baselines/analyze_rewards.py
"""

import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
import gym_ocean


def analyze_rewards_detailed(model_path: str, scenario: str, n_episodes: int = 3, seed: int = 42):
    """详细分析单个阶段的奖励组成"""
    
    print(f"\n{'='*80}")
    print(f"详细分析: {scenario}")
    print(f"模型: {Path(model_path).parent.name}")
    print(f"{'='*80}")
    
    model = PPO.load(model_path)
    env = gym_ocean.make(scenario, render_mode=None)
    
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        
        print(f"\n--- Episode {ep+1} ---")
        
        # 收集奖励统计
        reward_sums = defaultdict(float)
        reward_counts = 0
        step_rewards = []
        clearances = []
        cross_track_errors = []
        
        episode_reward = 0
        done = False
        step = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            step += 1
            step_rewards.append(reward)
            
            # 收集奖励组件
            rewards_info = info.get('rewards', {})
            for key, value in rewards_info.items():
                if isinstance(value, (int, float)):
                    reward_sums[key] += value
            reward_counts += 1
            
            # 收集状态信息
            if hasattr(env, 'unwrapped'):
                unwrapped = env.unwrapped
                if hasattr(unwrapped, '_last_state_dict'):
                    state = unwrapped._last_state_dict
                    clearances.append(state.get('clearance', 0))
                    cross_track_errors.append(state.get('cross_track_error', 0))
            
            done = terminated or truncated
            
            # 打印前几步和最后几步的奖励
            if step <= 5 or (done and step > 5):
                if step == 6:
                    print(f"  ... (省略中间 {step-5} 步)")
                print(f"  Step {step:4d}: reward={reward:8.4f}, cumulative={episode_reward:8.2f}")
                for key, value in rewards_info.items():
                    if isinstance(value, (int, float)) and abs(value) > 0.001:
                        print(f"           └─ {key}: {value:.4f}")
        
        # 获取终止信息
        termination = info.get('termination', {})
        reason = termination.get('reason', 'unknown')
        details = termination.get('details', {})
        
        print(f"\n  📊 Episode {ep+1} 统计:")
        print(f"     总步数: {step}")
        print(f"     总奖励: {episode_reward:.2f}")
        print(f"     平均步奖励: {episode_reward/step:.4f}")
        print(f"     终止原因: {reason}")
        
        if details:
            print(f"     终止详情:")
            for key, value in details.items():
                if isinstance(value, (int, float)):
                    print(f"       └─ {key}: {value:.4f}")
        
        # 打印各奖励组件汇总
        print(f"\n     奖励组件汇总 (总计):")
        for key, total in sorted(reward_sums.items(), key=lambda x: abs(x[1]), reverse=True):
            avg = total / reward_counts if reward_counts > 0 else 0
            print(f"       {key:25s}: {total:10.2f} (平均: {avg:8.4f}/步)")
        
        # 打印 clearance 和误差统计
        if clearances:
            print(f"\n     Clearance 统计:")
            print(f"       平均: {np.mean(clearances):.2f} m")
            print(f"       范围: [{np.min(clearances):.2f}, {np.max(clearances):.2f}] m")
        
        if cross_track_errors:
            print(f"     Cross-track 误差:")
            print(f"       平均: {np.mean(cross_track_errors):.2f} m")
            print(f"       范围: [{np.min(cross_track_errors):.2f}, {np.max(cross_track_errors):.2f}] m")
        
        # 分析奖励变化趋势
        if len(step_rewards) > 10:
            first_10 = np.mean(step_rewards[:10])
            last_10 = np.mean(step_rewards[-10:])
            print(f"\n     奖励趋势:")
            print(f"       前10步平均: {first_10:.4f}")
            print(f"       后10步平均: {last_10:.4f}")
            print(f"       趋势: {'📈 上升' if last_10 > first_10 else '📉 下降'}")
    
    env.close()


def main():
    base_path = project_root / "baselines" / "results" / "terrain_following" / "curriculum"
    
    # 只分析 Stage 1 和 Stage 3 对比
    stages = [
        ("stage1_basic_ppo_20260112_230613", "terrain_following/curriculum/stage1_basic"),
        ("stage3_rocky_ppo_20260112_231056", "terrain_following/curriculum/stage3_rocky"),
    ]
    
    print("=" * 80)
    print("🔬 奖励组成详细分析")
    print("=" * 80)
    print("\n比较 Stage 1（失败）vs Stage 3（成功）的奖励差异")
    
    for folder, scenario in stages:
        model_path = base_path / folder / "best_model.zip"
        if model_path.exists():
            analyze_rewards_detailed(str(model_path), scenario, n_episodes=2)
        else:
            print(f"\n⚠️ 模型不存在: {model_path}")


if __name__ == "__main__":
    main()
