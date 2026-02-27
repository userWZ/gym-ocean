#!/usr/bin/env python3
"""
评估修复后的 Stage 1 模型
比较原始模型 vs 修复后模型
"""

import os
import sys
import glob
import yaml
import numpy as np

# 添加项目根目录
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from stable_baselines3 import PPO
import gym_ocean


def evaluate_model(model_path: str, scenario: str, n_episodes: int = 10):
    """评估模型性能，返回详细的奖励分解"""
    
    # 创建环境（使用 gym_ocean.make）
    env = gym_ocean.make(scenario)
    
    # 加载模型
    model = PPO.load(model_path)
    
    results = {
        'total_rewards': [],
        'tracking_rewards': [],
        'clearance_rewards': [],
        'episode_lengths': [],
        'success': [],
        'termination_reasons': []
    }
    
    for ep in range(n_episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0
        tracking_sum = 0
        clearance_sum = 0
        step_count = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            total_reward += reward
            step_count += 1
            
            # 尝试提取奖励组件
            if 'reward_info' in info:
                if 'tracking' in info['reward_info']:
                    tracking_sum += info['reward_info']['tracking']
                if 'clearance' in info['reward_info']:
                    clearance_sum += info['reward_info']['clearance']
        
        results['total_rewards'].append(total_reward)
        results['tracking_rewards'].append(tracking_sum)
        results['clearance_rewards'].append(clearance_sum)
        results['episode_lengths'].append(step_count)
        
        # 检查成功/失败
        termination_reason = info.get('termination_reason', 'unknown')
        results['termination_reasons'].append(termination_reason)
        results['success'].append(termination_reason in ['success', 'reached_goal', 'completed'])
        
        print(f"  Episode {ep+1}: reward={total_reward:.1f}, len={step_count}, term={termination_reason}")
    
    env.close()
    return results


def main():
    # 查找最新的修复后模型
    fix_results_dir = "/Users/wangzihao/Projects/gym_ocean/baselines/results/terrain_following/curriculum"
    fix_dirs = glob.glob(os.path.join(fix_results_dir, "stage1_basic_ppo_20260113_*"))
    
    if fix_dirs:
        latest_fix_dir = max(fix_dirs, key=os.path.getmtime)
        fix_model_path = os.path.join(latest_fix_dir, "best_model.zip")
        print(f"\n找到修复后模型: {fix_model_path}")
    else:
        print("未找到修复后的模型，请等待训练完成")
        return
    
    # 查找原始模型
    orig_dirs = glob.glob(os.path.join(fix_results_dir, "stage1_basic_ppo_20260112_*"))
    if orig_dirs:
        orig_dir = max(orig_dirs, key=os.path.getmtime)
        orig_model_path = os.path.join(orig_dir, "best_model.zip")
        print(f"找到原始模型: {orig_model_path}")
    else:
        orig_model_path = None
        print("未找到原始模型")
    
    # 场景名称（用于 gym_ocean.make）
    scenario = "terrain_following/curriculum/stage1_basic"
    
    print("\n" + "="*60)
    print("评估修复后的 Stage 1 模型")
    print("="*60)
    
    if os.path.exists(fix_model_path):
        print(f"\n正在评估修复后模型...")
        fix_results = evaluate_model(fix_model_path, scenario, n_episodes=10)
        
        print(f"\n修复后模型结果:")
        print(f"  平均奖励: {np.mean(fix_results['total_rewards']):.2f} ± {np.std(fix_results['total_rewards']):.2f}")
        print(f"  平均长度: {np.mean(fix_results['episode_lengths']):.0f}")
        print(f"  成功率: {sum(fix_results['success'])/len(fix_results['success'])*100:.0f}%")
        print(f"  终止原因: {dict(zip(*np.unique(fix_results['termination_reasons'], return_counts=True)))}")
    else:
        print(f"修复后模型不存在，请等待训练完成")
    
    # 如果有原始模型，也进行比较
    if orig_model_path and os.path.exists(orig_model_path):
        print("\n" + "-"*60)
        print("评估原始 Stage 1 模型 (作为对比)")
        print("-"*60)
        
        # 使用相同场景评估原始模型
        orig_results = evaluate_model(orig_model_path, scenario, n_episodes=10)
        
        print(f"\n原始模型结果:")
        print(f"  平均奖励: {np.mean(orig_results['total_rewards']):.2f} ± {np.std(orig_results['total_rewards']):.2f}")
        print(f"  平均长度: {np.mean(orig_results['episode_lengths']):.0f}")
        print(f"  成功率: {sum(orig_results['success'])/len(orig_results['success'])*100:.0f}%")
        print(f"  终止原因: {dict(zip(*np.unique(orig_results['termination_reasons'], return_counts=True)))}")
        
        # 比较
        print("\n" + "="*60)
        print("改进对比")
        print("="*60)
        if os.path.exists(fix_model_path):
            fix_mean = np.mean(fix_results['total_rewards'])
            orig_mean = np.mean(orig_results['total_rewards'])
            improvement = fix_mean - orig_mean
            print(f"奖励提升: {improvement:+.2f} ({orig_mean:.2f} -> {fix_mean:.2f})")
            print(f"成功率提升: {(sum(fix_results['success'])/len(fix_results['success']) - sum(orig_results['success'])/len(orig_results['success']))*100:+.0f}%")


if __name__ == "__main__":
    main()
