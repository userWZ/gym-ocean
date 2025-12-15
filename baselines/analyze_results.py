#!/usr/bin/env python3
"""
Analyze training results from curriculum learning experiments.
"""

import numpy as np
import os
import glob
from pathlib import Path

# 定义结果目录
RESULTS_DIR = Path("/home/wzh/gym-ocean/baselines/results")

# Result directories for Terrain Following experiments (December 15, 2025)
EXPERIMENTS = [
    "path_following_terrain_following_stage1_basic_ppo_20251214_235531",
    "path_following_terrain_following_stage2_slope_ppo_20251215_000952",
    "path_following_terrain_following_stage3_rocky_ppo_20251215_002601",
    "path_following_terrain_following_stage4_obstacles_ppo_20251215_004411",
    "path_following_terrain_following_stage5_full_ppo_20251215_010748",
]

LEVEL_NAMES = ["Stage 1: Basic", "Stage 2: Slope", "Stage 3: Rocky", "Stage 4: Obstacles", "Stage 5: Full"]

def load_evaluation_data(exp_name):
    """加载评估数据"""
    eval_path = RESULTS_DIR / exp_name / "logs" / "evaluations.npz"
    if eval_path.exists():
        data = np.load(eval_path)
        return {
            'timesteps': data['timesteps'],
            'results': data['results'],  # shape: (n_evals, n_eval_episodes)
            'ep_lengths': data['ep_lengths'] if 'ep_lengths' in data.files else None
        }
    return None

def analyze_experiment(exp_name, level_name):
    """分析单个实验的结果"""
    data = load_evaluation_data(exp_name)
    if data is None:
        print(f"  无法加载 {exp_name} 的评估数据")
        return None
    
    results = data['results']
    timesteps = data['timesteps']
    ep_lengths = data['ep_lengths']
    
    # 计算统计信息
    mean_rewards = np.mean(results, axis=1)
    std_rewards = np.std(results, axis=1)
    
    best_idx = np.argmax(mean_rewards)
    best_reward = mean_rewards[best_idx]
    best_timestep = timesteps[best_idx]
    
    final_reward = mean_rewards[-1]
    final_std = std_rewards[-1]
    
    print(f"\n{'='*60}")
    print(f"📊 {level_name} Level Analysis")
    print(f"{'='*60}")
    print(f"  实验目录: {exp_name}")
    print(f"  评估次数: {len(timesteps)}")
    print(f"  总训练步数: {timesteps[-1]:,}")
    print(f"  每次评估的episodes数: {results.shape[1]}")
    print(f"\n  📈 奖励统计:")
    print(f"    - 初始平均奖励: {mean_rewards[0]:.2f} ± {std_rewards[0]:.2f}")
    print(f"    - 最终平均奖励: {final_reward:.2f} ± {final_std:.2f}")
    print(f"    - 最佳平均奖励: {best_reward:.2f} (在步数 {best_timestep:,})")
    print(f"    - 奖励提升: {final_reward - mean_rewards[0]:.2f}")
    
    if ep_lengths is not None:
        mean_lengths = np.mean(ep_lengths, axis=1)
        print(f"\n  ⏱️ Episode长度统计:")
        print(f"    - 初始平均长度: {mean_lengths[0]:.1f}")
        print(f"    - 最终平均长度: {mean_lengths[-1]:.1f}")
        print(f"    - 长度变化: {mean_lengths[-1] - mean_lengths[0]:.1f}")
    
    return {
        'level': level_name,
        'timesteps': timesteps,
        'mean_rewards': mean_rewards,
        'std_rewards': std_rewards,
        'best_reward': best_reward,
        'best_timestep': best_timestep,
        'final_reward': final_reward,
        'final_std': final_std,
        'ep_lengths': ep_lengths
    }

def main():
    print("🔍 Curriculum Learning 实验结果分析")
    print("="*60)
    
    all_results = []
    
    for exp_name, level_name in zip(EXPERIMENTS, LEVEL_NAMES):
        result = analyze_experiment(exp_name, level_name)
        if result:
            all_results.append(result)
    
    # 总结比较
    if all_results:
        print("\n" + "="*60)
        print("📋 各级别最终性能比较")
        print("="*60)
        print(f"{'级别':<15} {'最终奖励':<20} {'最佳奖励':<20}")
        print("-"*60)
        for r in all_results:
            final = f"{r['final_reward']:.2f} ± {r['final_std']:.2f}"
            best = f"{r['best_reward']:.2f}"
            print(f"{r['level']:<15} {final:<20} {best:<20}")
        
        # 计算整体趋势
        final_rewards = [r['final_reward'] for r in all_results]
        print(f"\n📊 整体统计:")
        print(f"  - 平均最终奖励: {np.mean(final_rewards):.2f}")
        print(f"  - 最终奖励范围: {min(final_rewards):.2f} ~ {max(final_rewards):.2f}")
        
        # 检查是否有收敛问题
        print(f"\n🔎 收敛性分析:")
        for r in all_results:
            # 检查最后几次评估的方差
            last_n = min(5, len(r['mean_rewards']))
            recent_variance = np.var(r['mean_rewards'][-last_n:])
            trend = r['mean_rewards'][-1] - r['mean_rewards'][-last_n] if len(r['mean_rewards']) >= last_n else 0
            
            status = "✅ 稳定" if recent_variance < 1000 else "⚠️ 波动较大"
            trend_str = "📈 上升" if trend > 50 else ("📉 下降" if trend < -50 else "➡️ 持平")
            print(f"  {r['level']}: {status} | {trend_str} (最近变化: {trend:.2f})")

if __name__ == "__main__":
    main()
