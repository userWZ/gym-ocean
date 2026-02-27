#!/usr/bin/env python3
"""
分析各阶段模型的终止原因

运行方式：
    python baselines/analyze_termination.py
"""

import sys
from pathlib import Path
from collections import Counter
import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
import gym_ocean


def analyze_stage(model_path: str, scenario: str, n_episodes: int = 20, seed: int = 42):
    """分析单个阶段的终止原因"""
    
    print(f"\n{'='*70}")
    print(f"分析场景: {scenario}")
    print(f"模型: {Path(model_path).parent.name}")
    print(f"{'='*70}")
    
    # 加载模型
    model = PPO.load(model_path)
    env = gym_ocean.make(scenario, render_mode=None)
    
    # 收集终止原因统计
    termination_reasons = []
    termination_details = []
    rewards = []
    lengths = []
    
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1
            done = terminated or truncated
        
        # 获取终止原因 - 从 termination 或 episode 字典中获取
        termination = info.get('termination', {})
        episode_info = info.get('episode', {})
        
        reason = termination.get('reason', episode_info.get('termination_reason', 'unknown'))
        details = termination.get('details', {})
        
        termination_reasons.append(reason)
        termination_details.append(details)
        rewards.append(episode_reward)
        lengths.append(episode_length)
        
        # 打印每个 episode 的终止信息
        success = info.get('success', False)
        status = "✓" if success else "✗"
        print(f"  Ep {ep+1:2d}: {status} | 奖励: {episode_reward:8.2f} | "
              f"步数: {episode_length:4d} | 终止: {reason}")
        if details:
            for key, value in details.items():
                if isinstance(value, (int, float)):
                    print(f"          └─ {key}: {value:.4f}")
    
    env.close()
    
    # 统计终止原因分布
    reason_counts = Counter(termination_reasons)
    
    print(f"\n{'─'*70}")
    print("📊 终止原因统计:")
    print(f"{'─'*70}")
    for reason, count in reason_counts.most_common():
        pct = count / n_episodes * 100
        bar = "█" * int(pct / 5)
        print(f"  {reason:30s}: {count:3d} ({pct:5.1f}%) {bar}")
    
    print(f"\n📈 性能统计:")
    print(f"  平均奖励: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"  奖励范围: [{np.min(rewards):.2f}, {np.max(rewards):.2f}]")
    print(f"  平均步数: {np.mean(lengths):.1f}")
    print(f"  成功率:   {reason_counts.get('success', 0) / n_episodes * 100:.1f}%")
    
    return {
        'scenario': scenario,
        'termination_reasons': reason_counts,
        'rewards': rewards,
        'lengths': lengths,
        'details': termination_details,
    }


def main():
    base_path = project_root / "baselines" / "results" / "terrain_following" / "curriculum"
    
    # 定义各阶段
    stages = [
        ("stage1_basic_ppo_20260112_230613", "terrain_following/curriculum/stage1_basic"),
        ("stage2_slope_ppo_20260112_230759", "terrain_following/curriculum/stage2_slope"),
        ("stage3_rocky_ppo_20260112_231056", "terrain_following/curriculum/stage3_rocky"),
        ("stage4_obstacles_ppo_20260112_231549", "terrain_following/curriculum/stage4_obstacles"),
        ("stage5_full_ppo_20260112_231930", "terrain_following/curriculum/stage5_full"),
    ]
    
    all_results = {}
    
    print("=" * 70)
    print("🔍 课程学习终止原因分析")
    print("=" * 70)
    
    for folder, scenario in stages:
        model_path = base_path / folder / "best_model.zip"
        if model_path.exists():
            results = analyze_stage(str(model_path), scenario, n_episodes=10)
            all_results[scenario] = results
        else:
            print(f"\n⚠️ 模型不存在: {model_path}")
    
    # 打印汇总对比
    print("\n" + "=" * 70)
    print("📋 汇总对比")
    print("=" * 70)
    
    # 创建终止原因矩阵
    all_reasons = set()
    for result in all_results.values():
        all_reasons.update(result['termination_reasons'].keys())
    
    print(f"\n{'阶段':<20}", end="")
    for reason in sorted(all_reasons):
        short_name = reason[:12]
        print(f"{short_name:>14}", end="")
    print()
    print("-" * (20 + 14 * len(all_reasons)))
    
    for scenario, result in all_results.items():
        stage_name = scenario.split('/')[-1]
        print(f"{stage_name:<20}", end="")
        for reason in sorted(all_reasons):
            count = result['termination_reasons'].get(reason, 0)
            print(f"{count:>14}", end="")
        print()
    
    print("\n" + "=" * 70)
    print("分析完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
