#!/usr/bin/env python3
"""
运行100个episode的详细评估，记录所有失败原因
"""

import sys
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
import yaml

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
import gym_ocean

def evaluate_100_episodes(model_path, scenario, output_file):
    """评估100个episode并记录详细的终止原因"""

    print(f"\n{'='*70}")
    print(f"评估: {scenario}")
    print(f"模型: {model_path}")
    print(f"{'='*70}\n")

    # 加载模型
    model = PPO.load(str(model_path))
    env = gym_ocean.make(scenario)

    # 统计数据
    termination_reasons = Counter()
    termination_details = defaultdict(list)
    rewards = []
    lengths = []
    successes = 0

    # 详细记录
    episode_details = []

    for episode in range(100):
        obs, info = env.reset(seed=42 + episode)
        episode_reward = 0
        episode_length = 0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1
            done = terminated or truncated

        # 获取终止原因
        term_reason = "unknown"
        term_info = {}

        if hasattr(env, 'get_termination_reason'):
            term_reason = str(env.get_termination_reason().value)

        if hasattr(env, 'get_termination_info'):
            term_info = env.get_termination_info()
            details = term_info.get('details', {})
            # 记录关键信息
            for key, value in details.items():
                if isinstance(value, (int, float, str, bool)):
                    termination_details[key].append(value)

        # 检查成功
        task_info = info.get('task', {})
        is_success = term_reason == "success" or task_info.get('success', False)

        if is_success:
            successes += 1

        termination_reasons[term_reason] += 1
        rewards.append(episode_reward)
        lengths.append(episode_length)

        # 记录详细信息
        episode_detail = {
            'episode': episode + 1,
            'reward': float(episode_reward),
            'length': episode_length,
            'termination_reason': term_reason,
            'success': is_success,
        }
        episode_detail.update({k: v for k, v in details.items()
                            if isinstance(v, (int, float, str, bool))})
        episode_details.append(episode_detail)

        if (episode + 1) % 20 == 0:
            print(f"  进度: {episode + 1}/100")

    env.close()

    # 统计结果
    results = {
        'scenario': scenario,
        'model_path': str(model_path),
        'n_episodes': 100,
        'success_rate': successes / 100,
        'mean_reward': float(np.mean(rewards)),
        'std_reward': float(np.std(rewards)),
        'min_reward': float(np.min(rewards)),
        'max_reward': float(np.max(rewards)),
        'mean_length': float(np.mean(lengths)),
        'termination_reasons': dict(termination_reasons),
        'episode_details': episode_details,
    }

    # 保存结果
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        yaml.dump(results, f, default_flow_style=False, allow_unicode=True)

    # 打印摘要
    print(f"\n结果摘要:")
    print(f"  成功率: {successes}/100 ({successes}%)")
    print(f"  平均奖励: {np.mean(rewards):.2f} +/- {np.std(rewards):.2f}")
    print(f"  平均长度: {np.mean(lengths):.1f} steps")
    print(f"\n终止原因统计:")
    for reason, count in termination_reasons.most_common():
        print(f"  {reason}: {count} ({count}%)")

    # 分析失败原因
    print(f"\n失败详情分析:")
    for key, values in termination_details.items():
        if len(values) > 0:
            print(f"  {key}:")
            print(f"    平均: {np.mean(values):.2f}")
            print(f"    范围: [{np.min(values):.2f}, {np.max(values):.2f}]")

    print(f"\n结果已保存到: {output_path}")
    print(f"{'='*70}\n")

    return results


if __name__ == '__main__':
    stages = [
        ('stage1_basic', 'baselines/results/terrain_following/curriculum/stage1_basic_ppo_20260112_230613/best_model.zip',
         'terrain_following/curriculum/stage1_basic'),
        ('stage2_slope', 'baselines/results/terrain_following/curriculum/stage2_slope_ppo_20260112_230759/best_model.zip',
         'terrain_following/curriculum/stage2_slope'),
        ('stage3_rocky', 'baselines/results/terrain_following/curriculum/stage3_rocky_ppo_20260112_231056/best_model.zip',
         'terrain_following/curriculum/stage3_rocky'),
        ('stage4_obstacles', 'baselines/results/terrain_following/curriculum/stage4_obstacles_ppo_20260112_231549/best_model.zip',
         'terrain_following/curriculum/stage4_obstacles'),
        ('stage5_full', 'baselines/results/terrain_following/curriculum/stage5_full_ppo_20260112_231930/best_model.zip',
         'terrain_following/curriculum/stage5_full'),
    ]

    all_results = {}

    for stage_name, model_path, scenario in stages:
        output_file = f'baselines/results/terrain_following/curriculum/{stage_name}_100episodes.yaml'
        results = evaluate_100_episodes(model_path, scenario, output_file)
        all_results[stage_name] = results

    # 打印汇总
    print("\n" + "="*70)
    print("所有阶段汇总 (100 episodes each)")
    print("="*70)

    for stage_name, results in all_results.items():
        print(f"\n{stage_name}:")
        print(f"  成功率: {results['success_rate']*100:.1f}%")
        print(f"  平均奖励: {results['mean_reward']:.2f} +/- {results['std_reward']:.2f}")
        print(f"  主要终止原因: {list(results['termination_reasons'].keys())[0] if results['termination_reasons'] else 'N/A'}")
