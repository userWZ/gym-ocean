#!/usr/bin/env python3
"""
Visualize training results from curriculum learning experiments.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
from pathlib import Path

# 定义结果目录
RESULTS_DIR = Path("/home/wzh/gym-ocean/baselines/results")
OUTPUT_DIR = RESULTS_DIR

# Result directories for Terrain Following experiments (December 15, 2025)
EXPERIMENTS = [
    "path_following_terrain_following_stage1_basic_ppo_20251214_235531",
    "path_following_terrain_following_stage2_slope_ppo_20251215_000952",
    "path_following_terrain_following_stage3_rocky_ppo_20251215_002601",
    "path_following_terrain_following_stage4_obstacles_ppo_20251215_004411",
    "path_following_terrain_following_stage5_full_ppo_20251215_010748",
]

LEVEL_NAMES = ["Stage 1: Basic", "Stage 2: Slope", "Stage 3: Rocky", "Stage 4: Obstacles", "Stage 5: Full"]
COLORS = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c', '#f39c12']

def load_evaluation_data(exp_name):
    """加载评估数据"""
    eval_path = RESULTS_DIR / exp_name / "logs" / "evaluations.npz"
    if eval_path.exists():
        data = np.load(eval_path)
        return {
            'timesteps': data['timesteps'],
            'results': data['results'],
            'ep_lengths': data['ep_lengths'] if 'ep_lengths' in data.files else None
        }
    return None

def smooth(data, window=5):
    """简单移动平均平滑"""
    if len(data) < window:
        return data
    smoothed = np.convolve(data, np.ones(window)/window, mode='valid')
    # 补齐开头
    return np.concatenate([data[:window-1], smoothed])

def create_learning_curves():
    """创建学习曲线图"""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    
    all_data = []
    
    # 绘制每个级别的学习曲线
    for idx, (exp_name, level_name, color) in enumerate(zip(EXPERIMENTS, LEVEL_NAMES, COLORS)):
        data = load_evaluation_data(exp_name)
        if data is None:
            continue
        
        all_data.append((level_name, data, color))
        
        ax = axes[idx]
        timesteps = data['timesteps'] / 1e6  # 转换为百万步
        mean_rewards = np.mean(data['results'], axis=1)
        std_rewards = np.std(data['results'], axis=1)
        
        smoothed_rewards = smooth(mean_rewards, window=10)
        
        ax.plot(timesteps, smoothed_rewards, color=color, linewidth=2, label='Mean Reward (smoothed)')
        ax.fill_between(timesteps, mean_rewards - std_rewards, mean_rewards + std_rewards, 
                       alpha=0.2, color=color)
        ax.plot(timesteps, mean_rewards, color=color, alpha=0.3, linewidth=1)
        
        ax.set_xlabel('Training Steps (M)', fontsize=10)
        ax.set_ylabel('Mean Reward', fontsize=10)
        ax.set_title(f'{level_name} Level', fontsize=12, fontweight='bold', color=color)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        
        # 标记最佳点
        best_idx = np.argmax(mean_rewards)
        ax.scatter(timesteps[best_idx], mean_rewards[best_idx], color=color, s=100, 
                  marker='*', zorder=5, edgecolor='black', linewidth=1)
        ax.annotate(f'Best: {mean_rewards[best_idx]:.1f}', 
                   (timesteps[best_idx], mean_rewards[best_idx]),
                   textcoords="offset points", xytext=(10, 10), fontsize=8)
    
    # 第6个子图: 所有曲线对比
    ax_compare = axes[5]
    for level_name, data, color in all_data:
        timesteps = data['timesteps'] / 1e6
        mean_rewards = np.mean(data['results'], axis=1)
        smoothed_rewards = smooth(mean_rewards, window=10)
        ax_compare.plot(timesteps, smoothed_rewards, color=color, linewidth=2, label=level_name)
    
    ax_compare.set_xlabel('Training Steps (M)', fontsize=10)
    ax_compare.set_ylabel('Mean Reward', fontsize=10)
    ax_compare.set_title('All Levels Comparison', fontsize=12, fontweight='bold')
    ax_compare.legend(loc='best')
    ax_compare.grid(True, alpha=0.3)
    ax_compare.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    output_path = OUTPUT_DIR / 'learning_curves.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ 学习曲线图已保存: {output_path}")
    plt.close()

def create_episode_length_plot():
    """创建Episode长度变化图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左图: 各级别Episode长度变化
    ax1 = axes[0]
    for exp_name, level_name, color in zip(EXPERIMENTS, LEVEL_NAMES, COLORS):
        data = load_evaluation_data(exp_name)
        if data is None or data['ep_lengths'] is None:
            continue
        
        timesteps = data['timesteps'] / 1e6
        mean_lengths = np.mean(data['ep_lengths'], axis=1)
        smoothed_lengths = smooth(mean_lengths, window=10)
        
        ax1.plot(timesteps, smoothed_lengths, color=color, linewidth=2, label=level_name)
    
    ax1.set_xlabel('Training Steps (M)', fontsize=10)
    ax1.set_ylabel('Episode Length', fontsize=10)
    ax1.set_title('Episode Length Over Training', fontsize=12, fontweight='bold')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    
    # 右图: 最终性能柱状图
    ax2 = axes[1]
    final_rewards = []
    best_rewards = []
    
    for exp_name in EXPERIMENTS:
        data = load_evaluation_data(exp_name)
        if data is None:
            final_rewards.append(0)
            best_rewards.append(0)
            continue
        
        mean_rewards = np.mean(data['results'], axis=1)
        final_rewards.append(mean_rewards[-1])
        best_rewards.append(np.max(mean_rewards))
    
    x = np.arange(len(LEVEL_NAMES))
    width = 0.35
    
    bars1 = ax2.bar(x - width/2, final_rewards, width, label='Final Reward', color=COLORS, alpha=0.7)
    bars2 = ax2.bar(x + width/2, best_rewards, width, label='Best Reward', color=COLORS, alpha=1.0, edgecolor='black', linewidth=1)
    
    ax2.set_xlabel('Difficulty Level', fontsize=10)
    ax2.set_ylabel('Reward', fontsize=10)
    ax2.set_title('Final vs Best Rewards by Level', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(LEVEL_NAMES, rotation=15)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    # 添加数值标签
    for bar, val in zip(bars1, final_rewards):
        height = bar.get_height()
        ax2.annotate(f'{val:.0f}', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3 if height >= 0 else -10), textcoords="offset points",
                    ha='center', va='bottom' if height >= 0 else 'top', fontsize=8)
    
    plt.tight_layout()
    output_path = OUTPUT_DIR / 'performance_summary.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ 性能总结图已保存: {output_path}")
    plt.close()

def main():
    print("📊 Generating visualization plots...")
    create_learning_curves()
    create_episode_length_plot()
    print("\n✅ 所有可视化图表生成完成!")
    print(f"   - learning_curves.png: 各级别学习曲线")
    print(f"   - performance_summary.png: 性能总结对比")

if __name__ == "__main__":
    main()
