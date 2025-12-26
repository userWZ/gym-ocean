#!/usr/bin/env python3
"""
训练结果分析工具

功能：
1. 自动发现结果目录
2. 生成学习曲线图
3. 性能对比分析
4. 训练统计汇总

Usage:
    # 分析所有结果
    python baselines/analyze.py

    # 分析指定目录
    python baselines/analyze.py --results-dir baselines/results/experiment_xxx

    # 只分析最近的 N 个实验
    python baselines/analyze.py --recent 5

    # 生成图表并保存
    python baselines/analyze.py --save-plots --output-dir analysis_output

    # 打印摘要不生成图
    python baselines/analyze.py --summary-only
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


# ==============================================================================
# 数据加载
# ==============================================================================

def find_experiments(results_dir: Path, recent: Optional[int] = None) -> List[Path]:
    """
    递归查找实验目录（支持层级结构）
    
    目录结构示例:
        results/
        ├── path_following/
        │   ├── tests/
        │   │   └── test_path_ppo_20251226_xxx/
        │   └── curriculum/
        │       └── beginner_ppo_20251226_xxx/
        └── hover/
            └── default_ppo_20251226_xxx/
    
    Args:
        results_dir: 结果根目录
        recent: 只返回最近 N 个实验
    
    Returns:
        实验目录列表，按时间排序（最新在前）
    """
    if not results_dir.exists():
        return []
    
    experiments = []
    
    def _search_recursive(directory: Path):
        """递归搜索实验目录"""
        for item in directory.iterdir():
            if not item.is_dir() or item.name.startswith('.'):
                continue
            
            # 检查是否是实验目录（包含 config.yaml 或 logs/evaluations.npz）
            if (item / 'config.yaml').exists() or (item / 'logs' / 'evaluations.npz').exists():
                experiments.append(item)
            else:
                # 继续递归搜索子目录
                _search_recursive(item)
    
    _search_recursive(results_dir)
    
    # 按修改时间排序
    experiments.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    
    if recent:
        experiments = experiments[:recent]
    
    return experiments


def load_evaluation_data(exp_dir: Path) -> Optional[Dict[str, Any]]:
    """加载评估数据"""
    eval_path = exp_dir / 'logs' / 'evaluations.npz'
    if not eval_path.exists():
        return None
    
    try:
        data = np.load(eval_path)
        return {
            'timesteps': data['timesteps'],
            'results': data['results'],  # shape: (n_evals, n_eval_episodes)
            'ep_lengths': data['ep_lengths'] if 'ep_lengths' in data.files else None,
        }
    except Exception as e:
        print(f"  警告: 无法加载 {eval_path}: {e}")
        return None


def load_config(exp_dir: Path) -> Optional[Dict[str, Any]]:
    """加载实验配置"""
    import yaml
    
    config_path = exp_dir / 'config.yaml'
    if not config_path.exists():
        return None
    
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        print(f"  警告: 无法加载配置 {config_path}: {e}")
        return None


def smooth(data: np.ndarray, window: int = 5) -> np.ndarray:
    """移动平均平滑"""
    if len(data) < window:
        return data
    smoothed = np.convolve(data, np.ones(window) / window, mode='valid')
    return np.concatenate([data[:window - 1], smoothed])


# ==============================================================================
# 分析函数
# ==============================================================================

def analyze_experiment(exp_dir: Path, verbose: bool = True) -> Optional[Dict[str, Any]]:
    """分析单个实验"""
    data = load_evaluation_data(exp_dir)
    config = load_config(exp_dir)
    
    if data is None:
        if verbose:
            print(f"  跳过 {exp_dir.name}: 无评估数据")
        return None
    
    results = data['results']
    timesteps = data['timesteps']
    ep_lengths = data['ep_lengths']
    
    # 计算统计信息
    mean_rewards = np.mean(results, axis=1)
    std_rewards = np.std(results, axis=1)
    
    best_idx = np.argmax(mean_rewards)
    best_reward = float(mean_rewards[best_idx])
    best_timestep = int(timesteps[best_idx])
    
    final_reward = float(mean_rewards[-1])
    final_std = float(std_rewards[-1])
    
    analysis = {
        'name': exp_dir.name,
        'path': str(exp_dir),
        'config': config,
        'timesteps': timesteps.tolist(),
        'mean_rewards': mean_rewards.tolist(),
        'std_rewards': std_rewards.tolist(),
        'initial_reward': float(mean_rewards[0]),
        'final_reward': final_reward,
        'final_std': final_std,
        'best_reward': best_reward,
        'best_timestep': best_timestep,
        'improvement': final_reward - float(mean_rewards[0]),
        'total_timesteps': int(timesteps[-1]),
        'n_evaluations': len(timesteps),
    }
    
    if ep_lengths is not None:
        mean_lengths = np.mean(ep_lengths, axis=1)
        analysis['mean_ep_lengths'] = mean_lengths.tolist()
        analysis['final_ep_length'] = float(mean_lengths[-1])
    
    return analysis


def print_experiment_summary(analysis: Dict[str, Any]):
    """打印实验摘要"""
    print(f"\n{'='*60}")
    print(f"📊 {analysis['name']}")
    print(f"{'='*60}")
    
    if analysis['config']:
        config = analysis['config']
        if 'scenario' in config:
            print(f"  场景: {config['scenario']}")
        if 'algo' in config:
            print(f"  算法: {config['algo'].upper()}")
    
    print(f"  评估次数: {analysis['n_evaluations']}")
    print(f"  总训练步数: {analysis['total_timesteps']:,}")
    print(f"\n  📈 奖励统计:")
    print(f"    初始: {analysis['initial_reward']:.2f}")
    print(f"    最终: {analysis['final_reward']:.2f} ± {analysis['final_std']:.2f}")
    print(f"    最佳: {analysis['best_reward']:.2f} (步数 {analysis['best_timestep']:,})")
    print(f"    提升: {analysis['improvement']:.2f}")
    
    if 'final_ep_length' in analysis:
        print(f"\n  ⏱️ Episode 长度:")
        print(f"    最终: {analysis['final_ep_length']:.1f}")


def compare_experiments(analyses: List[Dict[str, Any]]):
    """对比多个实验"""
    if len(analyses) < 2:
        return
    
    print(f"\n{'='*80}")
    print("📋 实验对比")
    print(f"{'='*80}")
    
    # 按最终奖励排序
    sorted_analyses = sorted(analyses, key=lambda x: x['final_reward'], reverse=True)
    
    print(f"\n{'实验名称':<50} {'最终奖励':<15} {'最佳奖励':<15} {'提升':<10}")
    print("-" * 90)
    
    for i, a in enumerate(sorted_analyses, 1):
        name = a['name'][:48] if len(a['name']) > 48 else a['name']
        final = f"{a['final_reward']:.2f} ± {a['final_std']:.2f}"
        best = f"{a['best_reward']:.2f}"
        improvement = f"{a['improvement']:.2f}"
        
        # 排名标记
        if i == 1:
            rank = "🥇"
        elif i == 2:
            rank = "🥈"
        elif i == 3:
            rank = "🥉"
        else:
            rank = f"{i}."
        
        print(f"{rank} {name:<47} {final:<15} {best:<15} {improvement:<10}")
    
    print("-" * 90)
    
    # 统计汇总
    all_final = [a['final_reward'] for a in analyses]
    all_best = [a['best_reward'] for a in analyses]
    
    print(f"\n📊 整体统计:")
    print(f"  平均最终奖励: {np.mean(all_final):.2f} ± {np.std(all_final):.2f}")
    print(f"  最终奖励范围: [{np.min(all_final):.2f}, {np.max(all_final):.2f}]")
    print(f"  平均最佳奖励: {np.mean(all_best):.2f}")


# ==============================================================================
# 可视化
# ==============================================================================

def plot_learning_curves(
    analyses: List[Dict[str, Any]],
    output_dir: Optional[Path] = None,
    show: bool = True,
):
    """绘制学习曲线"""
    try:
        import matplotlib
        if output_dir:
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("警告: matplotlib 未安装，跳过绘图")
        return
    
    # 配色
    colors = plt.cm.tab10(np.linspace(0, 1, len(analyses)))
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 学习曲线
    ax1 = axes[0]
    for analysis, color in zip(analyses, colors):
        timesteps = np.array(analysis['timesteps']) / 1e6  # 转为百万步
        mean_rewards = np.array(analysis['mean_rewards'])
        smoothed = smooth(mean_rewards, window=10)
        
        label = analysis['name'][:30] if len(analysis['name']) > 30 else analysis['name']
        ax1.plot(timesteps, smoothed, color=color, linewidth=2, label=label)
        ax1.fill_between(
            timesteps,
            mean_rewards - np.array(analysis['std_rewards']),
            mean_rewards + np.array(analysis['std_rewards']),
            alpha=0.2, color=color
        )
    
    ax1.set_xlabel('训练步数 (百万)', fontsize=10)
    ax1.set_ylabel('平均奖励', fontsize=10)
    ax1.set_title('学习曲线', fontsize=12, fontweight='bold')
    ax1.legend(loc='best', fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    # 最终性能柱状图
    ax2 = axes[1]
    names = [a['name'][:20] for a in analyses]
    final_rewards = [a['final_reward'] for a in analyses]
    best_rewards = [a['best_reward'] for a in analyses]
    
    x = np.arange(len(names))
    width = 0.35
    
    bars1 = ax2.bar(x - width / 2, final_rewards, width, label='最终奖励', color='steelblue', alpha=0.8)
    bars2 = ax2.bar(x + width / 2, best_rewards, width, label='最佳奖励', color='coral', alpha=0.8)
    
    ax2.set_xlabel('实验', fontsize=10)
    ax2.set_ylabel('奖励', fontsize=10)
    ax2.set_title('最终 vs 最佳奖励', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / 'learning_curves.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✅ 学习曲线图已保存: {output_path}")
    
    if show:
        plt.show()
    
    plt.close()


def plot_episode_lengths(
    analyses: List[Dict[str, Any]],
    output_dir: Optional[Path] = None,
    show: bool = True,
):
    """绘制 Episode 长度变化"""
    # 过滤有长度数据的实验
    analyses_with_length = [a for a in analyses if 'mean_ep_lengths' in a]
    if not analyses_with_length:
        print("没有可用的 episode 长度数据")
        return
    
    try:
        import matplotlib
        if output_dir:
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("警告: matplotlib 未安装，跳过绘图")
        return
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(analyses_with_length)))
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    for analysis, color in zip(analyses_with_length, colors):
        timesteps = np.array(analysis['timesteps']) / 1e6
        lengths = np.array(analysis['mean_ep_lengths'])
        smoothed = smooth(lengths, window=10)
        
        label = analysis['name'][:30] if len(analysis['name']) > 30 else analysis['name']
        ax.plot(timesteps, smoothed, color=color, linewidth=2, label=label)
    
    ax.set_xlabel('训练步数 (百万)', fontsize=10)
    ax.set_ylabel('Episode 长度', fontsize=10)
    ax.set_title('Episode 长度变化', fontsize=12, fontweight='bold')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / 'episode_lengths.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✅ Episode 长度图已保存: {output_path}")
    
    if show:
        plt.show()
    
    plt.close()


# ==============================================================================
# 主函数
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='训练结果分析工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 分析所有结果
  python baselines/analyze.py

  # 分析指定目录
  python baselines/analyze.py --results-dir baselines/results/experiment_xxx

  # 分析最近 5 个实验
  python baselines/analyze.py --recent 5

  # 保存图表
  python baselines/analyze.py --save-plots --output-dir analysis_output

  # 只打印摘要
  python baselines/analyze.py --summary-only
        """
    )
    
    parser.add_argument(
        '--results-dir', type=str,
        default=str(Path(__file__).parent / 'results'),
        help='结果目录路径 (默认: baselines/results)'
    )
    parser.add_argument(
        '--recent', type=int,
        help='只分析最近 N 个实验'
    )
    parser.add_argument(
        '--save-plots', action='store_true',
        help='保存图表'
    )
    parser.add_argument(
        '--output-dir', type=str,
        default='analysis_output',
        help='图表输出目录 (默认: analysis_output)'
    )
    parser.add_argument(
        '--summary-only', action='store_true',
        help='只打印摘要，不生成图表'
    )
    parser.add_argument(
        '--no-show', action='store_true',
        help='不显示图表（配合 --save-plots 使用）'
    )
    
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.save_plots else None
    show_plots = not args.no_show and not args.save_plots
    
    print(f"📂 扫描结果目录: {results_dir}")
    
    # 查找实验
    experiments = find_experiments(results_dir, recent=args.recent)
    
    if not experiments:
        print("未找到任何实验结果")
        return
    
    print(f"找到 {len(experiments)} 个实验\n")
    
    # 分析实验
    analyses = []
    for exp_dir in experiments:
        analysis = analyze_experiment(exp_dir, verbose=True)
        if analysis:
            analyses.append(analysis)
            print_experiment_summary(analysis)
    
    if not analyses:
        print("没有可分析的实验数据")
        return
    
    # 对比实验
    if len(analyses) > 1:
        compare_experiments(analyses)
    
    # 生成图表
    if not args.summary_only:
        print(f"\n📊 生成可视化图表...")
        plot_learning_curves(analyses, output_dir=output_dir, show=show_plots)
        plot_episode_lengths(analyses, output_dir=output_dir, show=show_plots)
    
    print("\n✅ 分析完成!")


if __name__ == '__main__':
    main()

