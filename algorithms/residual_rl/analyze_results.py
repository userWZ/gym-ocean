#!/usr/bin/env python3
"""
Analyze and visualize Residual RL paper experiment results.

Generates:
1. Multi-task performance comparison table (LaTeX)
2. Bar charts: reward & success rate per task/difficulty/method
3. Learning curve plots (from TensorBoard logs)
4. Gate value analysis for AR-PPO
5. Sample efficiency comparison

Usage:
    python residual_rl/analyze_results.py
    python residual_rl/analyze_results.py --results-dir results/residual_rl_paper
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

TASKS = ['path_following', 'trajectory_tracking', 'docking']
DIFFICULTIES = ['calm', 'moderate', 'rough']
METHODS = ['pid', 'ppo', 'res_ppo', 'ar_ppo', 'da_ppo']
METHOD_LABELS = {
    'pid': 'PID',
    'ppo': 'PPO',
    'res_ppo': 'Res-PPO',
    'ar_ppo': 'AR-PPO',
    'da_ppo': 'DA-PPO',
}
TASK_LABELS = {
    'path_following': 'Path Following',
    'trajectory_tracking': 'Trajectory Tracking',
    'docking': 'Docking',
}
COLORS = {
    'pid': '#7f7f7f',
    'ppo': '#1f77b4',
    'res_ppo': '#ff7f0e',
    'ar_ppo': '#2ca02c',
    'da_ppo': '#d62728',
}


def load_summaries(results_dir: Path) -> List[Dict]:
    """Load all summary JSON files from results directory."""
    summaries = []
    for task in TASKS:
        for diff in DIFFICULTIES:
            for method in METHODS:
                summary_file = results_dir / task / diff / method
                candidates = [
                    summary_file / f'{method}_summary.json',
                    summary_file / 'pid_summary.json',
                ]
                for f in candidates:
                    if f.exists():
                        with open(f) as fp:
                            s = json.load(fp)
                            s['difficulty'] = diff
                            summaries.append(s)
                        break
    return summaries


def load_episode_results(results_dir: Path, task: str, diff: str,
                         method: str) -> Optional[List[Dict]]:
    """Load per-episode results."""
    base = results_dir / task / diff / method
    candidates = [
        base / f'{method}_results.json',
        base / 'pid_results.json',
    ]
    for f in candidates:
        if f.exists():
            with open(f) as fp:
                return json.load(fp)
    return None


def generate_latex_table(summaries: List[Dict], output_path: Path):
    """Generate LaTeX table for the paper."""
    lines = []
    lines.append(r'\begin{table*}[htbp]')
    lines.append(r'\centering')
    lines.append(r'\caption{Multi-task performance comparison across ocean conditions.}')
    lines.append(r'\label{tab:results}')
    lines.append(r'\begin{tabular}{ll' + 'cc' * len(METHODS) + '}')
    lines.append(r'\toprule')

    header = r'Task & Condition'
    for m in METHODS:
        header += f' & \\multicolumn{{2}}{{c}}{{{METHOD_LABELS[m]}}}'
    header += r' \\'
    lines.append(header)

    subheader = r' & '
    for _ in METHODS:
        subheader += r' & Reward & Success'
    subheader += r' \\'
    lines.append(subheader)
    lines.append(r'\midrule')

    lookup = {}
    for s in summaries:
        key = (s.get('task', ''), s.get('difficulty', ''), s.get('method', ''))
        lookup[key] = s

    for task in TASKS:
        for i, diff in enumerate(DIFFICULTIES):
            if i == 0:
                task_label = TASK_LABELS[task]
            else:
                task_label = ''

            row = f'{task_label} & {diff.capitalize()}'
            best_reward = -float('inf')
            best_method = None
            for m in METHODS:
                s = lookup.get((task, diff, METHOD_LABELS[m]))
                if s and 'reward_mean' in s:
                    if s['reward_mean'] > best_reward:
                        best_reward = s['reward_mean']
                        best_method = m

            for m in METHODS:
                s = lookup.get((task, diff, METHOD_LABELS[m]))
                if s and 'reward_mean' in s:
                    r_str = f'{s["reward_mean"]:.0f}'
                    sc_str = f'{s["success_rate"]*100:.0f}\\%'
                    if m == best_method:
                        r_str = r'\textbf{' + r_str + '}'
                        sc_str = r'\textbf{' + sc_str + '}'
                    row += f' & {r_str} & {sc_str}'
                else:
                    row += r' & -- & --'

            row += r' \\'
            lines.append(row)
        lines.append(r'\midrule')

    lines[-1] = r'\bottomrule'
    lines.append(r'\end{tabular}')
    lines.append(r'\end{table*}')

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f"LaTeX table saved to {output_path}")


def plot_performance_bars(summaries: List[Dict], output_dir: Path):
    """Generate bar charts for reward and success rate."""
    if not HAS_MPL:
        print("matplotlib not available, skipping plots")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    lookup = {}
    for s in summaries:
        key = (s.get('task', ''), s.get('difficulty', ''), s.get('method', ''))
        lookup[key] = s

    for task in TASKS:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        x = np.arange(len(DIFFICULTIES))
        width = 0.15
        offsets = np.arange(len(METHODS)) - (len(METHODS) - 1) / 2

        for ax_idx, (metric, ylabel) in enumerate([
            ('reward_mean', 'Mean Reward'),
            ('success_rate', 'Success Rate'),
        ]):
            ax = axes[ax_idx]
            for j, method in enumerate(METHODS):
                vals = []
                errs = []
                for diff in DIFFICULTIES:
                    s = lookup.get((task, diff, METHOD_LABELS[method]))
                    if s and metric in s:
                        vals.append(s[metric])
                        if metric == 'reward_mean':
                            errs.append(s.get('reward_std', 0))
                        else:
                            errs.append(0)
                    else:
                        vals.append(0)
                        errs.append(0)

                if metric == 'success_rate':
                    vals = [v * 100 for v in vals]

                ax.bar(x + offsets[j] * width, vals, width,
                       label=METHOD_LABELS[method],
                       color=COLORS[method],
                       yerr=errs if metric == 'reward_mean' else None,
                       capsize=3)

            ax.set_xlabel('Ocean Condition')
            ax.set_ylabel(ylabel + (' (%)' if metric == 'success_rate' else ''))
            ax.set_xticks(x)
            ax.set_xticklabels([d.capitalize() for d in DIFFICULTIES])
            ax.legend(fontsize=8)
            ax.set_title(f'{TASK_LABELS[task]}')

        plt.tight_layout()
        plt.savefig(output_dir / f'{task}_performance.png', dpi=150)
        plt.savefig(output_dir / f'{task}_performance.pdf')
        plt.close()
        print(f"Saved {task}_performance.png")


def plot_gate_analysis(results_dir: Path, output_dir: Path):
    """Analyze and plot AR-PPO gate values across tasks."""
    if not HAS_MPL:
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for task_idx, task in enumerate(TASKS):
        ax = axes[task_idx]
        for diff in DIFFICULTIES:
            episodes = load_episode_results(results_dir, task, diff, 'ar_ppo')
            if episodes is None:
                continue

            gate_vals = [e.get('mean_gate', None) for e in episodes
                         if e.get('mean_gate') is not None]
            if gate_vals:
                ax.hist(gate_vals, bins=20, alpha=0.5, label=diff.capitalize(),
                        density=True)

        ax.set_xlabel('Mean Gate Value g(s)')
        ax.set_ylabel('Density')
        ax.set_title(TASK_LABELS[task])
        ax.legend()
        ax.set_xlim(0, 1)

    plt.tight_layout()
    plt.savefig(output_dir / 'gate_analysis.png', dpi=150)
    plt.savefig(output_dir / 'gate_analysis.pdf')
    plt.close()
    print("Saved gate_analysis.png")


def plot_sample_efficiency(results_dir: Path, output_dir: Path):
    """Plot learning curves from eval logs."""
    if not HAS_MPL:
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for task_idx, task in enumerate(TASKS):
        ax = axes[task_idx]

        for method in ['ppo', 'res_ppo', 'ar_ppo', 'da_ppo']:
            eval_log = (results_dir / task / 'moderate' / method /
                        'eval_logs' / 'evaluations.npz')
            if not eval_log.exists():
                continue

            data = np.load(eval_log)
            timesteps = data['timesteps']
            results = data['results']
            mean_rewards = np.mean(results, axis=1)

            ax.plot(timesteps, mean_rewards,
                    label=METHOD_LABELS[method],
                    color=COLORS[method])

        ax.set_xlabel('Training Steps')
        ax.set_ylabel('Mean Eval Reward')
        ax.set_title(f'{TASK_LABELS[task]} (Moderate)')
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(output_dir / 'learning_curves.png', dpi=150)
    plt.savefig(output_dir / 'learning_curves.pdf')
    plt.close()
    print("Saved learning_curves.png")


def print_summary_table(summaries: List[Dict]):
    """Print a nice summary table to console."""
    print(f"\n{'='*100}")
    print(f"{'Task':<22} {'Diff':<10} {'Method':<10} {'Reward':>12} {'Success':>10} {'Length':>10}")
    print(f"{'-'*100}")

    for task in TASKS:
        for diff in DIFFICULTIES:
            for method in METHODS:
                for s in summaries:
                    if (s.get('task') == task and
                        s.get('difficulty') == diff and
                        s.get('method') == METHOD_LABELS[method]):
                        r = s.get('reward_mean', 0)
                        r_std = s.get('reward_std', 0)
                        sc = s.get('success_rate', 0)
                        length = s.get('ep_length_mean', 0)
                        gate = s.get('gate_mean', None)
                        gate_str = f" g={gate:.3f}" if gate else ""
                        print(f"{task:<22} {diff:<10} {METHOD_LABELS[method]:<10} "
                              f"{r:>8.1f}±{r_std:<4.0f} {sc:>9.1%} {length:>10.0f}{gate_str}")
            print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', default='results/residual_rl_paper')
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = results_dir / 'figures'

    summaries = load_summaries(results_dir)
    if not summaries:
        print("No results found. Run experiments first.")
        return

    print(f"Loaded {len(summaries)} experiment summaries")
    print_summary_table(summaries)

    generate_latex_table(summaries, output_dir / 'results_table.tex')
    plot_performance_bars(summaries, output_dir)
    plot_gate_analysis(results_dir, output_dir)
    plot_sample_efficiency(results_dir, output_dir)


if __name__ == '__main__':
    main()
