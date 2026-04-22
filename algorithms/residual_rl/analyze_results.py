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
    python algorithms/residual_rl/analyze_results.py
    python algorithms/residual_rl/analyze_results.py \
        --results-dir algorithms/residual_rl/result/paper
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from algorithms.residual_rl.registry import (
    DIFFICULTIES,
    METHODS,
    METHOD_LABELS,
    RESULT_ROOT,
    TASKS as TASK_REGISTRY,
)

TASKS = list(TASK_REGISTRY.keys())
TASK_LABELS = {name: spec.label for name, spec in TASK_REGISTRY.items()}
COLORS = {
    'pid': '#7f7f7f',
    'ppo': '#1f77b4',
    'res_ppo': '#ff7f0e',
    'ar_ppo': '#2ca02c',
}


def load_summaries(results_dir: Path) -> List[Dict]:
    """Load all summary JSON files from results directory."""
    raw = []
    for task in TASKS:
        for diff in DIFFICULTIES:
            for method in METHODS:
                summary_dir = results_dir / task / diff / method
                candidates = list(summary_dir.glob(f'seed_*/{method}_summary.json'))
                candidates.append(summary_dir / f'{method}_summary.json')
                if method == 'pid':
                    candidates.extend(summary_dir.glob('seed_*/pid_summary.json'))
                    candidates.append(summary_dir / 'pid_summary.json')
                for f in candidates:
                    if f.exists():
                        with open(f) as fp:
                            s = json.load(fp)
                            s['difficulty'] = diff
                            if f.parent.name.startswith('seed_'):
                                s['seed'] = int(f.parent.name.replace('seed_', ''))
                            raw.append(s)

    grouped: Dict[tuple, List[Dict]] = {}
    for s in raw:
        key = (s.get('task'), s.get('difficulty'), s.get('method'))
        grouped.setdefault(key, []).append(s)

    summaries = []
    for (task, diff, method), items in grouped.items():
        merged = dict(items[0])
        merged['task'] = task
        merged['difficulty'] = diff
        merged['method'] = method
        merged['n_seeds'] = len(items)
        for key in set().union(*(item.keys() for item in items)):
            vals = [item[key] for item in items if isinstance(item.get(key), (int, float))]
            if vals:
                merged[key] = float(np.mean(vals))
                if len(vals) > 1:
                    merged[f'{key}_across_seed_std'] = float(np.std(vals))
        summaries.append(merged)
    return summaries


def load_episode_results(results_dir: Path, task: str, diff: str,
                         method: str) -> Optional[List[Dict]]:
    """Load per-episode results."""
    base = results_dir / task / diff / method
    candidates = [
        *base.glob(f'seed_*/{method}_episodes.json'),
        *base.glob('seed_*/pid_episodes.json'),
        base / f'{method}_results.json',
        base / f'{method}_episodes.json',
        base / 'pid_results.json',
        base / 'pid_episodes.json',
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
        subheader += r' & Return & Success'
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
                if s and 'return_mean' in s:
                    if s['return_mean'] > best_reward:
                        best_reward = s['return_mean']
                        best_method = m

            for m in METHODS:
                s = lookup.get((task, diff, METHOD_LABELS[m]))
                if s and 'return_mean' in s:
                    r_str = f'{s["return_mean"]:.0f}'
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
            ('return_mean', 'Mean Return'),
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
                        if metric == 'return_mean':
                            errs.append(s.get('return_std', 0))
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
                       yerr=errs if metric == 'return_mean' else None,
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

    fig, axes = plt.subplots(1, len(TASKS), figsize=(5 * len(TASKS), 4))
    axes = np.atleast_1d(axes)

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

    fig, axes = plt.subplots(1, len(TASKS), figsize=(5 * len(TASKS), 4))
    axes = np.atleast_1d(axes)

    for task_idx, task in enumerate(TASKS):
        ax = axes[task_idx]

        for method in ['ppo', 'res_ppo', 'ar_ppo']:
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
    print(f"{'Task':<22} {'Diff':<10} {'Method':<10} {'Return':>12} {'Success':>10} {'Length':>10}")
    print(f"{'-'*100}")

    for task in TASKS:
        for diff in DIFFICULTIES:
            for method in METHODS:
                for s in summaries:
                    if (s.get('task') == task and
                        s.get('difficulty') == diff and
                        s.get('method') == METHOD_LABELS[method]):
                        r = s.get('return_mean', 0)
                        r_std = s.get('return_std', 0)
                        sc = s.get('success_rate', 0)
                        length = s.get('length_mean', 0)
                        gate = s.get('gate_value_mean', None)
                        gate_str = f" g={gate:.3f}" if gate is not None else ""
                        print(f"{task:<22} {diff:<10} {METHOD_LABELS[method]:<10} "
                              f"{r:>8.1f}±{r_std:<4.0f} {sc:>9.1%} "
                              f"{length:>10.0f}{gate_str}")
            print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', default=str(RESULT_ROOT / 'paper'))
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
