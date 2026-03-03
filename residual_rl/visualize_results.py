#!/usr/bin/env python3
"""
Visualize Residual RL experiment results.

Generates:
  1. Multi-task comparison bar chart
  2. Training curves (per-task)
  3. Scale ablation curve
  4. Episode return distributions (box plot)
  5. Extended training comparison
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

OVERNIGHT_DIR = project_root / 'results' / 'residual_rl' / 'overnight_20260302_010925'
MULTI_TASK_DIR = project_root / 'results' / 'residual_rl' / 'multi_task_20260302_001622'
OUT_DIR = project_root / 'results' / 'residual_rl' / 'figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(OVERNIGHT_DIR / 'summary.json') as f:
    summary = json.load(f)

all_data = np.load(str(OVERNIGHT_DIR / 'all_results.npz'), allow_pickle=True)

TASKS = ['path_following', 'hover', 'trajectory_tracking', 'docking']
TASK_LABELS = ['PathFollowing', 'Hover', 'TrajectoryTracking', 'Docking']
METHODS = ['pid', 'pure_ppo', 'res_ppo']
METHOD_LABELS = ['PID Baseline', 'Pure PPO', 'Residual-PPO']
METHOD_COLORS = ['#607D8B', '#E53935', '#1E88E5']

plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})


# ============================================================
# Fig 1: Multi-task comparison bar chart
# ============================================================
def plot_multi_task_comparison():
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle('Multi-Task Performance: PID vs Pure PPO vs Residual-PPO (200K steps)',
                 fontsize=14, fontweight='bold', y=1.02)

    for idx, (task, label) in enumerate(zip(TASKS, TASK_LABELS)):
        ax = axes[idx]
        means, stds = [], []
        for method in METHODS:
            d = summary[task].get(method, {})
            means.append(d.get('mean_return', 0))
            stds.append(d.get('std_return', 0))

        x = np.arange(len(METHODS))
        bars = ax.bar(x, means, yerr=stds, capsize=5,
                      color=METHOD_COLORS, edgecolor='black', linewidth=0.5,
                      alpha=0.85)

        for bar, m in zip(bars, means):
            yoff = max(stds) * 0.1 if m >= 0 else -max(stds) * 0.15
            ax.text(bar.get_x() + bar.get_width()/2, m + yoff,
                    f'{m:.1f}', ha='center', va='bottom' if m >= 0 else 'top',
                    fontsize=9, fontweight='bold')

        ax.set_title(label, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(['PID', 'PPO', 'Res-PPO'], rotation=0)
        ax.set_ylabel('Episode Return' if idx == 0 else '')
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = OUT_DIR / '01_multi_task_comparison.png'
    plt.savefig(path)
    plt.close()
    print(f'Saved: {path}')


# ============================================================
# Fig 2: Training curves
# ============================================================
def plot_training_curves():
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Training Curves: Pure PPO vs Residual-PPO (200K steps)',
                 fontsize=14, fontweight='bold')

    for idx, (task, label) in enumerate(zip(TASKS, TASK_LABELS)):
        ax = axes[idx // 2][idx % 2]
        task_data = summary[task]

        # PID baseline
        pid_ret = task_data['pid']['mean_return']
        ax.axhline(y=pid_ret, color=METHOD_COLORS[0], linestyle='--',
                    linewidth=2, label=f'PID ({pid_ret:.1f})')

        for method, color, mlabel in [
            ('pure_ppo', METHOD_COLORS[1], 'Pure PPO'),
            ('res_ppo', METHOD_COLORS[2], 'Res-PPO'),
        ]:
            curve = task_data.get(method, {}).get('training_curve', [])
            if curve:
                ts = [c[0] / 1000 for c in curve]
                rets = [c[1] for c in curve]
                ax.plot(ts, rets, marker='o', markersize=4, linewidth=2,
                        color=color, label=mlabel)

        ax.set_title(label, fontweight='bold')
        ax.set_xlabel('Timesteps (K)')
        ax.set_ylabel('Eval Return')
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    path = OUT_DIR / '02_training_curves.png'
    plt.savefig(path)
    plt.close()
    print(f'Saved: {path}')


# ============================================================
# Fig 3: Scale ablation
# ============================================================
def plot_scale_ablation():
    ablation = summary.get('scale_ablation', {})
    if not ablation:
        print('No scale ablation data')
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle('Scale Ablation: Effect of Residual Scale α (PathFollowing, 200K)',
                 fontsize=14, fontweight='bold')

    alphas = []
    means, stds = [], []
    norms = []
    curves = {}

    for key in sorted(ablation.keys()):
        a = float(key.split('_')[1])
        d = ablation[key]
        alphas.append(a)
        means.append(d['mean_return'])
        stds.append(d['std_return'])
        norms.append(d.get('mean_residual_norm', 0) or 0)
        curves[a] = d.get('training_curve', [])

    pid_ret = summary['path_following']['pid']['mean_return']

    # Left: bar chart with error bars
    colors = ['#FFA726' if a != 0.3 else '#1E88E5' for a in alphas]
    bars = ax1.bar(range(len(alphas)), means, yerr=stds, capsize=6,
                   color=colors, edgecolor='black', linewidth=0.5, alpha=0.85)
    ax1.axhline(y=pid_ret, color='#607D8B', linestyle='--', linewidth=2,
                label=f'PID ({pid_ret:.1f})')

    for i, (bar, m, s) in enumerate(zip(bars, means, stds)):
        ax1.text(bar.get_x() + bar.get_width()/2, m - s - 3,
                 f'{m:.1f}', ha='center', va='top', fontsize=9, fontweight='bold')

    ax1.set_xticks(range(len(alphas)))
    ax1.set_xticklabels([f'α={a}' for a in alphas])
    ax1.set_ylabel('Episode Return (50 episodes)')
    ax1.set_title('Evaluation Performance')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    # Right: training curves overlay
    for a in sorted(curves.keys()):
        c = curves[a]
        if c:
            ts = [x[0] / 1000 for x in c]
            rets = [x[1] for x in c]
            lw = 2.5 if a == 0.3 else 1.5
            ax2.plot(ts, rets, marker='o', markersize=3, linewidth=lw,
                     label=f'α={a}')

    ax2.axhline(y=pid_ret, color='#607D8B', linestyle='--', linewidth=2,
                label=f'PID ({pid_ret:.1f})')
    ax2.set_xlabel('Timesteps (K)')
    ax2.set_ylabel('Eval Return')
    ax2.set_title('Training Curves')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    path = OUT_DIR / '03_scale_ablation.png'
    plt.savefig(path)
    plt.close()
    print(f'Saved: {path}')


# ============================================================
# Fig 4: Episode return distributions (box plot)
# ============================================================
def plot_return_distributions():
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Episode Return Distributions (50 episodes each)',
                 fontsize=14, fontweight='bold')

    for idx, (task, label) in enumerate(zip(TASKS, TASK_LABELS)):
        ax = axes[idx // 2][idx % 2]
        data_list = []
        labels = []

        for method, mlabel in zip(METHODS, METHOD_LABELS):
            key = f'{task}_{method}_returns'
            if key in all_data:
                d = all_data[key]
                if hasattr(d, '__len__') and len(d) > 0:
                    data_list.append(d)
                    labels.append(mlabel)

        if data_list:
            bp = ax.boxplot(data_list, labels=labels, patch_artist=True,
                           showmeans=True, meanline=True,
                           meanprops=dict(color='black', linewidth=1.5))
            for patch, color in zip(bp['boxes'], METHOD_COLORS[:len(data_list)]):
                patch.set_facecolor(color)
                patch.set_alpha(0.6)

        ax.set_title(label, fontweight='bold')
        ax.set_ylabel('Episode Return')
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = OUT_DIR / '04_return_distributions.png'
    plt.savefig(path)
    plt.close()
    print(f'Saved: {path}')


# ============================================================
# Fig 5: Extended training (500K) comparison
# ============================================================
def plot_extended_training():
    ext = summary.get('extended_500k', {})
    if not ext:
        print('No extended training data')
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Extended Training: PathFollowing 500K Steps',
                 fontsize=14, fontweight='bold')

    pid_ret = summary['path_following']['pid']['mean_return']

    # Left: training curves
    ax1.axhline(y=pid_ret, color=METHOD_COLORS[0], linestyle='--',
                linewidth=2, label=f'PID ({pid_ret:.1f})')

    for method, color, mlabel in [
        ('pure_ppo', METHOD_COLORS[1], 'Pure PPO'),
        ('res_ppo', METHOD_COLORS[2], 'Res-PPO'),
    ]:
        curve = ext.get(method, {}).get('training_curve', [])
        if curve:
            ts = [c[0] / 1000 for c in curve]
            rets = [c[1] for c in curve]
            ax1.plot(ts, rets, marker='o', markersize=3, linewidth=2,
                     color=color, label=f'{mlabel} ({rets[-1]:.1f})')

    ax1.set_xlabel('Timesteps (K)')
    ax1.set_ylabel('Eval Return')
    ax1.set_title('Training Curves (500K)')
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Right: final comparison bar
    methods_ext = ['PID', 'PPO 200K', 'PPO 500K', 'Res 200K', 'Res 500K']
    vals = [
        pid_ret,
        summary['path_following']['pure_ppo']['mean_return'],
        ext.get('pure_ppo', {}).get('mean_return', 0),
        summary['path_following']['res_ppo']['mean_return'],
        ext.get('res_ppo', {}).get('mean_return', 0),
    ]
    colors_ext = ['#607D8B', '#EF9A9A', '#E53935', '#90CAF9', '#1E88E5']

    bars = ax2.bar(range(len(methods_ext)), vals, color=colors_ext,
                   edgecolor='black', linewidth=0.5, alpha=0.85)
    for bar, v in zip(bars, vals):
        yoff = 3 if v >= 0 else -8
        ax2.text(bar.get_x() + bar.get_width()/2, v + yoff,
                 f'{v:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax2.set_xticks(range(len(methods_ext)))
    ax2.set_xticklabels(methods_ext, rotation=15)
    ax2.set_ylabel('Episode Return')
    ax2.set_title('200K vs 500K Comparison')
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.3)
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = OUT_DIR / '05_extended_training.png'
    plt.savefig(path)
    plt.close()
    print(f'Saved: {path}')


# ============================================================
# Fig 6: Comprehensive summary (single figure)
# ============================================================
def plot_summary_figure():
    fig = plt.figure(figsize=(18, 14))
    gs = gridspec.GridSpec(3, 4, hspace=0.35, wspace=0.3)

    fig.suptitle('Residual RL Experiment Summary', fontsize=16, fontweight='bold', y=0.98)

    # Row 1: Training curves for all 4 tasks
    for idx, (task, label) in enumerate(zip(TASKS, TASK_LABELS)):
        ax = fig.add_subplot(gs[0, idx])
        task_data = summary[task]
        pid_ret = task_data['pid']['mean_return']
        ax.axhline(y=pid_ret, color=METHOD_COLORS[0], linestyle='--', linewidth=1.5)

        for method, color in [('pure_ppo', METHOD_COLORS[1]), ('res_ppo', METHOD_COLORS[2])]:
            curve = task_data.get(method, {}).get('training_curve', [])
            if curve:
                ts = [c[0] / 1000 for c in curve]
                rets = [c[1] for c in curve]
                ax.plot(ts, rets, linewidth=1.5, color=color)

        ax.set_title(label, fontsize=10, fontweight='bold')
        ax.set_xlabel('Steps (K)', fontsize=8)
        if idx == 0:
            ax.set_ylabel('Return', fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.2)

    # Row 2 left: multi-task bar comparison
    ax_bar = fig.add_subplot(gs[1, :2])
    x = np.arange(len(TASKS))
    width = 0.25
    for i, (method, mlabel, color) in enumerate(zip(METHODS, METHOD_LABELS, METHOD_COLORS)):
        vals = [summary[t].get(method, {}).get('mean_return', 0) for t in TASKS]
        ax_bar.bar(x + i*width, vals, width, color=color, label=mlabel,
                   edgecolor='black', linewidth=0.3, alpha=0.85)

    ax_bar.set_xticks(x + width)
    ax_bar.set_xticklabels(TASK_LABELS, fontsize=9)
    ax_bar.set_ylabel('Episode Return')
    ax_bar.set_title('Performance Comparison (200K)', fontweight='bold')
    ax_bar.legend(fontsize=9)
    ax_bar.grid(axis='y', alpha=0.3)

    # Row 2 right: scale ablation
    ablation = summary.get('scale_ablation', {})
    if ablation:
        ax_abl = fig.add_subplot(gs[1, 2:])
        alphas_sorted = sorted(ablation.keys())
        for key in alphas_sorted:
            a = float(key.split('_')[1])
            c = ablation[key].get('training_curve', [])
            if c:
                ts = [x[0] / 1000 for x in c]
                rets = [x[1] for x in c]
                lw = 2.5 if a == 0.3 else 1.2
                ax_abl.plot(ts, rets, linewidth=lw, label=f'α={a}')

        pid_ret = summary['path_following']['pid']['mean_return']
        ax_abl.axhline(y=pid_ret, color='gray', linestyle='--', linewidth=1.5, label='PID')
        ax_abl.set_xlabel('Steps (K)')
        ax_abl.set_ylabel('Return')
        ax_abl.set_title('Scale Ablation (PathFollowing)', fontweight='bold')
        ax_abl.legend(fontsize=8)
        ax_abl.grid(alpha=0.3)

    # Row 3: improvement percentage + sample efficiency
    ax_imp = fig.add_subplot(gs[2, :2])
    improvements = []
    for task in TASKS:
        pid_m = summary[task]['pid']['mean_return']
        res_m = summary[task].get('res_ppo', {}).get('mean_return', 0)
        imp = (res_m - pid_m) / abs(pid_m) * 100 if pid_m != 0 else 0
        improvements.append(imp)

    colors_imp = ['#4CAF50' if v > 0 else '#F44336' for v in improvements]
    bars = ax_imp.barh(TASK_LABELS, improvements, color=colors_imp,
                       edgecolor='black', linewidth=0.5, alpha=0.8)
    for bar, v in zip(bars, improvements):
        ax_imp.text(v + (2 if v >= 0 else -2), bar.get_y() + bar.get_height()/2,
                    f'{v:+.1f}%', va='center', ha='left' if v >= 0 else 'right',
                    fontsize=10, fontweight='bold')
    ax_imp.axvline(x=0, color='black', linewidth=0.8)
    ax_imp.set_xlabel('Improvement over PID (%)')
    ax_imp.set_title('Res-PPO vs PID Improvement', fontweight='bold')
    ax_imp.grid(axis='x', alpha=0.3)

    # Row 3 right: sample efficiency
    ext = summary.get('extended_500k', {})
    if ext:
        ax_eff = fig.add_subplot(gs[2, 2:])
        pid_ret = summary['path_following']['pid']['mean_return']
        ax_eff.axhline(y=pid_ret, color=METHOD_COLORS[0], linestyle='--',
                       linewidth=2, label=f'PID ({pid_ret:.1f})')

        for method, color, mlabel in [
            ('pure_ppo', METHOD_COLORS[1], 'Pure PPO'),
            ('res_ppo', METHOD_COLORS[2], 'Res-PPO'),
        ]:
            curve = ext.get(method, {}).get('training_curve', [])
            if curve:
                ts = [c[0] / 1000 for c in curve]
                rets = [c[1] for c in curve]
                ax_eff.plot(ts, rets, linewidth=2, color=color, label=mlabel)

        ax_eff.set_xlabel('Steps (K)')
        ax_eff.set_ylabel('Return')
        ax_eff.set_title('Sample Efficiency (PF, 500K)', fontweight='bold')
        ax_eff.legend(fontsize=9)
        ax_eff.grid(alpha=0.3)

    path = OUT_DIR / '00_summary.png'
    plt.savefig(path)
    plt.close()
    print(f'Saved: {path}')


if __name__ == '__main__':
    print(f'Output directory: {OUT_DIR}')
    plot_multi_task_comparison()
    plot_training_curves()
    plot_scale_ablation()
    plot_return_distributions()
    plot_extended_training()
    plot_summary_figure()
    print(f'\nAll figures saved to {OUT_DIR}')
