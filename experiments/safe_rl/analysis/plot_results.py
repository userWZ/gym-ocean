"""
Plot training results for Safe RL experiments.

Usage:
    python experiments/safe_rl/analysis/plot_results.py --log_dir results/xxx
    python experiments/safe_rl/analysis/plot_results.py --log_dir results/xxx --output figures/
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})


def load_progress(log_dir: str) -> pd.DataFrame:
    """Load training progress from CSV file."""
    csv_path = Path(log_dir) / "progress.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Progress file not found: {csv_path}")
    return pd.read_csv(csv_path)


def smooth(data: np.ndarray, window: int = 10) -> np.ndarray:
    """Smooth data using moving average."""
    if len(data) < window:
        return data
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode='valid')


def plot_training_curves(
    log_dirs: List[str],
    labels: Optional[List[str]] = None,
    output_path: Optional[str] = None,
    smooth_window: int = 10,
) -> plt.Figure:
    """
    Plot training curves from one or more experiments.

    Args:
        log_dirs: List of log directories
        labels: Labels for each experiment
        output_path: Path to save figure
        smooth_window: Window size for smoothing

    Returns:
        Matplotlib figure
    """
    if labels is None:
        labels = [Path(d).name for d in log_dirs]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    colors = plt.cm.tab10.colors

    for i, (log_dir, label) in enumerate(zip(log_dirs, labels)):
        try:
            df = load_progress(log_dir)
        except FileNotFoundError:
            print(f"Warning: Could not load {log_dir}")
            continue

        color = colors[i % len(colors)]

        # Plot reward
        if 'eval/mean_reward' in df.columns:
            ax = axes[0, 0]
            steps = df['step'].values
            rewards = df['eval/mean_reward'].values

            # Remove NaN
            mask = ~np.isnan(rewards)
            steps_valid = steps[mask]
            rewards_valid = rewards[mask]

            if len(rewards_valid) > smooth_window:
                rewards_smooth = smooth(rewards_valid, smooth_window)
                steps_smooth = steps_valid[:len(rewards_smooth)]
                ax.plot(steps_smooth, rewards_smooth, label=label, color=color, linewidth=2)
                ax.fill_between(
                    steps_valid,
                    rewards_valid - df['eval/std_reward'].values[mask],
                    rewards_valid + df['eval/std_reward'].values[mask],
                    alpha=0.2, color=color
                )
            else:
                ax.plot(steps_valid, rewards_valid, label=label, color=color, linewidth=2)

            ax.set_xlabel('Timesteps')
            ax.set_ylabel('Mean Reward')
            ax.set_title('Evaluation Reward')
            ax.legend()

        # Plot cost
        if 'eval/mean_cost' in df.columns:
            ax = axes[0, 1]
            steps = df['step'].values
            costs = df['eval/mean_cost'].values

            mask = ~np.isnan(costs)
            steps_valid = steps[mask]
            costs_valid = costs[mask]

            if len(costs_valid) > smooth_window:
                costs_smooth = smooth(costs_valid, smooth_window)
                steps_smooth = steps_valid[:len(costs_smooth)]
                ax.plot(steps_smooth, costs_smooth, label=label, color=color, linewidth=2)
            else:
                ax.plot(steps_valid, costs_valid, label=label, color=color, linewidth=2)

            ax.axhline(y=25.0, color='red', linestyle='--', label='Cost Limit' if i == 0 else None)
            ax.set_xlabel('Timesteps')
            ax.set_ylabel('Mean Cost')
            ax.set_title('Evaluation Cost')
            ax.legend()

        # Plot success rate
        if 'eval/success_rate' in df.columns:
            ax = axes[1, 0]
            steps = df['step'].values
            success = df['eval/success_rate'].values

            mask = ~np.isnan(success)
            steps_valid = steps[mask]
            success_valid = success[mask]

            if len(success_valid) > smooth_window:
                success_smooth = smooth(success_valid, smooth_window)
                steps_smooth = steps_valid[:len(success_smooth)]
                ax.plot(steps_smooth, success_smooth, label=label, color=color, linewidth=2)
            else:
                ax.plot(steps_valid, success_valid, label=label, color=color, linewidth=2)

            ax.set_xlabel('Timesteps')
            ax.set_ylabel('Success Rate (%)')
            ax.set_title('Task Success Rate')
            ax.set_ylim([0, 105])
            ax.legend()

        # Plot Lagrange multiplier
        if 'train/lagrangian_multiplier' in df.columns:
            ax = axes[1, 1]
            steps = df['step'].values
            lambda_vals = df['train/lagrangian_multiplier'].values

            mask = ~np.isnan(lambda_vals)
            steps_valid = steps[mask]
            lambda_valid = lambda_vals[mask]

            ax.plot(steps_valid, lambda_valid, label=label, color=color, linewidth=2)
            ax.set_xlabel('Timesteps')
            ax.set_ylabel('Lagrange Multiplier')
            ax.set_title('Lagrange Multiplier (lambda)')
            ax.legend()

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path)
        print(f"Figure saved to: {output_path}")

    return fig


def plot_cost_analysis(
    log_dir: str,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot detailed cost analysis for a single experiment.

    Args:
        log_dir: Log directory
        output_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    df = load_progress(log_dir)

    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(3, 2, figure=fig)

    # Training cost over time
    ax1 = fig.add_subplot(gs[0, 0])
    if 'train/mean_episode_cost' in df.columns:
        steps = df['step'].values
        costs = df['train/mean_episode_cost'].values
        mask = ~np.isnan(costs)
        ax1.plot(steps[mask], costs[mask], 'b-', alpha=0.5, linewidth=1)
        if len(costs[mask]) > 20:
            ax1.plot(steps[mask][:len(smooth(costs[mask], 20))],
                    smooth(costs[mask], 20), 'b-', linewidth=2, label='Smoothed')
        ax1.axhline(y=25.0, color='red', linestyle='--', label='Cost Limit')
        ax1.set_xlabel('Timesteps')
        ax1.set_ylabel('Episode Cost')
        ax1.set_title('Training Episode Cost')
        ax1.legend()

    # Cost violation rate
    ax2 = fig.add_subplot(gs[0, 1])
    if 'train/cost_violation' in df.columns:
        steps = df['step'].values
        violations = df['train/cost_violation'].values
        mask = ~np.isnan(violations)
        ax2.plot(steps[mask], violations[mask], 'r-', alpha=0.5, linewidth=1)
        if len(violations[mask]) > 20:
            ax2.plot(steps[mask][:len(smooth(violations[mask], 20))],
                    smooth(violations[mask], 20), 'r-', linewidth=2)
        ax2.set_xlabel('Timesteps')
        ax2.set_ylabel('Cost Violation')
        ax2.set_title('Cost Constraint Violation')

    # Constraint satisfaction over eval
    ax3 = fig.add_subplot(gs[1, 0])
    if 'eval/constraint_satisfaction' in df.columns:
        steps = df['step'].values
        satisfaction = df['eval/constraint_satisfaction'].values
        mask = ~np.isnan(satisfaction)
        ax3.plot(steps[mask], satisfaction[mask], 'g-', marker='o', markersize=4, linewidth=2)
        ax3.set_xlabel('Timesteps')
        ax3.set_ylabel('Satisfaction Rate (%)')
        ax3.set_title('Constraint Satisfaction Rate (Eval)')
        ax3.set_ylim([0, 105])

    # Policy vs Value loss
    ax4 = fig.add_subplot(gs[1, 1])
    if 'train/policy_loss' in df.columns and 'train/value_loss' in df.columns:
        steps = df['step'].values
        policy_loss = df['train/policy_loss'].values
        value_loss = df['train/value_loss'].values

        mask_p = ~np.isnan(policy_loss)
        mask_v = ~np.isnan(value_loss)

        ax4.plot(steps[mask_p], policy_loss[mask_p], 'b-', alpha=0.7, label='Policy Loss')
        ax4.plot(steps[mask_v], value_loss[mask_v], 'orange', alpha=0.7, label='Value Loss')
        ax4.set_xlabel('Timesteps')
        ax4.set_ylabel('Loss')
        ax4.set_title('Training Losses')
        ax4.legend()

    # Cost value loss
    ax5 = fig.add_subplot(gs[2, 0])
    if 'train/cost_value_loss' in df.columns:
        steps = df['step'].values
        cost_value_loss = df['train/cost_value_loss'].values
        mask = ~np.isnan(cost_value_loss)
        ax5.plot(steps[mask], cost_value_loss[mask], 'purple', alpha=0.7, linewidth=2)
        ax5.set_xlabel('Timesteps')
        ax5.set_ylabel('Cost Value Loss')
        ax5.set_title('Cost Value Function Loss')

    # Entropy and KL
    ax6 = fig.add_subplot(gs[2, 1])
    if 'train/entropy' in df.columns:
        steps = df['step'].values
        entropy = df['train/entropy'].values
        mask = ~np.isnan(entropy)
        ax6_twin = ax6.twinx()

        line1 = ax6.plot(steps[mask], entropy[mask], 'g-', alpha=0.7, linewidth=2, label='Entropy')
        ax6.set_xlabel('Timesteps')
        ax6.set_ylabel('Entropy', color='g')

        if 'train/approx_kl' in df.columns:
            kl = df['train/approx_kl'].values
            mask_kl = ~np.isnan(kl)
            line2 = ax6_twin.plot(steps[mask_kl], kl[mask_kl], 'r-', alpha=0.7, linewidth=2, label='Approx KL')
            ax6_twin.set_ylabel('Approx KL', color='r')

            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax6.legend(lines, labels, loc='upper right')

        ax6.set_title('Policy Statistics')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path)
        print(f"Figure saved to: {output_path}")

    return fig


def plot_reward_cost_tradeoff(
    log_dirs: List[str],
    labels: Optional[List[str]] = None,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot reward vs cost tradeoff for multiple experiments.

    Args:
        log_dirs: List of log directories
        labels: Labels for each experiment
        output_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    if labels is None:
        labels = [Path(d).name for d in log_dirs]

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.tab10.colors

    for i, (log_dir, label) in enumerate(zip(log_dirs, labels)):
        try:
            df = load_progress(log_dir)
        except FileNotFoundError:
            continue

        if 'eval/mean_reward' in df.columns and 'eval/mean_cost' in df.columns:
            rewards = df['eval/mean_reward'].dropna().values
            costs = df['eval/mean_cost'].dropna().values

            # Use last N evaluations
            n_points = min(len(rewards), len(costs))
            rewards = rewards[-n_points:]
            costs = costs[-n_points:]

            # Scatter with color gradient (lighter = earlier)
            colors_grad = plt.cm.Blues(np.linspace(0.3, 1.0, n_points))
            ax.scatter(costs, rewards, c=colors_grad, s=50, alpha=0.7, label=label)

            # Mark final point
            ax.scatter([costs[-1]], [rewards[-1]], marker='*', s=200,
                      edgecolors='black', linewidth=1.5, zorder=10)

    # Cost limit line
    ax.axvline(x=25.0, color='red', linestyle='--', label='Cost Limit')

    ax.set_xlabel('Mean Episode Cost')
    ax.set_ylabel('Mean Episode Reward')
    ax.set_title('Reward-Cost Tradeoff')
    ax.legend()

    if output_path:
        plt.savefig(output_path)
        print(f"Figure saved to: {output_path}")

    return fig


def main():
    parser = argparse.ArgumentParser(description='Plot Safe RL training results')
    parser.add_argument(
        '--log_dir',
        type=str,
        nargs='+',
        required=True,
        help='Log directory (or multiple directories for comparison)'
    )
    parser.add_argument(
        '--labels',
        type=str,
        nargs='+',
        default=None,
        help='Labels for each log directory'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output directory for figures'
    )
    parser.add_argument(
        '--smooth_window',
        type=int,
        default=10,
        help='Smoothing window size'
    )

    args = parser.parse_args()

    # Create output directory
    if args.output:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = Path(args.log_dir[0]) / "figures"
        output_dir.mkdir(parents=True, exist_ok=True)

    # Plot training curves
    print("Plotting training curves...")
    plot_training_curves(
        args.log_dir,
        labels=args.labels,
        output_path=str(output_dir / "training_curves.png"),
        smooth_window=args.smooth_window,
    )

    # Plot cost analysis for single experiment
    if len(args.log_dir) == 1:
        print("Plotting cost analysis...")
        plot_cost_analysis(
            args.log_dir[0],
            output_path=str(output_dir / "cost_analysis.png"),
        )

    # Plot reward-cost tradeoff
    print("Plotting reward-cost tradeoff...")
    plot_reward_cost_tradeoff(
        args.log_dir,
        labels=args.labels,
        output_path=str(output_dir / "reward_cost_tradeoff.png"),
    )

    print(f"\nFigures saved to: {output_dir}")
    plt.show()


if __name__ == '__main__':
    main()
