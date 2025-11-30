"""
Aggregate and summarize experiment results.

Usage:
    python experiments/safe_rl/aggregate_results.py --results_dir results/
    python experiments/safe_rl/aggregate_results.py --results_dir results/ --output summary.csv
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional
import re

import numpy as np
import pandas as pd
import yaml


def load_progress(log_dir: Path) -> Optional[pd.DataFrame]:
    """Load training progress from CSV file."""
    csv_path = log_dir / "progress.csv"
    if csv_path.exists():
        try:
            return pd.read_csv(csv_path)
        except Exception as e:
            print(f"Warning: Could not load {csv_path}: {e}")
    return None


def load_config(log_dir: Path) -> Optional[Dict]:
    """Load experiment config."""
    config_path = log_dir / "config.yaml"
    if config_path.exists():
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            print(f"Warning: Could not load {config_path}: {e}")
    return None


def extract_final_metrics(df: pd.DataFrame) -> Dict:
    """Extract final evaluation metrics from progress dataframe."""
    metrics = {}

    # Get last valid evaluation
    eval_cols = [c for c in df.columns if c.startswith('eval/')]

    for col in eval_cols:
        values = df[col].dropna().values
        if len(values) > 0:
            # Use last value
            metrics[col.replace('eval/', '')] = values[-1]
            # Also compute mean of last 5 evaluations for stability
            if len(values) >= 5:
                metrics[col.replace('eval/', '') + '_last5'] = np.mean(values[-5:])

    # Training metrics
    train_cols = ['train/lagrangian_multiplier', 'train/mean_episode_cost']
    for col in train_cols:
        if col in df.columns:
            values = df[col].dropna().values
            if len(values) > 0:
                metrics[col.replace('train/', '')] = values[-1]

    return metrics


def parse_experiment_name(name: str) -> Dict:
    """Parse experiment info from directory name."""
    info = {
        'experiment': 'unknown',
        'method': 'unknown',
        'seed': None,
        'cost_limit': None,
        'constraints': None,
    }

    # Extract seed
    seed_match = re.search(r'seed(\d+)', name)
    if seed_match:
        info['seed'] = int(seed_match.group(1))

    # Experiment type
    if 'exp1' in name:
        info['experiment'] = 'exp1_main'
        if 'ppo_lag' in name and 'unconstrained' not in name:
            info['method'] = 'PPO-Lagrangian'
        elif 'unconstrained' in name:
            info['method'] = 'PPO-Unconstrained'
        elif 'penalty' in name:
            info['method'] = 'PPO-Penalty'

    elif 'exp2' in name:
        info['experiment'] = 'exp2_cost_limit'
        info['method'] = 'PPO-Lagrangian'
        cost_match = re.search(r'cost_?(\d+)', name)
        if cost_match:
            info['cost_limit'] = int(cost_match.group(1))

    elif 'exp3' in name:
        info['experiment'] = 'exp3_constraints'
        info['method'] = 'PPO-Lagrangian'
        if 'all_constraints' in name:
            info['constraints'] = 'CVAE'
        elif 'collision_velocity_attitude' in name:
            info['constraints'] = 'CVA'
        elif 'collision_velocity' in name:
            info['constraints'] = 'CV'
        elif 'collision_only' in name:
            info['constraints'] = 'C'

    elif 'exp6' in name:
        info['experiment'] = 'exp6_stability'
        info['method'] = 'PPO-Lagrangian'

    # Default parsing from ppo_lag prefix
    if 'ppo_lag_' in name and info['experiment'] == 'unknown':
        info['experiment'] = 'default'
        info['method'] = 'PPO-Lagrangian'

    return info


def aggregate_results(results_dir: str, output_path: Optional[str] = None) -> pd.DataFrame:
    """
    Aggregate results from all experiments.

    Args:
        results_dir: Directory containing experiment results
        output_path: Path to save summary CSV

    Returns:
        DataFrame with aggregated results
    """
    results_dir = Path(results_dir)
    all_results = []

    # Find all experiment directories
    for exp_dir in sorted(results_dir.iterdir()):
        if not exp_dir.is_dir():
            continue

        # Skip non-experiment directories
        if exp_dir.name.startswith('.') or exp_dir.name in ['figures', 'tensorboard']:
            continue

        print(f"Processing: {exp_dir.name}")

        # Load data
        df = load_progress(exp_dir)
        config = load_config(exp_dir)

        if df is None:
            print(f"  Skipping: no progress.csv")
            continue

        # Extract metrics
        metrics = extract_final_metrics(df)

        # Parse experiment info
        exp_info = parse_experiment_name(exp_dir.name)

        # Add config info
        if config:
            if 'cost' in config:
                exp_info['cost_limit'] = config['cost'].get('cost_limit')
            if 'constraints' in config:
                exp_info['enabled_constraints'] = ','.join(config['constraints'].get('enabled', []))
            if 'training' in config:
                exp_info['seed'] = config['training'].get('seed')

        # Combine
        result = {
            'directory': exp_dir.name,
            **exp_info,
            **metrics,
        }

        all_results.append(result)

    # Create DataFrame
    df = pd.DataFrame(all_results)

    # Reorder columns
    priority_cols = ['experiment', 'method', 'seed', 'cost_limit', 'constraints',
                     'mean_reward', 'mean_cost', 'success_rate', 'constraint_satisfaction']
    other_cols = [c for c in df.columns if c not in priority_cols and c != 'directory']
    ordered_cols = [c for c in priority_cols if c in df.columns] + other_cols + ['directory']
    df = df[[c for c in ordered_cols if c in df.columns]]

    # Sort
    df = df.sort_values(['experiment', 'method', 'seed'])

    # Print summary
    print("\n" + "=" * 80)
    print("EXPERIMENT SUMMARY")
    print("=" * 80)

    # Group by experiment
    for exp in df['experiment'].unique():
        exp_df = df[df['experiment'] == exp]
        print(f"\n{exp}:")
        print("-" * 60)

        for method in exp_df['method'].unique():
            method_df = exp_df[exp_df['method'] == method]

            if 'mean_reward' in method_df.columns:
                reward_mean = method_df['mean_reward'].mean()
                reward_std = method_df['mean_reward'].std()
            else:
                reward_mean, reward_std = np.nan, np.nan

            if 'mean_cost' in method_df.columns:
                cost_mean = method_df['mean_cost'].mean()
                cost_std = method_df['mean_cost'].std()
            else:
                cost_mean, cost_std = np.nan, np.nan

            if 'success_rate' in method_df.columns:
                sr_mean = method_df['success_rate'].mean()
            else:
                sr_mean = np.nan

            if 'constraint_satisfaction' in method_df.columns:
                cs_mean = method_df['constraint_satisfaction'].mean()
            else:
                cs_mean = np.nan

            print(f"  {method} (n={len(method_df)}):")
            print(f"    Reward: {reward_mean:.2f} ± {reward_std:.2f}")
            print(f"    Cost:   {cost_mean:.2f} ± {cost_std:.2f}")
            print(f"    Success Rate: {sr_mean:.1f}%")
            print(f"    Constraint Sat.: {cs_mean:.1f}%")

    # Save
    if output_path:
        df.to_csv(output_path, index=False)
        print(f"\nResults saved to: {output_path}")

    return df


def generate_latex_table(df: pd.DataFrame, experiment: str, output_path: Optional[str] = None) -> str:
    """Generate LaTeX table for experiment results."""
    exp_df = df[df['experiment'] == experiment].copy()

    if len(exp_df) == 0:
        return "No data for this experiment"

    # Group by method and compute stats
    stats = []
    for method in exp_df['method'].unique():
        method_df = exp_df[exp_df['method'] == method]

        row = {'Method': method}

        for col in ['mean_reward', 'mean_cost', 'success_rate', 'constraint_satisfaction']:
            if col in method_df.columns:
                values = method_df[col].dropna()
                if len(values) > 0:
                    mean = values.mean()
                    std = values.std() if len(values) > 1 else 0
                    row[col] = f"{mean:.2f} $\\pm$ {std:.2f}"

        stats.append(row)

    stats_df = pd.DataFrame(stats)

    # Generate LaTeX
    latex = stats_df.to_latex(index=False, escape=False)

    if output_path:
        with open(output_path, 'w') as f:
            f.write(latex)
        print(f"LaTeX table saved to: {output_path}")

    return latex


def main():
    parser = argparse.ArgumentParser(description='Aggregate experiment results')
    parser.add_argument(
        '--results_dir',
        type=str,
        default='results',
        help='Directory containing experiment results'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output path for summary CSV'
    )
    parser.add_argument(
        '--latex',
        type=str,
        default=None,
        help='Output path for LaTeX tables'
    )

    args = parser.parse_args()

    # Aggregate results
    df = aggregate_results(
        args.results_dir,
        output_path=args.output or Path(args.results_dir) / 'summary.csv'
    )

    # Generate LaTeX tables if requested
    if args.latex:
        latex_dir = Path(args.latex)
        latex_dir.mkdir(parents=True, exist_ok=True)

        for exp in df['experiment'].unique():
            generate_latex_table(
                df, exp,
                output_path=str(latex_dir / f"table_{exp}.tex")
            )


if __name__ == '__main__':
    main()
