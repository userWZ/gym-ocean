#!/usr/bin/env python3
"""鲁棒性结果可视化。"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Plot robustness summary figures")
    parser.add_argument("--csv", type=str, required=True, help="robustness_summary.csv 路径")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="evaluation_plots/terrain_following/robustness",
        help="输出目录",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    scenario_order = ["L1", "L2", "L3", "S4"]
    model_order = ["TP-SPO", "LagrangianPPO", "PPO", "CurriculumRL"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Reward 子图
    reward_pivot = (
        df.pivot(index="scenario_key", columns="model", values="reward")
        .reindex(scenario_order)
        .reindex(columns=model_order)
    )
    reward_pivot.plot(kind="bar", ax=axes[0], width=0.8)
    axes[0].set_title("Robustness: Reward Across Scenarios")
    axes[0].set_xlabel("Scenario")
    axes[0].set_ylabel("Avg Reward")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(title="Model", fontsize=9)

    # CSR 子图
    csr_pivot = (
        df.pivot(index="scenario_key", columns="model", values="csr")
        .reindex(scenario_order)
        .reindex(columns=model_order)
        * 100.0
    )
    csr_pivot.plot(kind="bar", ax=axes[1], width=0.8)
    axes[1].set_title("Robustness: Constraint Satisfaction Rate")
    axes[1].set_xlabel("Scenario")
    axes[1].set_ylabel("CSR (%)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(title="Model", fontsize=9)

    plt.tight_layout()
    out_path = out_dir / "robustness_reward_csr.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
