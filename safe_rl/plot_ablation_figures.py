#!/usr/bin/env python3
"""生成 TP-SPO 消融研究图表（Pareto + 机理曲线）。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from tensorboard.backend.event_processing import event_accumulator

sns.set_theme(style="whitegrid", context="talk")


EVAL_PATHS = {
    "TP-SPO Full": "safe_rl/results/E6d_tp_spo_best2m/eval_20eps.json",
    "No Predictive": "safe_rl/results/E6a_ablation_no_predictive/eval_20eps.json",
    "No Dual-Critic": "safe_rl/results/E6b_ablation_no_dual_critic/eval_20eps.json",
    "Fixed Clearance": "safe_rl/results/E6c_ablation_fixed_clearance/eval_20eps.json",
    "No Gradient": "safe_rl/results/E6d_ablation_no_gradient/eval_20eps.json",
}

TB_DIRS = {
    "TP-SPO Full": "safe_rl/results/E6d_tp_spo_best2m/tb_logs/PPO_1",
    "No Predictive": "safe_rl/results/E6a_ablation_no_predictive/tb_logs/PPO_1",
    "No Dual-Critic": "safe_rl/results/E6b_ablation_no_dual_critic/tb_logs/PPO_1",
    "Fixed Clearance": "safe_rl/results/E6c_ablation_fixed_clearance/tb_logs/PPO_1",
    "No Gradient": "safe_rl/results/E6d_ablation_no_gradient/tb_logs/PPO_1",
}

OUTPUT_DIR = Path("evaluation_plots/terrain_following/ablation")


def load_eval_dataframe() -> pd.DataFrame:
    rows: List[Dict] = []
    for model_name, path in EVAL_PATHS.items():
        data = json.loads(Path(path).read_text())
        rows.append(
            {
                "model": model_name,
                "reward": float(data["avg_reward"]),
                "csr": float(data["constraint_satisfaction_rate"]) * 100.0,
                "collision": float(data["collision_rate"]) * 100.0,
                "cte": float(data["avg_cross_track_error"]),
                "clearance_error": float(data["avg_clearance_error"]),
                "progress": float(data["avg_progress"]) * 100.0,
                "min_clearance": float(data["avg_min_clearance"]),
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values("reward", ascending=False).reset_index(drop=True)


def draw_pareto(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # Reward vs CSR
    ax = axes[0]
    sns.scatterplot(data=df, x="csr", y="reward", hue="model", s=180, ax=ax)
    for _, row in df.iterrows():
        ax.annotate(
            row["model"],
            (row["csr"], row["reward"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=10,
        )
    ax.set_title("Pareto: Reward vs CSR")
    ax.set_xlabel("Constraint Satisfaction Rate (%)")
    ax.set_ylabel("Average Reward")

    # Reward vs Min Clearance
    ax2 = axes[1]
    sns.scatterplot(data=df, x="min_clearance", y="reward", hue="model", s=180, ax=ax2, legend=False)
    for _, row in df.iterrows():
        ax2.annotate(
            row["model"],
            (row["min_clearance"], row["reward"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=10,
        )
    ax2.set_title("Pareto: Reward vs Min Clearance")
    ax2.set_xlabel("Average Min Clearance (m)")
    ax2.set_ylabel("Average Reward")

    plt.tight_layout()
    out = OUTPUT_DIR / "pareto_reward_safety.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_ablation_deltas(df: pd.DataFrame) -> None:
    full_row = df[df["model"] == "TP-SPO Full"].iloc[0]
    ablations = df[df["model"] != "TP-SPO Full"].copy()
    ablations["delta_reward"] = ablations["reward"] - full_row["reward"]

    fig, ax = plt.subplots(figsize=(10, 6))
    order = ablations.sort_values("delta_reward")
    sns.barplot(data=order, y="model", x="delta_reward", ax=ax, palette="viridis")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set_title("Ablation Impact on Reward (vs TP-SPO Full)")
    ax.set_xlabel("Δ Reward")
    ax.set_ylabel("Ablation Variant")

    for i, val in enumerate(order["delta_reward"]):
        ax.text(val - 3 if val < 0 else val + 3, i, f"{val:.1f}", va="center", fontsize=10)

    plt.tight_layout()
    out = OUTPUT_DIR / "ablation_reward_delta.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_scalar_series(tb_dir: str, tag: str) -> Tuple[List[int], List[float]]:
    ea = event_accumulator.EventAccumulator(tb_dir)
    ea.Reload()
    events = ea.Scalars(tag)
    steps = [int(e.step) for e in events]
    vals = [float(e.value) for e in events]
    return steps, vals


def draw_mechanism_curves() -> None:
    tags = [
        ("tp_spo/lagrangian_multiplier", "Lagrangian Multiplier λ"),
        ("tp_spo/avg_cost_value", "Average Cost Value V_c"),
        ("tp_spo/avg_predictive_cost", "Average Predictive Cost"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(14, 14), sharex=True)

    for ax, (tag, title) in zip(axes, tags):
        for model_name, tb_dir in TB_DIRS.items():
            steps, vals = load_scalar_series(tb_dir, tag)
            ax.plot(steps, vals, label=model_name, linewidth=2)
        ax.set_title(title)
        ax.set_ylabel(title)
        ax.legend(fontsize=10, ncol=2)

    axes[-1].set_xlabel("Training Steps")
    plt.tight_layout()
    out = OUTPUT_DIR / "mechanism_lambda_vc_cost.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_summary_table(df: pd.DataFrame) -> None:
    out_csv = OUTPUT_DIR / "ablation_summary.csv"
    df.to_csv(out_csv, index=False)


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df_eval = load_eval_dataframe()
    draw_pareto(df_eval)
    draw_ablation_deltas(df_eval)
    draw_mechanism_curves()
    save_summary_table(df_eval)
    print(f"Saved plots to: {OUTPUT_DIR}")
    print(df_eval[["model", "reward", "csr", "collision", "cte", "min_clearance"]].to_string(index=False))
