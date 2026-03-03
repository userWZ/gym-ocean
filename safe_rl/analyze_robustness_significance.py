#!/usr/bin/env python3
"""基于鲁棒性明细结果做显著性分析（TP-SPO vs baselines）。"""

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze robustness significance for TP-SPO")
    parser.add_argument("--input-dir", type=str, required=True, help="robustness 结果目录")
    parser.add_argument(
        "--metrics",
        type=str,
        default="reward,csr",
        help="逗号分隔指标：reward,csr",
    )
    parser.add_argument("--bootstrap", type=int, default=20000, help="bootstrap 次数")
    parser.add_argument("--seed", type=int, default=20260228, help="随机种子")
    return parser.parse_args()


def _load_seed_level_data(input_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(input_dir.glob("detail_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        model = data["model"]
        scenario_key = data["scenario_key"]
        episodes = data["result"]["episodes"]

        by_seed: Dict[int, List[dict]] = {}
        for ep in episodes:
            by_seed.setdefault(int(ep["seed"]), []).append(ep)

        for seed, eps in by_seed.items():
            reward = float(np.mean([e["reward"] for e in eps]))
            total_steps = int(sum(e["steps"] for e in eps))
            total_violations = int(sum(e["constraint_violations"] for e in eps))
            csr = 1.0 - (total_violations / total_steps) if total_steps > 0 else 1.0
            rows.append(
                {
                    "model": model,
                    "scenario_key": scenario_key,
                    "seed": seed,
                    "reward": reward,
                    "csr": csr,
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("未找到可用 detail_*.json 结果")
    return df


def _paired_arrays(df: pd.DataFrame, baseline: str, metric: str) -> Tuple[np.ndarray, np.ndarray]:
    key_cols = ["scenario_key", "seed"]
    left = df[df["model"] == "TP-SPO"][key_cols + [metric]].rename(columns={metric: "tp"})
    right = df[df["model"] == baseline][key_cols + [metric]].rename(columns={metric: "base"})
    merged = left.merge(right, on=key_cols, how="inner")
    if merged.empty:
        raise RuntimeError(f"没有可配对样本: TP-SPO vs {baseline}, metric={metric}")
    return merged["tp"].to_numpy(), merged["base"].to_numpy()


def _permutation_paired(diff: np.ndarray, n_perm: int, rng: np.random.Generator) -> Tuple[float, float]:
    observed = float(np.mean(diff))
    n = len(diff)

    if n <= 20:
        means = []
        for bits in itertools.product([-1.0, 1.0], repeat=n):
            signs = np.array(bits)
            means.append(float(np.mean(signs * diff)))
        means = np.array(means)
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        means = (signs * diff).mean(axis=1)

    p_two = float(np.mean(np.abs(means) >= abs(observed)))
    p_greater = float(np.mean(means >= observed))
    return p_two, p_greater


def _sign_test_greater(diff: np.ndarray) -> float:
    non_zero = diff[diff != 0]
    n = len(non_zero)
    if n == 0:
        return 1.0
    k = int(np.sum(non_zero > 0))
    p = 0.0
    for i in range(k, n + 1):
        p += math.comb(n, i) * (0.5 ** n)
    return float(p)


def _bootstrap_ci_mean(diff: np.ndarray, n_boot: int, rng: np.random.Generator) -> Tuple[float, float]:
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    low = float(np.quantile(means, 0.025))
    high = float(np.quantile(means, 0.975))
    return low, high


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    input_dir = Path(args.input_dir)
    df = _load_seed_level_data(input_dir)

    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    baselines = [m for m in sorted(df["model"].unique()) if m != "TP-SPO"]

    rows = []
    for metric in metrics:
        for baseline in baselines:
            tp, base = _paired_arrays(df, baseline, metric)
            diff = tp - base

            p_two, p_greater = _permutation_paired(diff, n_perm=200000, rng=rng)
            p_sign = _sign_test_greater(diff)
            ci_low, ci_high = _bootstrap_ci_mean(diff, n_boot=args.bootstrap, rng=rng)

            std_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
            effect_dz = float(np.mean(diff) / std_diff) if std_diff > 1e-12 else float("inf")

            wins = int(np.sum(diff > 0))
            ties = int(np.sum(diff == 0))
            losses = int(np.sum(diff < 0))

            rows.append(
                {
                    "metric": metric,
                    "baseline": baseline,
                    "n_pairs": len(diff),
                    "mean_diff_tp_minus_base": float(np.mean(diff)),
                    "std_diff": std_diff,
                    "effect_size_dz": effect_dz,
                    "p_permutation_two_sided": p_two,
                    "p_permutation_one_sided_greater": p_greater,
                    "p_sign_test_one_sided_greater": p_sign,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                }
            )

    out_df = pd.DataFrame(rows)
    out_df = out_df.sort_values(["metric", "mean_diff_tp_minus_base"], ascending=[True, False])

    csv_path = input_dir / "significance_summary.csv"
    out_df.to_csv(csv_path, index=False)

    md_path = input_dir / "significance_summary.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# TP-SPO 鲁棒性显著性检验\n\n")
        f.write(f"- 输入目录: `{input_dir}`\n")
        f.write("- 配对单元: (scenario_key, seed)\n")
        f.write("- 指标: reward, csr\n\n")
        f.write("## 结果表\n\n")
        f.write("```csv\n")
        f.write(out_df.to_csv(index=False))
        f.write("```\n")
        f.write("\n")

    print(f"Saved: {csv_path}")
    print(f"Saved: {md_path}")
    print("\nTop rows:")
    print(out_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
