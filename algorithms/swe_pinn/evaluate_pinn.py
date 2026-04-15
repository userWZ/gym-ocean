"""
evaluate_pinn.py - PINN 潮流场重建精度评估脚本（带公平时序分割）

评估逻辑：
  - 训练集：0 ~ train_hours（PINN 见过这段的浮标数据）
  - 测试集（内插）：train_hours 内随机时刻 → 衡量记忆/拟合能力
  - 测试集（外推）：train_hours ~ total_hours → 衡量未来预测能力

基线说明：
  - Zero Baseline：全零预测
  - Climatology：训练窗口的时间均值
  - Linear Interp（内插版）：用训练窗口内离评估时刻最近的浮标测量来插值
  - Linear Interp（外推版）：用最后已知时刻的浮标测量插值到未来（公平！）

用法:
    conda run -n auv python pinn/evaluate_pinn.py \\
        --model pinn/checkpoints/tidal_pinn_final.pt \\
        --train_hours 40 --total_hours 50
"""

import argparse
import os
import sys
import warnings
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

PROJECT_ROOT = Path(__file__).parent.parent.parent
OUTPUT_ROOT = Path(__file__).parent / 'output'
RESULT_ROOT = Path(__file__).parent / 'result'
sys.path.insert(0, str(PROJECT_ROOT))

from algorithms.swe_pinn import (
    TidalPredictor,
    TidalCurrentGenerator,
    TidalRegionConfig,
)
from algorithms.swe_pinn.data.tidal_generator import OMEGA


# -----------------------------------------------------------------------
# 评估指标
# -----------------------------------------------------------------------

def compute_metrics(u_pred, v_pred, u_true, v_true) -> Dict[str, float]:
    """计算流速向量场的重建误差指标"""
    err_u = u_pred - u_true
    err_v = v_pred - v_true
    err_mag = np.sqrt(err_u ** 2 + err_v ** 2)
    true_mag = np.sqrt(u_true ** 2 + v_true ** 2)

    mae = float(np.mean(np.abs(err_u)) + np.mean(np.abs(err_v)))
    rmse = float(np.sqrt(np.mean(err_mag ** 2)))
    rel_l2 = float(np.linalg.norm(err_mag) / (np.linalg.norm(true_mag) + 1e-10))

    return {"mae_ms": mae, "rmse_ms": rmse, "rel_l2_pct": rel_l2 * 100}


# -----------------------------------------------------------------------
# 基线方法（公平版本）
# -----------------------------------------------------------------------

def baseline_zero(shape) -> Tuple[np.ndarray, np.ndarray]:
    """全零预测"""
    return np.zeros(shape), np.zeros(shape)


def baseline_climatology(
    generator: TidalCurrentGenerator,
    x_flat: np.ndarray,
    y_flat: np.ndarray,
    train_hours: float,
    n_samples: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    历史时间均值（只用训练窗口内的历史平均），作为对未来的朴素预测
    """
    t_samples = np.linspace(0.0, train_hours, n_samples)
    u_sum = np.zeros_like(x_flat)
    v_sum = np.zeros_like(x_flat)
    for t in t_samples:
        u_s, v_s = generator.get_velocity(x_flat, y_flat, t)
        u_sum += u_s
        v_sum += v_s
    return u_sum / n_samples, v_sum / n_samples


def baseline_linear_interp_fair(
    generator: TidalCurrentGenerator,
    buoy_positions: np.ndarray,
    x_flat: np.ndarray,
    y_flat: np.ndarray,
    t_eval: float,
    train_hours: float,
    noise_std: float = 0.03,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    公平的线性插值基线：
    - 内插（t_eval <= train_hours）：使用训练窗口内离 t_eval 最近的浮标测量
    - 外推（t_eval > train_hours）：只能使用训练窗口末尾（t=train_hours）的测量来插值
      → 这才是真实部署时外推场景中能做到的最好的非 PINN 方法

    注：原先的实现在评估时刻偷看当前测量，是不公平的。
    """
    bx = buoy_positions[:, 0]
    by = buoy_positions[:, 1]

    # 确定实际可用的最后时刻
    t_available = min(t_eval, train_hours)

    u_meas, v_meas = generator.get_velocity(bx, by, t_available)
    rng = np.random.RandomState(int(t_eval * 100) % 1000)
    u_meas = u_meas + rng.normal(0, noise_std, size=u_meas.shape)
    v_meas = v_meas + rng.normal(0, noise_std, size=v_meas.shape)

    interp_u = LinearNDInterpolator(list(zip(bx, by)), u_meas, fill_value=0.0)
    interp_v = LinearNDInterpolator(list(zip(bx, by)), v_meas, fill_value=0.0)

    return interp_u(x_flat, y_flat), interp_v(x_flat, y_flat)


def build_training_observations(
    generator: TidalCurrentGenerator,
    train_hours: float,
    total_hours: float,
    noise_std: float = 0.03,
) -> np.ndarray:
    """按训练脚本同口径重建训练窗口内的浮标观测。"""
    n_train_samples = max(12, int(48 * train_hours / total_hours))
    t_array = np.linspace(0.0, train_hours, n_train_samples)
    return generator.sample_buoys(t_array, noise_std=noise_std)


def _safe_linear_interp(
    buoy_positions: np.ndarray,
    values: np.ndarray,
    x_flat: np.ndarray,
    y_flat: np.ndarray,
) -> np.ndarray:
    """凸包内线性插值，凸包外退化为最近浮标值。"""
    interp = LinearNDInterpolator(buoy_positions, values, fill_value=np.nan)
    pred = interp(x_flat, y_flat)
    if np.isnan(pred).any():
        query = np.column_stack([x_flat, y_flat])
        deltas = buoy_positions[:, None, :] - query[None, :, :]
        nearest = np.argmin(np.sum(deltas ** 2, axis=-1), axis=0)
        pred = np.where(np.isnan(pred), values[nearest], pred)
    return pred


def prepare_harmonic_baseline(
    train_obs: np.ndarray,
    buoy_positions: np.ndarray,
    constituents: List[str],
) -> Dict[str, np.ndarray]:
    """在每个浮标点分别拟合分潮谐波系数。"""
    unique_times = np.unique(train_obs[:, 2])
    basis_cols = [np.ones_like(unique_times)]
    for c in constituents:
        omega = OMEGA[c]
        basis_cols.append(np.sin(omega * unique_times))
        basis_cols.append(np.cos(omega * unique_times))
    basis = np.column_stack(basis_cols)

    coeff_u = []
    coeff_v = []
    for bx, by in buoy_positions:
        mask = np.isclose(train_obs[:, 0], bx) & np.isclose(train_obs[:, 1], by)
        obs = train_obs[mask]
        obs = obs[np.argsort(obs[:, 2])]
        coeff_u.append(np.linalg.lstsq(basis, obs[:, 3], rcond=None)[0])
        coeff_v.append(np.linalg.lstsq(basis, obs[:, 4], rcond=None)[0])

    return {
        "coeff_u": np.stack(coeff_u),
        "coeff_v": np.stack(coeff_v),
        "constituents": np.array(constituents),
    }


def baseline_harmonic_interp(
    harmonic_model: Dict[str, np.ndarray],
    buoy_positions: np.ndarray,
    x_flat: np.ndarray,
    y_flat: np.ndarray,
    t_eval: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """先调和拟合每个浮标时间序列，再做空间插值。"""
    basis = [1.0]
    for c in harmonic_model["constituents"]:
        omega = OMEGA[str(c)]
        basis.extend([np.sin(omega * t_eval), np.cos(omega * t_eval)])
    basis_vec = np.asarray(basis, dtype=np.float64)

    u_buoy = harmonic_model["coeff_u"] @ basis_vec
    v_buoy = harmonic_model["coeff_v"] @ basis_vec
    u_pred = _safe_linear_interp(buoy_positions, u_buoy, x_flat, y_flat)
    v_pred = _safe_linear_interp(buoy_positions, v_buoy, x_flat, y_flat)
    return u_pred, v_pred


def prepare_gp_baseline(
    train_obs: np.ndarray,
    x_scale: float,
    y_scale: float,
    t_scale: float,
) -> Dict[str, object]:
    """拟合只使用训练窗口观测的时空 GP 基线。"""
    x_train = np.column_stack(
        [train_obs[:, 0] / x_scale, train_obs[:, 1] / y_scale, train_obs[:, 2] / t_scale]
    )
    kernel = (
        ConstantKernel(1.0, constant_value_bounds="fixed")
        * RBF(length_scale=[0.25, 0.25, 0.2], length_scale_bounds="fixed")
        + WhiteKernel(noise_level=0.001, noise_level_bounds="fixed")
    )
    gp_u = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True, optimizer=None)
    gp_v = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True, optimizer=None)
    gp_u.fit(x_train, train_obs[:, 3])
    gp_v.fit(x_train, train_obs[:, 4])
    return {
        "gp_u": gp_u,
        "gp_v": gp_v,
        "x_scale": x_scale,
        "y_scale": y_scale,
        "t_scale": t_scale,
    }


def baseline_gp_spatiotemporal(
    gp_model: Dict[str, object],
    x_flat: np.ndarray,
    y_flat: np.ndarray,
    t_eval: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """时空 GP/Kriging 风格基线，仅使用训练窗口观测。"""
    x_query = np.column_stack(
        [
            x_flat / gp_model["x_scale"],
            y_flat / gp_model["y_scale"],
            np.full_like(x_flat, t_eval / gp_model["t_scale"], dtype=np.float64),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        u_pred = gp_model["gp_u"].predict(x_query)
        v_pred = gp_model["gp_v"].predict(x_query)
    u_pred = np.nan_to_num(u_pred, nan=0.0, posinf=0.0, neginf=0.0)
    v_pred = np.nan_to_num(v_pred, nan=0.0, posinf=0.0, neginf=0.0)
    return u_pred, v_pred


# -----------------------------------------------------------------------
# 主评估函数
# -----------------------------------------------------------------------

def run_evaluation(
    predictor: TidalPredictor,
    generator: TidalCurrentGenerator,
    t_eval_list: List[float],
    train_hours: float,
    total_hours: float,
    nx: int = 40,
    ny: int = 20,
) -> Dict[str, List[Dict]]:
    """评估 PINN 和基线方法在给定时刻列表上的性能"""
    config = generator.config
    buoy_positions = np.array(config.buoy_positions)
    train_obs = build_training_observations(generator, train_hours, total_hours)
    harmonic_model = prepare_harmonic_baseline(train_obs, buoy_positions, config.constituents)
    gp_model = prepare_gp_baseline(
        train_obs,
        x_scale=config.x_max,
        y_scale=config.y_max,
        t_scale=total_hours,
    )

    xs = np.linspace(config.x_min, config.x_max, nx)
    ys = np.linspace(config.y_min, config.y_max, ny)
    x_grid, y_grid = np.meshgrid(xs, ys)
    x_flat = x_grid.ravel()
    y_flat = y_grid.ravel()

    results = {
        "pinn": [],
        "harmonic_interp": [],
        "gp_spatiotemporal": [],
        "climatology": [],
        "linear_interp": [],
        "zero": [],
    }

    for t_eval in t_eval_list:
        true_field = generator.get_field(t_eval, nx=nx, ny=ny)
        u_true = true_field["u_field"].ravel()
        v_true = true_field["v_field"].ravel()

        tag = "外推>" if t_eval > train_hours else "内插 "

        # PINN
        u_pinn, v_pinn = predictor.predict_batch(x_flat, y_flat, np.full_like(x_flat, t_eval))
        m = compute_metrics(u_pinn, v_pinn, u_true, v_true)
        m["t"] = t_eval
        results["pinn"].append(m)

        # Zero
        u_z, v_z = baseline_zero(u_true.shape)
        mz = compute_metrics(u_z, v_z, u_true, v_true)
        mz["t"] = t_eval
        results["zero"].append(mz)

        # Climatology
        u_c, v_c = baseline_climatology(generator, x_flat, y_flat, train_hours)
        mc = compute_metrics(u_c, v_c, u_true, v_true)
        mc["t"] = t_eval
        results["climatology"].append(mc)

        # Linear Interp（公平版本）
        u_l, v_l = baseline_linear_interp_fair(
            generator, buoy_positions, x_flat, y_flat, t_eval, train_hours
        )
        ml = compute_metrics(u_l, v_l, u_true, v_true)
        ml["t"] = t_eval
        results["linear_interp"].append(ml)

        # Harmonic + Spatial Interp
        u_h, v_h = baseline_harmonic_interp(
            harmonic_model, buoy_positions, x_flat, y_flat, t_eval
        )
        mh = compute_metrics(u_h, v_h, u_true, v_true)
        mh["t"] = t_eval
        results["harmonic_interp"].append(mh)

        # GP / Kriging 风格时空统计基线
        u_gp, v_gp = baseline_gp_spatiotemporal(gp_model, x_flat, y_flat, t_eval)
        mg = compute_metrics(u_gp, v_gp, u_true, v_true)
        mg["t"] = t_eval
        results["gp_spatiotemporal"].append(mg)

        print(
            f"t={t_eval:5.1f}h [{tag}]  "
            f"PINN={m['rmse_ms']:.3f}  "
            f"Harm={mh['rmse_ms']:.3f}  "
            f"GP={mg['rmse_ms']:.3f}  "
            f"LinInterp={ml['rmse_ms']:.3f}  "
            f"Clim={mc['rmse_ms']:.3f}  "
            f"Zero={mz['rmse_ms']:.3f}  [RMSE m/s]"
        )

    return results


def print_summary(results: Dict[str, List[Dict]], train_hours: float) -> None:
    """分内插/外推两段汇总"""
    for label, cond in [("内插（训练窗口内）", lambda t: t <= train_hours),
                        ("外推（预测窗口）", lambda t: t > train_hours)]:
        subset = {k: [d for d in v if cond(d["t"])] for k, v in results.items()}
        if not subset["pinn"]:
            continue
        print(f"\n{'='*60}")
        print(f"均值汇总 — {label}")
        print(f"{'='*60}")
        print(f"{'方法':>18s}  {'RMSE(m/s)':>10s}  {'Rel L2%':>8s}")
        print(f"{'-'*60}")
        for key, name in [
            ("pinn", "PINN (ours)"),
            ("harmonic_interp", "Harmonic+Interp"),
            ("gp_spatiotemporal", "GP (spatiotemp)"),
            ("linear_interp", "Linear Interp(fair)"),
            ("climatology", "Climatology"),
            ("zero", "Zero Baseline"),
        ]:
            d = subset[key]
            if not d:
                continue
            rmse = np.mean([x["rmse_ms"] for x in d])
            rel = np.mean([x["rel_l2_pct"] for x in d])
            print(f"{name:>18s}  {rmse:>10.4f}  {rel:>7.1f}%")


def plot_results(
    results: Dict[str, List[Dict]],
    train_hours: float,
    output_dir: str = "pinn/results",
) -> None:
    """绘制 RMSE 随时间变化，用竖线区分训练/预测窗口"""
    fig, ax = plt.subplots(figsize=(11, 4))

    styles = {
        "pinn": ("PINN (ours)", "C0", "-", 2.5),
        "harmonic_interp": ("Harmonic+Interp", "C3", "-", 1.8),
        "gp_spatiotemporal": ("GP (spatiotemp)", "C4", "-", 1.8),
        "linear_interp": ("Linear Interp (fair)", "C1", "--", 1.8),
        "climatology": ("Climatology", "C2", "-.", 1.5),
        "zero": ("Zero Baseline", "gray", ":", 1.2),
    }
    for key, (label, color, ls, lw) in styles.items():
        ts = [d["t"] for d in results[key]]
        rm = [d["rmse_ms"] for d in results[key]]
        ax.plot(ts, rm, color=color, ls=ls, lw=lw, label=label, marker="o", ms=5)

    ax.axvline(x=train_hours, color="red", ls="--", lw=1.5, label=f"训练/预测分界 ({train_hours:.0f}h)")
    ax.axvspan(train_hours, max(d["t"] for d in results["pinn"]),
               alpha=0.08, color="orange", label="预测窗口（外推）")

    ax.set_xlabel("Time (h)")
    ax.set_ylabel("RMSE (m/s)")
    ax.set_title("Flow Field RMSE: PINN vs Baselines（公平时序分割）")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    os.makedirs(output_dir, exist_ok=True)
    path = f"{output_dir}/fair_comparison.png"
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"\n对比图已保存: {path}")


def plot_snapshot_comparison(
    predictor: TidalPredictor,
    generator: TidalCurrentGenerator,
    t_list: List[float],
    train_hours: float,
    output_dir: str = "pinn/results",
) -> None:
    """保存若干时刻快照的流场对比图"""
    config = generator.config
    buoy_pos = np.array(config.buoy_positions)
    nx, ny = 35, 18

    xs = np.linspace(config.x_min, config.x_max, nx)
    ys = np.linspace(config.y_min, config.y_max, ny)
    x_grid, y_grid = np.meshgrid(xs, ys)
    x_flat = x_grid.ravel()
    y_flat = y_grid.ravel()
    xg = x_grid / 1000
    yg = y_grid / 1000

    fig, axes = plt.subplots(
        len(t_list), 2,
        figsize=(12, 3.5 * len(t_list)),
        squeeze=False,
    )
    fig.suptitle("流场快照：地面真值 vs PINN 预测", fontsize=13)

    for row, t_eval in enumerate(t_list):
        tag = f"外推 t={t_eval:.1f}h" if t_eval > train_hours else f"内插 t={t_eval:.1f}h"

        true_field = generator.get_field(t_eval, nx=nx, ny=ny)
        u_true = true_field["u_field"]
        v_true = true_field["v_field"]
        speed_true = np.sqrt(u_true ** 2 + v_true ** 2)

        u_pred, v_pred = predictor.predict_batch(
            x_flat, y_flat, np.full_like(x_flat, t_eval)
        )
        u_pred = u_pred.reshape(ny, nx)
        v_pred = v_pred.reshape(ny, nx)
        speed_pred = np.sqrt(u_pred ** 2 + v_pred ** 2)

        vmax = float(np.max(speed_true)) * 1.1

        for col, (spd, u_f, v_f, title) in enumerate([
            (speed_true, u_true, v_true, f"Ground Truth [{tag}]"),
            (speed_pred, u_pred, v_pred, f"PINN Prediction [{tag}]"),
        ]):
            ax = axes[row][col]
            im = ax.pcolormesh(xg, yg, spd, vmin=0, vmax=vmax, cmap="viridis")
            ax.quiver(xg[::3, ::3], yg[::3, ::3], u_f[::3, ::3], v_f[::3, ::3], scale=5)
            ax.scatter(buoy_pos[:, 0] / 1000, buoy_pos[:, 1] / 1000,
                      c="red", marker="^", s=70, zorder=5)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("x (km)")
            ax.set_ylabel("y (km)")
            plt.colorbar(im, ax=ax, label="m/s")

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    path = f"{output_dir}/snapshot_comparison.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"快照对比图已保存: {path}")


# -----------------------------------------------------------------------
# 主入口
# -----------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="PINN 潮流场公平评估（时序分割）")
    parser.add_argument("--model", type=str, default=str(OUTPUT_ROOT / 'checkpoints' / 'tidal_pinn_final.pt'))
    parser.add_argument("--n_buoys", type=int, default=5)
    parser.add_argument("--max_velocity", type=float, default=1.2)
    parser.add_argument("--generator_seed", type=int, default=42,
                        help="评估所用潮流生成器随机种子，需与模型训练场景一致")
    parser.add_argument("--train_hours", type=float, default=40.0,
                        help="训练数据截止时间（h），需与训练时一致")
    parser.add_argument("--total_hours", type=float, default=50.0,
                        help="总仿真时长（h），需与训练时一致")
    parser.add_argument("--output_dir", type=str, default=str(RESULT_ROOT))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--nx", type=int, default=40)
    parser.add_argument("--ny", type=int, default=20)
    return parser.parse_args()


def main():
    args = parse_args()

    config = TidalRegionConfig.make_strait_scenario(
        max_velocity=args.max_velocity, n_buoys=args.n_buoys, seed=args.generator_seed
    )
    generator = TidalCurrentGenerator(config, spatial_variation=True, seed=args.generator_seed)

    print(f"\n加载模型: {args.model}")
    print(f"评估 generator seed: {args.generator_seed}")
    predictor = TidalPredictor.load(args.model, device=args.device)
    predictor.model.eval()

    # 内插时刻（训练窗口内）
    t_interp = np.linspace(0, args.train_hours, 9, endpoint=False).tolist()
    # 外推时刻（预测窗口，PINN 从未见过）
    t_extrap = np.linspace(args.train_hours, args.total_hours, 5).tolist()
    t_all = t_interp + t_extrap

    print(f"\n训练窗口: 0 ~ {args.train_hours:.0f}h | 预测窗口: {args.train_hours:.0f}~{args.total_hours:.0f}h")
    print(f"评估时刻（内插 {len(t_interp)} + 外推 {len(t_extrap)}）: total {len(t_all)}\n")
    print(f"{'RMSE 对比':^65}")
    print(f"{'─'*65}")

    results = run_evaluation(
        predictor, generator, t_all,
        train_hours=args.train_hours,
        total_hours=args.total_hours,
        nx=args.nx, ny=args.ny,
    )

    print_summary(results, args.train_hours)
    plot_results(results, train_hours=args.train_hours, output_dir=args.output_dir)

    # 选 2 个内插时刻 + 2 个外推时刻做快照
    snapshot_times = [t_interp[2], t_interp[6], t_extrap[1], t_extrap[3]]
    plot_snapshot_comparison(predictor, generator, snapshot_times,
                             train_hours=args.train_hours,
                             output_dir=args.output_dir)

    print(f"\n评估完成！结果保存在 {args.output_dir}/")


if __name__ == "__main__":
    main()
