"""
潮流 PINN 训练主脚本

运行示例:
    # 完整训练
    conda run -n auv python pinn/train_tidal_pinn.py

    # 快速测试（100 轮 Adam）
    conda run -n auv python pinn/train_tidal_pinn.py --quick_test

    # 自定义参数
    conda run -n auv python pinn/train_tidal_pinn.py \
        --n_epochs_adam 3000 --n_epochs_lbfgs 300 \
        --max_velocity 1.5 --n_buoys 5 \
        --save_path pinn/checkpoints/tidal_pinn
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")  # 无 GUI 环境下使用非交互后端
import matplotlib.pyplot as plt
import numpy as np
import torch

# 确保项目根目录在路径中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.swe_pinn import (
    TidalPINN,
    TidalPredictor,
    TidalPINNTrainer,
    TidalCurrentGenerator,
    TidalRegionConfig,
    SparseBuoySampler,
    SWECompositeLoss,
)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="潮流 PINN 训练脚本")
    parser.add_argument("--n_epochs_adam", type=int, default=2000,
                        help="Adam 训练轮数（默认 2000）")
    parser.add_argument("--n_epochs_lbfgs", type=int, default=300,
                        help="L-BFGS 训练轮数（默认 300，0 则跳过）")
    parser.add_argument("--lr_adam", type=float, default=1e-3,
                        help="Adam 初始学习率（默认 1e-3）")
    parser.add_argument("--max_velocity", type=float, default=1.2,
                        help="M2 分潮最大流速 m/s（默认 1.2）")
    parser.add_argument("--n_buoys", type=int, default=5,
                        help="浮标数量（默认 5）")
    parser.add_argument("--generator_seed", type=int, default=42,
                        help="潮流生成器与浮标布局随机种子（默认 42）")
    parser.add_argument("--save_path", type=str, default="pinn/checkpoints/tidal_pinn",
                        help="模型保存路径前缀")
    parser.add_argument("--quick_test", action="store_true",
                        help="快速测试模式（100 轮 Adam，跳过 L-BFGS）")
    parser.add_argument("--device", type=str, default="cpu",
                        choices=["cpu", "cuda", "mps"],
                        help="训练设备")
    parser.add_argument("--train_hours", type=float, default=40.0,
                        help="训练数据截止时间（h），之后的时段作为预测测试集，默认 40h")
    parser.add_argument("--total_hours", type=float, default=50.0,
                        help="仿真总时长（h），默认 50h 覆盖约 4 个 M2 周期")
    parser.add_argument("--hidden_dim", type=int, default=128,
                        help="PINN 隐藏层宽度（默认 128，较大网络用 256）")
    parser.add_argument("--num_layers", type=int, default=4,
                        help="PINN 融合 MLP 层数（默认 4，较大网络用 6）")
    parser.add_argument("--alpha_swe", type=float, default=1.0,
                        help="SWE 残差损失权重（Pure NN 可设 0）")
    parser.add_argument("--alpha_data", type=float, default=10.0,
                        help="数据拟合损失权重")
    parser.add_argument("--alpha_bc", type=float, default=0.0,
                        help="边界损失权重（第一阶段默认关闭）")
    parser.add_argument("--n_boundary_samples", type=int, default=256,
                        help="开边界采样点数（每侧），0 则关闭边界采样")
    parser.add_argument("--pure_nn", action="store_true",
                        help="Pure NN 消融：关闭 PDE 与边界物理损失，只保留数据拟合")
    return parser.parse_args()


def build_training_data(
    generator: TidalCurrentGenerator,
    sampler: SparseBuoySampler,
    t_range_h: tuple = (0.0, 50.0),
    n_time_samples: int = 48,
) -> None:
    """
    从浮标位置采样训练数据并加入 sampler

    Args:
        generator: 潮流生成器（地面真值，仅用于生成稀疏测量）
        sampler: SparseBuoySampler（数据将被追加）
        t_range_h: 时间范围（小时）
        n_time_samples: 采样时间点数（约等于测量频率）
    """
    t_array = np.linspace(t_range_h[0], t_range_h[1], n_time_samples)
    buoy_data = generator.sample_buoys(t_array, noise_std=0.03)
    sampler.add_buoy_data(buoy_data)
    print(f"已添加浮标数据: {sampler.n_observations} 个观测点 "
          f"（{len(t_array)} 个时间步 × {sampler.n_buoy_obs // len(t_array)} 个浮标）")


def build_open_boundary_tensors(
    generator: TidalCurrentGenerator,
    sampler: SparseBuoySampler,
    train_hours: float,
    n_samples_per_side: int = 256,
) -> dict:
    """
    构建第一阶段可用的开边界弱监督张量。

    当前解析潮流生成器并未严格满足岸线无穿透条件，因此第三轮机制实验
    先只启用左右开边界的真值弱监督，不强行加入与生成器不一致的 coast loss。
    """
    if n_samples_per_side <= 0:
        return {}

    cfg = generator.config
    rng = np.random.RandomState(123)

    y_left = rng.uniform(cfg.y_min, cfg.y_max, n_samples_per_side)
    y_right = rng.uniform(cfg.y_min, cfg.y_max, n_samples_per_side)
    t_left = rng.uniform(0.0, train_hours, n_samples_per_side)
    t_right = rng.uniform(0.0, train_hours, n_samples_per_side)

    x_left = np.full(n_samples_per_side, cfg.x_min, dtype=np.float32)
    x_right = np.full(n_samples_per_side, cfg.x_max, dtype=np.float32)

    u_left, v_left = generator.get_velocity(x_left, y_left, t_left)
    u_right, v_right = generator.get_velocity(x_right, y_right, t_right)

    x = np.concatenate([x_left, x_right]).astype(np.float32)
    y = np.concatenate([y_left, y_right]).astype(np.float32)
    t = np.concatenate([t_left, t_right]).astype(np.float32)
    u = np.concatenate([u_left, u_right]).astype(np.float32)
    v = np.concatenate([v_left, v_right]).astype(np.float32)

    return {
        "open_x": torch.tensor(x / sampler.x_scale, dtype=torch.float32, device=sampler.device),
        "open_y": torch.tensor(y / sampler.y_scale, dtype=torch.float32, device=sampler.device),
        "open_t": torch.tensor(t / sampler.t_scale, dtype=torch.float32, device=sampler.device),
        "open_u": torch.tensor(u, dtype=torch.float32, device=sampler.device),
        "open_v": torch.tensor(v, dtype=torch.float32, device=sampler.device),
    }


def evaluate_reconstruction(
    predictor: TidalPredictor,
    generator: TidalCurrentGenerator,
    t_eval: float = 6.21,  # M2 半周期：约 6.21 小时
    nx: int = 40,
    ny: int = 20,
    save_prefix: str = "pinn/results/field_compare",
) -> dict:
    """
    评估 PINN 流场重建精度（与地面真值对比）

    Args:
        predictor: 已训练的 TidalPredictor
        generator: 地面真值生成器（仅此处用于评估）
        t_eval: 评估时刻（小时）
        save_prefix: 图像保存路径前缀

    Returns:
        包含 MAE, RMSE, Rel_L2 的字典
    """
    config = generator.config

    # 地面真值
    true_field = generator.get_field(t_eval, nx=nx, ny=ny)

    # PINN 预测
    pred_field = predictor.predict_field(
        t=t_eval, nx=nx, ny=ny,
        x_range=(config.x_min, config.x_max),
        y_range=(config.y_min, config.y_max),
    )

    u_true = true_field["u_field"]
    v_true = true_field["v_field"]
    u_pred = pred_field["u_field"]
    v_pred = pred_field["v_field"]

    # 计算误差
    speed_true = np.sqrt(u_true ** 2 + v_true ** 2)
    speed_pred = np.sqrt(u_pred ** 2 + v_pred ** 2)
    err = np.sqrt((u_true - u_pred) ** 2 + (v_true - v_pred) ** 2)

    mae = float(np.mean(np.abs(u_true - u_pred)) + np.mean(np.abs(v_true - v_pred)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    rel_l2 = float(
        np.linalg.norm(err) / (np.linalg.norm(speed_true) + 1e-10)
    )

    print(f"\n=== 流场重建评估（t = {t_eval:.2f} h）===")
    print(f"  MAE:    {mae:.4f} m/s")
    print(f"  RMSE:   {rmse:.4f} m/s")
    print(f"  Rel L2: {rel_l2:.4f} ({rel_l2*100:.1f}%)")

    # 可视化对比图
    os.makedirs(os.path.dirname(save_prefix) if os.path.dirname(save_prefix) else ".", exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"潮流场重建对比（t = {t_eval:.2f} h）", fontsize=12)

    x_grid = true_field["x_grid"] / 1000  # 转为 km
    y_grid = true_field["y_grid"] / 1000

    vmax = float(np.max(speed_true)) * 1.1

    # 真值
    im0 = axes[0].pcolormesh(x_grid, y_grid, speed_true, vmin=0, vmax=vmax, cmap="viridis")
    axes[0].quiver(x_grid[::3, ::3], y_grid[::3, ::3],
                  u_true[::3, ::3], v_true[::3, ::3], scale=5)
    axes[0].set_title("地面真值")
    plt.colorbar(im0, ax=axes[0], label="流速 m/s")

    # PINN 预测
    im1 = axes[1].pcolormesh(x_grid, y_grid, speed_pred, vmin=0, vmax=vmax, cmap="viridis")
    axes[1].quiver(x_grid[::3, ::3], y_grid[::3, ::3],
                  u_pred[::3, ::3], v_pred[::3, ::3], scale=5)
    axes[1].set_title(f"PINN 预测（Rel L2={rel_l2*100:.1f}%）")
    plt.colorbar(im1, ax=axes[1], label="流速 m/s")

    # 误差
    im2 = axes[2].pcolormesh(x_grid, y_grid, err, vmin=0, cmap="RdYlGn_r")
    # 标注浮标位置
    buoy_pos = generator.config.buoy_positions
    if buoy_pos is not None:
        axes[2].scatter(buoy_pos[:, 0] / 1000, buoy_pos[:, 1] / 1000,
                       c="blue", marker="^", s=80, zorder=5, label="浮标")
        axes[2].legend()
    axes[2].set_title(f"误差分布（RMSE={rmse:.3f} m/s）")
    plt.colorbar(im2, ax=axes[2], label="误差 m/s")

    for ax in axes:
        ax.set_xlabel("x (km)")
        ax.set_ylabel("y (km)")

    plt.tight_layout()
    save_path = f"{save_prefix}_t{t_eval:.1f}h.png"
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"对比图已保存: {save_path}")

    return {"mae": mae, "rmse": rmse, "rel_l2": rel_l2}


def plot_training_history(history: dict, save_path: str = "pinn/results/training_loss.png"):
    """绘制训练损失曲线"""
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    if history.get("total"):
        axes[0].semilogy(history["total"], label="total", alpha=0.8)
        axes[0].semilogy(history.get("swe", []), label="SWE 残差", alpha=0.8)
        axes[0].semilogy(history.get("data", []), label="数据拟合", alpha=0.8)
        axes[0].set_title("训练损失曲线")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss（对数尺度）")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"训练曲线已保存: {save_path}")


def main():
    args = parse_args()

    if args.quick_test:
        args.n_epochs_adam = 100
        args.n_epochs_lbfgs = 0
        print("=== 快速测试模式（100 轮 Adam）===")

    if args.pure_nn:
        args.alpha_swe = 0.0
        args.alpha_bc = 0.0
        print("=== Pure NN 模式：关闭 SWE 残差与边界损失 ===")

    # -------------------------------------------------------
    # 1. 创建潮流生成器（地面真值，PINN 训练时不直接访问完整流场）
    # -------------------------------------------------------
    config = TidalRegionConfig.make_strait_scenario(
        max_velocity=args.max_velocity,
        n_buoys=args.n_buoys,
        seed=args.generator_seed,
    )
    generator = TidalCurrentGenerator(config, spatial_variation=True, seed=args.generator_seed)

    print(f"\n=== 潮流仿真配置 ===")
    print(f"  区域: {config.x_max/1000:.0f} km × {config.y_max/1000:.0f} km")
    print(f"  分潮数: {len(config.constituents)}")
    print(f"  M2 最大流速: {args.max_velocity} m/s")
    print(f"  浮标数量: {args.n_buoys}")
    print(f"  generator seed: {args.generator_seed}")

    # -------------------------------------------------------
    # 2. 从浮标稀疏采样训练数据（仅给 PINN 稀疏测量！）
    # -------------------------------------------------------
    # t_scale 用 total_hours，使坐标归一化到 [0,1]
    t_scale = args.total_hours
    sampler = SparseBuoySampler(
        x_scale=config.x_max,
        y_scale=config.y_max,
        t_scale=t_scale,
        device=args.device,
    )
    # 只用训练窗口内的浮标数据（0 ~ train_hours）
    n_train_samples = max(12, int(48 * args.train_hours / args.total_hours))
    build_training_data(
        generator, sampler,
        t_range_h=(0.0, args.train_hours),
        n_time_samples=n_train_samples,
    )
    print(f"  训练窗口: 0 ~ {args.train_hours:.0f} h  "
          f"预测窗口（测试集）: {args.train_hours:.0f} ~ {args.total_hours:.0f} h")

    boundary_tensors = {}
    if args.alpha_bc > 0 and not args.pure_nn:
        boundary_tensors = build_open_boundary_tensors(
            generator=generator,
            sampler=sampler,
            train_hours=args.train_hours,
            n_samples_per_side=args.n_boundary_samples,
        )
        print(f"  开边界监督点: {boundary_tensors['open_x'].numel()}")

    # -------------------------------------------------------
    # 3. 构建 PINN 和训练器
    # -------------------------------------------------------
    model = TidalPINN(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        t_scale=t_scale,
        constituents=config.constituents,
    )
    print(f"\n=== TidalPINN 模型 ===")
    print(f"  {model}")

    loss_fn = SWECompositeLoss(
        alpha_swe=args.alpha_swe,
        alpha_data=args.alpha_data,
        alpha_bc=args.alpha_bc,
        H=config.H_mean,
        x_scale=config.x_max,
        t_unit=3600.0 * t_scale,  # t 归一化 [0,1] 对应 total_hours × 3600 秒
    )

    trainer = TidalPINNTrainer(
        model=model,
        loss_fn=loss_fn,
        sampler=sampler,
        n_collocation=2000 if not args.quick_test else 500,
        boundary_tensors=boundary_tensors,
        device=args.device,
    )

    # -------------------------------------------------------
    # 4. 阶段 1：Adam 训练
    # -------------------------------------------------------
    trainer.train_adam(
        n_epochs=args.n_epochs_adam,
        lr=args.lr_adam,
        lr_decay_step=args.n_epochs_adam // 4,
        log_interval=max(1, args.n_epochs_adam // 20),
        save_path=args.save_path,
    )

    # -------------------------------------------------------
    # 5. 阶段 2：L-BFGS 精化
    # -------------------------------------------------------
    if args.n_epochs_lbfgs > 0:
        trainer.train_lbfgs(
            n_epochs=args.n_epochs_lbfgs,
            log_interval=max(1, args.n_epochs_lbfgs // 10),
            save_path=args.save_path,
        )

    # -------------------------------------------------------
    # 6. 保存最终模型
    # -------------------------------------------------------
    final_path = args.save_path + "_final.pt"
    predictor = TidalPredictor(
        model=model,
        x_scale=config.x_max,
        y_scale=config.y_max,
        t_scale=t_scale,
        device=args.device,
    )
    predictor.save(final_path)

    # -------------------------------------------------------
    # 7. 评估：分两段（训练窗口内 + 预测窗口）
    # -------------------------------------------------------
    print(f"\n=== 开始评估 ===")
    # 训练窗口内（内插）
    train_eval_times = np.linspace(0, args.train_hours, 4, endpoint=False).tolist()
    print(f"--- 训练窗口内（内插）{args.train_hours:.0f}h 内 ---")
    for t_eval in train_eval_times:
        evaluate_reconstruction(predictor, generator, t_eval=t_eval)

    # 预测窗口（外推，这才是公平对比 PINN 的地方）
    pred_eval_times = np.linspace(args.train_hours, args.total_hours, 4).tolist()
    print(f"\n--- 预测窗口（外推）{args.train_hours:.0f}~{args.total_hours:.0f}h ---")
    for t_eval in pred_eval_times:
        evaluate_reconstruction(predictor, generator, t_eval=t_eval)

    # 绘制训练曲线
    plot_training_history(trainer.history)

    print(f"\n✅ 训练完成！模型已保存至: {final_path}")
    print(f"   训练窗口: 0 ~ {args.train_hours:.0f} h")
    print(f"   预测窗口: {args.train_hours:.0f} ~ {args.total_hours:.0f} h")


if __name__ == "__main__":
    main()
