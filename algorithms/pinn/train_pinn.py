"""
PINN训练脚本

使用Current仿真数据训练物理信息神经网络。

用法:
    python pinn/train_pinn.py [--config CONFIG_PATH]

输出:
    - 训练好的PINN模型检查点
    - 训练日志（可选TensorBoard）
    - 评估报告
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

OUTPUT_ROOT = Path(__file__).parent / 'output'

from gym_ocean.pinn import FlowFieldPINN, OceanPredictor, PINNTrainer
from gym_ocean.pinn.data import TrainingSampler, SimulationDataGenerator
from gym_ocean.pinn.models.losses import CompositeLoss
from gym_ocean.environment.current import Current


def create_ocean_environment(preset: str = "moderate") -> Current:
    """创建洋流仿真环境"""
    print(f"创建洋流环境: preset={preset}")
    ocean_env = Current.from_preset(preset)
    ocean_env.reset()
    return ocean_env


def generate_training_data(
    ocean_env: Current,
    bounds: dict,
    time_range: tuple,
    n_samples: int = 20000,
    noise_std: float = 0.05,
) -> dict:
    """
    从仿真环境生成PINN训练数据
    
    Args:
        ocean_env: 洋流仿真环境
        bounds: 空间边界 {'x': (min, max), 'y': ..., 'z': ...}
        time_range: 时间范围 (t_min, t_max)
        n_samples: 采样点数量
        noise_std: 添加的测量噪声
    
    Returns:
        训练数据字典
    """
    print(f"生成训练数据: {n_samples}个采样点")
    
    generator = SimulationDataGenerator(
        ocean_env=ocean_env,
        bounds=bounds,
        time_range=time_range,
    )
    
    train_data = generator.generate_random_dataset(
        n_samples=n_samples,
        noise_std=noise_std,
    )
    
    # 统计数据范围
    print(f"  流速范围: u=[{train_data['u'].min():.3f}, {train_data['u'].max():.3f}]")
    print(f"            v=[{train_data['v'].min():.3f}, {train_data['v'].max():.3f}]")
    print(f"            w=[{train_data['w'].min():.3f}, {train_data['w'].max():.3f}]")
    
    return train_data


def split_data(data: dict, train_ratio: float = 0.8) -> tuple:
    """划分训练集和测试集"""
    n_total = len(data['x'])
    n_train = int(n_total * train_ratio)
    
    indices = np.random.permutation(n_total)
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]
    
    train_data = {k: v[train_idx] for k, v in data.items()}
    test_data = {k: v[test_idx] for k, v in data.items()}
    
    print(f"数据划分: 训练集 {n_train}, 测试集 {n_total - n_train}")
    return train_data, test_data


def train_pinn(
    ocean_env: Current,
    bounds: dict,
    time_range: tuple,
    hidden_dim: int = 256,
    num_layers: int = 5,
    n_epochs_adam: int = 3000,
    n_epochs_lbfgs: int = 50,
    n_pde: int = 2000,
    n_bc: int = 400,
    n_data: int = 1000,
    save_path: str = str(OUTPUT_ROOT / 'checkpoints' / 'pinn_model.pt'),
    device: str = None,
) -> OceanPredictor:
    """
    训练PINN模型
    
    Args:
        ocean_env: 洋流仿真环境
        bounds: 空间边界
        time_range: 时间范围
        hidden_dim: 网络隐层宽度
        num_layers: 网络深度
        n_epochs_adam: Adam优化轮数
        n_epochs_lbfgs: L-BFGS优化轮数
        n_pde: PDE采样点数
        n_bc: 边界采样点数
        n_data: 数据采样点数
        save_path: 模型保存路径
        device: 计算设备
    
    Returns:
        训练好的OceanPredictor
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("=" * 60)
    print("PINN训练配置")
    print("=" * 60)
    print(f"网络架构: hidden_dim={hidden_dim}, num_layers={num_layers}")
    print(f"优化器: Adam({n_epochs_adam}轮) + L-BFGS({n_epochs_lbfgs}轮)")
    print(f"采样点: PDE={n_pde}, BC={n_bc}, Data={n_data}")
    print(f"设备: {device}")
    print("=" * 60)
    
    # 创建模型
    model = FlowFieldPINN(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    )
    print(f"模型参数量: {model.get_num_parameters():,}")
    
    # 创建采样器
    sampler = TrainingSampler(
        x_range=bounds['x'],
        y_range=bounds['y'],
        z_range=bounds['z'],
        t_range=time_range,
        device=device,
    )
    
    # 创建损失函数
    loss_fn = CompositeLoss(
        reynolds=100.0,
        alpha_ns=1.0,
        alpha_continuity=1.0,
        alpha_bc=10.0,
        alpha_data=10.0,
    )
    
    # 创建训练器
    trainer = PINNTrainer(
        model=model,
        sampler=sampler,
        loss_fn=loss_fn,
        device=device,
        log_dir=None,  # 可设置TensorBoard日志目录
    )
    
    # 训练
    history = trainer.train(
        n_epochs_adam=n_epochs_adam,
        n_epochs_lbfgs=n_epochs_lbfgs,
        n_pde=n_pde,
        n_bc=n_bc,
        n_data=n_data,
        ocean_env=ocean_env,
        noise_std=0.05,
        print_every=500,
    )
    
    # 创建预测器并保存
    predictor = OceanPredictor(model, device=device)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    predictor.save(save_path)
    print(f"\n模型已保存至: {save_path}")
    
    return predictor


def evaluate_pinn(
    predictor: OceanPredictor,
    ocean_env: Current,
    bounds: dict,
    time_range: tuple,
    n_test: int = 1000,
) -> dict:
    """
    评估PINN预测精度
    
    Args:
        predictor: PINN预测器
        ocean_env: 洋流仿真环境（ground truth）
        bounds: 空间边界
        time_range: 时间范围
        n_test: 测试点数量
    
    Returns:
        评估指标字典
    """
    print("\n" + "=" * 60)
    print("PINN评估")
    print("=" * 60)
    
    # 生成测试数据
    generator = SimulationDataGenerator(
        ocean_env=ocean_env,
        bounds=bounds,
        time_range=time_range,
    )
    test_data = generator.generate_random_dataset(n_samples=n_test, noise_std=0.0)
    
    # PINN预测
    positions = np.stack([test_data['x'], test_data['y'], test_data['z']], axis=1)
    pred_velocities = predictor.predict_velocity_batch(positions, test_data['t'])
    
    # 计算误差
    true_velocities = np.stack([test_data['u'], test_data['v'], test_data['w']], axis=1)
    
    # 各分量MAE
    mae_u = np.mean(np.abs(pred_velocities[:, 0] - true_velocities[:, 0]))
    mae_v = np.mean(np.abs(pred_velocities[:, 1] - true_velocities[:, 1]))
    mae_w = np.mean(np.abs(pred_velocities[:, 2] - true_velocities[:, 2]))
    
    # 各分量相对L2误差
    def rel_l2(pred, true):
        return np.linalg.norm(pred - true) / (np.linalg.norm(true) + 1e-8)
    
    rel_l2_u = rel_l2(pred_velocities[:, 0], true_velocities[:, 0])
    rel_l2_v = rel_l2(pred_velocities[:, 1], true_velocities[:, 1])
    rel_l2_w = rel_l2(pred_velocities[:, 2], true_velocities[:, 2])
    
    # 总体RMSE
    rmse = np.sqrt(np.mean((pred_velocities - true_velocities) ** 2))
    
    metrics = {
        'mae_u': mae_u,
        'mae_v': mae_v,
        'mae_w': mae_w,
        'rel_l2_u': rel_l2_u,
        'rel_l2_v': rel_l2_v,
        'rel_l2_w': rel_l2_w,
        'rmse': rmse,
    }
    
    print(f"MAE:     u={mae_u:.4f}, v={mae_v:.4f}, w={mae_w:.4f}")
    print(f"Rel L2:  u={rel_l2_u:.2%}, v={rel_l2_v:.2%}, w={rel_l2_w:.2%}")
    print(f"RMSE:    {rmse:.4f}")
    print("=" * 60)
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="PINN训练脚本")
    parser.add_argument("--preset", type=str, default="moderate",
                        choices=["calm", "moderate", "rough", "eddy_rich", "extreme_eddy"],
                        help="洋流预设 (calm/moderate/rough/eddy_rich/extreme_eddy)")
    parser.add_argument("--hidden_dim", type=int, default=256,
                        help="网络隐层宽度")
    parser.add_argument("--num_layers", type=int, default=5,
                        help="网络层数")
    parser.add_argument("--n_epochs_adam", type=int, default=3000,
                        help="Adam优化轮数")
    parser.add_argument("--n_epochs_lbfgs", type=int, default=50,
                        help="L-BFGS优化轮数")
    parser.add_argument("--save_path", type=str, 
                        default=str(OUTPUT_ROOT / 'checkpoints' / 'pinn_model.pt'),
                        help="模型保存路径")
    parser.add_argument("--device", type=str, default=None,
                        help="计算设备 (cuda/cpu)")
    
    args = parser.parse_args()
    
    # 定义空间和时间范围（与TrajectoryTrackingEnv一致）
    bounds = {
        'x': (0, 200),
        'y': (0, 200),
        'z': (-50, 0),  # NED坐标系，水下为负
    }
    time_range = (0, 100)
    
    # 创建洋流环境
    ocean_env = create_ocean_environment(args.preset)
    
    # 训练PINN
    predictor = train_pinn(
        ocean_env=ocean_env,
        bounds=bounds,
        time_range=time_range,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        n_epochs_adam=args.n_epochs_adam,
        n_epochs_lbfgs=args.n_epochs_lbfgs,
        save_path=args.save_path,
        device=args.device,
    )
    
    # 评估
    metrics = evaluate_pinn(
        predictor=predictor,
        ocean_env=ocean_env,
        bounds=bounds,
        time_range=time_range,
        n_test=1000,
    )
    
    # 测试流梯度特征提取
    print("\n测试流梯度特征提取:")
    test_pos = np.array([100, 100, -25])
    features = predictor.get_flow_features(test_pos, time=50.0)
    print(f"  位置: {test_pos}")
    print(f"  特征维度: {features.shape}")
    print(f"  流速: u={features[0]:.4f}, v={features[1]:.4f}, w={features[2]:.4f}")
    
    print("\n✅ PINN训练完成！")


if __name__ == "__main__":
    main()
