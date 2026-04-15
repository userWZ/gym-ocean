"""
TidalPredictor - 潮流 PINN 推理接口

提供训练完成后的统一推理接口，供 DRL 路径规划器调用。
主要功能:
  - 单点/批量流速预测
  - 预计算网格流场（供 DRL 查表，避免在线 autograd）
  - 在线数据同化（AUV 实时测量更新）
"""

from typing import Dict, Optional, Tuple
import numpy as np
import torch

from .models.tidal_pinn import TidalPINN
from .models.swe_losses import SWECompositeLoss
from .data.sparse_sampler import SparseBuoySampler
from .training.tidal_trainer import TidalPINNTrainer


class TidalPredictor:
    """
    潮流 PINN 推理接口

    训练后使用，不涉及自动微分（推理期间不计算梯度，效率高）。
    提供从 numpy 数组输入直接获取流速预测的简洁接口。

    也支持加载预训练检查点直接使用。
    """

    def __init__(
        self,
        model: Optional[TidalPINN] = None,
        x_scale: float = 10000.0,
        y_scale: float = 10000.0,
        t_scale: float = 24.0,
        device: str = "cpu",
    ):
        """
        Args:
            model: TidalPINN 实例，None 则创建新模型
            x_scale: x 坐标归一化尺度（m），与训练时一致
            y_scale: y 坐标归一化尺度（m）
            t_scale: 时间归一化尺度（小时）
            device: 推理设备
        """
        if model is None:
            model = TidalPINN(t_scale=t_scale)
        self.model = model.to(device)
        self.x_scale = x_scale
        self.y_scale = y_scale
        self.t_scale = t_scale
        self.device = device

        # 在线同化的训练器（懒初始化）
        self._trainer: Optional[TidalPINNTrainer] = None

        # 预计算流场缓存
        self._field_cache: Optional[Dict] = None

    # ------------------------------------------------------------------
    # 推理接口
    # ------------------------------------------------------------------

    def predict_velocity(
        self,
        x: float,
        y: float,
        t: float,
    ) -> Tuple[float, float]:
        """
        单点流速预测

        Args:
            x, y: 坐标（m）
            t: 时间（小时）

        Returns:
            (u, v)：东向和北向流速（m/s）
        """
        u_arr, v_arr, _ = self.model.predict_numpy(
            np.array([x / self.x_scale]),
            np.array([y / self.y_scale]),
            np.array([t / self.t_scale]),
            device=self.device,
        )
        return float(u_arr.flat[0]), float(v_arr.flat[0])

    def predict_batch(
        self,
        x: np.ndarray,
        y: np.ndarray,
        t: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        批量流速预测

        Args:
            x, y: 坐标数组（m），形状 (N,)
            t: 时间数组（小时），形状 (N,)

        Returns:
            u, v: 流速数组（m/s），形状 (N,)
        """
        u, v, _ = self.model.predict_numpy(
            x / self.x_scale,
            y / self.y_scale,
            t / self.t_scale,
            device=self.device,
        )
        return u, v

    def predict_field(
        self,
        t: float,
        nx: int = 50,
        ny: int = 25,
        x_range: Tuple[float, float] = (0.0, 20000.0),
        y_range: Tuple[float, float] = (0.0, 10000.0),
    ) -> Dict[str, np.ndarray]:
        """
        预测规则网格上的流场（用于可视化或 DRL 查表）

        Args:
            t: 时间（小时）
            nx, ny: 网格点数
            x_range, y_range: 区域范围（m）

        Returns:
            字典含 x_grid, y_grid, u_field, v_field
        """
        xs = np.linspace(x_range[0], x_range[1], nx)
        ys = np.linspace(y_range[0], y_range[1], ny)
        x_grid, y_grid = np.meshgrid(xs, ys)

        x_flat = x_grid.ravel()
        y_flat = y_grid.ravel()
        t_flat = np.full_like(x_flat, t)

        u_flat, v_flat = self.predict_batch(x_flat, y_flat, t_flat)

        return {
            "x_grid": x_grid,
            "y_grid": y_grid,
            "u_field": u_flat.reshape(ny, nx),
            "v_field": v_flat.reshape(ny, nx),
            "t": t,
        }

    def precompute_field_sequence(
        self,
        t_array: np.ndarray,
        nx: int = 30,
        ny: int = 15,
        x_range: Tuple[float, float] = (0.0, 20000.0),
        y_range: Tuple[float, float] = (0.0, 10000.0),
    ) -> Dict[str, np.ndarray]:
        """
        预计算多时刻流场序列（供 DRL 离线查表）

        此方法一次性计算 T 个时刻的完整流场，
        DRL 规划器可直接查表而无需在线调用 PINN。

        Args:
            t_array: 时间序列（小时）
            nx, ny: 网格分辨率

        Returns:
            字典含 x_grid, y_grid, t_array, U, V
            U, V 形状: (T, ny, nx)
        """
        xs = np.linspace(x_range[0], x_range[1], nx)
        ys = np.linspace(y_range[0], y_range[1], ny)
        x_grid, y_grid = np.meshgrid(xs, ys)
        x_flat = x_grid.ravel()
        y_flat = y_grid.ravel()

        T = len(t_array)
        U = np.zeros((T, ny, nx), dtype=np.float32)
        V = np.zeros((T, ny, nx), dtype=np.float32)

        for i, t in enumerate(t_array):
            t_flat = np.full_like(x_flat, t)
            u_flat, v_flat = self.predict_batch(x_flat, y_flat, t_flat)
            U[i] = u_flat.reshape(ny, nx)
            V[i] = v_flat.reshape(ny, nx)

        self._field_cache = {
            "x_grid": x_grid,
            "y_grid": y_grid,
            "t_array": t_array,
            "U": U,
            "V": V,
            "x_range": x_range,
            "y_range": y_range,
        }
        return self._field_cache

    def query_cached_field(
        self,
        x: float,
        y: float,
        t: float,
    ) -> Tuple[float, float]:
        """
        从预计算缓存插值查询流速（比直接调用 PINN 更快）

        Args:
            x, y: 查询坐标（m）
            t: 查询时间（小时）

        Returns:
            (u, v) 线性插值流速（m/s）
        """
        assert self._field_cache is not None, \
            "请先调用 precompute_field_sequence()"

        cache = self._field_cache
        t_arr = cache["t_array"]
        x_arr = cache["x_grid"][0, :]  # (nx,)
        y_arr = cache["y_grid"][:, 0]  # (ny,)

        # 时间插值索引
        t_idx = np.searchsorted(t_arr, t)
        t_idx = np.clip(t_idx, 1, len(t_arr) - 1)
        t0, t1 = t_arr[t_idx - 1], t_arr[t_idx]
        alpha = (t - t0) / (t1 - t0 + 1e-10)

        # 空间双线性插值
        def bilinear(field):
            xi = np.searchsorted(x_arr, x)
            yi = np.searchsorted(y_arr, y)
            xi = np.clip(xi, 1, len(x_arr) - 1)
            yi = np.clip(yi, 1, len(y_arr) - 1)
            x0, x1 = x_arr[xi - 1], x_arr[xi]
            y0, y1 = y_arr[yi - 1], y_arr[yi]
            bx = (x - x0) / (x1 - x0 + 1e-10)
            by = (y - y0) / (y1 - y0 + 1e-10)
            return (
                field[yi - 1, xi - 1] * (1 - bx) * (1 - by)
                + field[yi - 1, xi] * bx * (1 - by)
                + field[yi, xi - 1] * (1 - bx) * by
                + field[yi, xi] * bx * by
            )

        u0 = bilinear(cache["U"][t_idx - 1])
        u1 = bilinear(cache["U"][t_idx])
        v0 = bilinear(cache["V"][t_idx - 1])
        v1 = bilinear(cache["V"][t_idx])

        return float(u0 * (1 - alpha) + u1 * alpha), float(v0 * (1 - alpha) + v1 * alpha)

    # ------------------------------------------------------------------
    # 在线数据同化
    # ------------------------------------------------------------------

    def setup_online_update(
        self,
        sampler: SparseBuoySampler,
        loss_fn: Optional[SWECompositeLoss] = None,
    ) -> None:
        """
        初始化在线数据同化模块

        Args:
            sampler: 已有浮标数据的 SparseBuoySampler
            loss_fn: SWE 损失函数，None 则使用默认参数
        """
        if loss_fn is None:
            loss_fn = SWECompositeLoss()
        self._trainer = TidalPINNTrainer(
            model=self.model,
            loss_fn=loss_fn,
            sampler=sampler,
            n_collocation=200,
            device=self.device,
        )

    def online_update(
        self,
        x: float,
        y: float,
        t: float,
        u_meas: float,
        v_meas: float,
        n_steps: int = 5,
    ) -> None:
        """
        用新的 DVL 测量更新 PINN（在线数据同化）

        Args:
            x, y, t: 测量位置（m, m, 小时）
            u_meas, v_meas: 测量流速（m/s）
            n_steps: 微调步数
        """
        assert self._trainer is not None, \
            "请先调用 setup_online_update()"
        self._trainer.online_update(x, y, t, u_meas, v_meas, n_steps=n_steps)

    # ------------------------------------------------------------------
    # 保存/加载
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """保存模型"""
        import os
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "model_config": {
                "hidden_dim": self.model.hidden_dim,
                "num_layers": self.model.num_layers,
                "t_scale": self.model.fourier.t_scale,
                "constituents": list(self.model.fourier.constituents),
            },
            "scales": {
                "x_scale": self.x_scale,
                "y_scale": self.y_scale,
                "t_scale": self.t_scale,
            },
        }, path)
        print(f"TidalPredictor 已保存: {path}")

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "TidalPredictor":
        """从检查点加载"""
        ckpt = torch.load(path, map_location=device)
        cfg = ckpt.get("model_config", {})
        scales = ckpt.get("scales", {})
        model = TidalPINN(
            hidden_dim=cfg.get("hidden_dim", 128),
            num_layers=cfg.get("num_layers", 4),
            t_scale=cfg.get("t_scale", scales.get("t_scale", 24.0)),
            constituents=cfg.get("constituents"),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        predictor = cls(
            model=model,
            x_scale=scales.get("x_scale", 10000.0),
            y_scale=scales.get("y_scale", 10000.0),
            t_scale=scales.get("t_scale", 24.0),
            device=device,
        )
        print(f"TidalPredictor 已加载: {path}")
        return predictor
