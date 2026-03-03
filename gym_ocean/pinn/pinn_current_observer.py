"""
机载 PINN 流场感知器

封装"AUV 机载 PINN"的完整逻辑：
  - 加载预训练 PINN 权重
  - 接收 DVL 实时测量并缓冲
  - 周期性在线微调 PINN（数据同化）
  - 提供单点流速预测接口（替代全知流场读取）

典型使用方式::

    observer = PINNCurrentObserver("pinn/checkpoints/exp_A_final.pt")
    observer.reset()                          # episode 开始时调用

    for step in episode:
        # 在 AUV 当前位置 DVL 采样
        observer.add_dvl_measurement(x, y, t_hours, u_meas, v_meas)

        # 每 N 步微调 PINN
        if step % 50 == 0:
            observer.update_online(n_steps=10)

        # 获取 PINN 估计的流速（供 DRL 观测使用）
        u_est, v_est = observer.get_velocity(x, y, t_hours)
"""

from __future__ import annotations

import numpy as np

from .tidal_predictor import TidalPredictor
from .data.sparse_sampler import SparseBuoySampler


class PINNCurrentObserver:
    """
    机载 PINN 流场感知器。

    负责：
    1. 从预训练检查点加载 PINN；
    2. 管理 AUV 的 DVL 测量缓冲区；
    3. 提供 PINN 流速预测接口（供 DRL observation 使用）；
    4. 支持在线微调（随 DVL 积累动态更新 PINN）。

    属性:
        predictor: 底层 TidalPredictor 实例
        sampler: DVL 测量缓冲区（SparseBuoySampler）
        dvl_count: 已积累的 DVL 测量次数
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        online_update_lr: float = 5e-4,
        noise_std: float = 0.03,
    ):
        """
        初始化机载 PINN 感知器。

        Args:
            checkpoint_path: 预训练 PINN 检查点路径（.pt 文件）
            device: 推理设备（"cpu" / "cuda" / "mps"）
            online_update_lr: 在线微调学习率
            noise_std: DVL 测量噪声标准差（m/s），默认 3 cm/s
        """
        # 加载预训练 PINN
        self.predictor = TidalPredictor.load(checkpoint_path, device=device)
        self.device = device
        self.noise_std = noise_std

        # DVL 测量缓冲区（与 PINN 坐标尺度保持一致）
        self.sampler = SparseBuoySampler(
            x_scale=self.predictor.x_scale,
            y_scale=self.predictor.y_scale,
            t_scale=self.predictor.t_scale,
            device=device,
        )

        # 初始化在线微调模块
        self.predictor.setup_online_update(
            sampler=self.sampler,
        )

        # 统计信息
        self.dvl_count: int = 0
        self._episode_count: int = 0

        # 最近一次预测的缓存（避免重复推理）
        self._last_query: tuple | None = None
        self._last_result: tuple | None = None

    # ------------------------------------------------------------------
    # Episode 生命周期
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """
        episode 开始时重置观测器。

        清空 DVL 缓冲区，使 PINN 从零开始积累本 episode 的测量。
        预训练权重保持不变（只清数据，不清模型）。
        """
        # 清空缓冲区
        self.sampler._x.clear()
        self.sampler._y.clear()
        self.sampler._t.clear()
        self.sampler._u.clear()
        self.sampler._v.clear()
        self.sampler._source.clear()

        self.dvl_count = 0
        self._episode_count += 1
        self._last_query = None
        self._last_result = None

    # ------------------------------------------------------------------
    # 数据输入
    # ------------------------------------------------------------------

    def add_dvl_measurement(
        self,
        x: float,
        y: float,
        t_hours: float,
        u_true: float,
        v_true: float,
        add_noise: bool = True,
    ) -> None:
        """
        添加一次 DVL 流速测量到缓冲区。

        Args:
            x, y: AUV 在 NED 坐标系下的位置（m）
            t_hours: 当前仿真时间（小时）
            u_true: 真实北向流速（m/s），来自 Current/OceanEnvironment
            v_true: 真实东向流速（m/s）
            add_noise: 是否叠加测量噪声（训练时建议开启）
        """
        if add_noise and self.noise_std > 0:
            rng = np.random.default_rng()
            u_meas = u_true + rng.normal(0, self.noise_std)
            v_meas = v_true + rng.normal(0, self.noise_std)
        else:
            u_meas = u_true
            v_meas = v_true

        self.sampler.add_dvl_measurement(x, y, t_hours, u_meas, v_meas)
        self.dvl_count += 1

        # 新测量使缓存失效
        self._last_query = None

    # ------------------------------------------------------------------
    # PINN 在线更新
    # ------------------------------------------------------------------

    def update_online(self, n_steps: int = 10) -> None:
        """
        用当前缓冲区数据微调 PINN（在线数据同化）。

        仅在缓冲区有足够数据时才执行（至少 3 个测量点）。

        Args:
            n_steps: 微调梯度步数（少量即可，避免遗忘）
        """
        if self.dvl_count < 3:
            return  # 数据太少，跳过

        # 使用最新测量点驱动微调
        # online_update 每次只用一个点，用最新的即可
        x = self.sampler._x[-1]
        y = self.sampler._y[-1]
        t = self.sampler._t[-1]
        u = self.sampler._u[-1]
        v = self.sampler._v[-1]

        self.predictor.online_update(x, y, t, u, v, n_steps=n_steps)

        # 微调后缓存失效
        self._last_query = None

    # ------------------------------------------------------------------
    # 流速预测接口
    # ------------------------------------------------------------------

    def get_velocity(
        self,
        x: float,
        y: float,
        t_hours: float,
    ) -> tuple[float, float]:
        """
        获取 PINN 预测的 NED 流速。

        Args:
            x, y: 查询位置（m）
            t_hours: 查询时刻（小时）

        Returns:
            (u, v): 北向和东向流速（m/s）
        """
        # 简单缓存：同一查询点不重复推理
        query = (x, y, t_hours)
        if query == self._last_query and self._last_result is not None:
            return self._last_result

        u, v = self.predictor.predict_velocity(x, y, t_hours)
        self._last_query = query
        self._last_result = (u, v)
        return u, v

    def get_velocity_ned3(
        self,
        x: float,
        y: float,
        t_hours: float,
    ) -> np.ndarray:
        """
        获取 3D NED 流速向量（w 分量设为 0）。

        Args:
            x, y: 查询位置（m）
            t_hours: 查询时刻（小时）

        Returns:
            np.ndarray shape (3,): [u, v, 0] (m/s)
        """
        u, v = self.get_velocity(x, y, t_hours)
        return np.array([u, v, 0.0], dtype=np.float32)

    # ------------------------------------------------------------------
    # 诊断信息
    # ------------------------------------------------------------------

    def get_info(self) -> dict:
        """返回当前观测器状态信息（供 DRL info 字典使用）。"""
        return {
            "dvl_count": self.dvl_count,
            "episode_count": self._episode_count,
            "has_data": self.dvl_count >= 3,
        }

    def __repr__(self) -> str:
        return (
            f"PINNCurrentObserver("
            f"dvl_count={self.dvl_count}, "
            f"device={self.device})"
        )
