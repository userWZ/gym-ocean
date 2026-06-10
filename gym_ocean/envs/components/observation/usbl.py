"""
USBL (Ultra-Short Baseline) 声学定位传感器模拟。

模拟 AUV 上的 USBL 声学定位系统，测量 AUV 到信标的距离、方位角和俯仰角。
测量在载具体坐标系中，提供可直接用于 RL 观测的航向/俯仰误差信号。

噪声模型:
    range   ~ N(0, alpha * range + beta)
    bearing ~ N(0, sigma_bearing)
    outlier ~ Bernoulli(p_outlier) * Uniform(large)

典型精度（短距 <30m）: range ~0.1-0.5m, bearing ~0.5-2°
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ....config._core.sensor import USBLConfig
from ....utils import ssa, Rzyx
from .observation_utils import ObsBounds


class USBL:
    """
    USBL 声学定位传感器。

    计算 AUV 到信标的距离、方位角（heading error）和俯仰角（pitch error），
    均在载具体坐标系中。可选地引入距离依赖的高斯噪声和异常值。

    Usage:
        usbl = USBL(USBLConfig.no_noise())
        meas = usbl.measure(vehicle_pos, vehicle_attitude, beacon_pos, rng)
        # meas = {'range': ..., 'azimuth': ..., 'elevation': ..., 'quality': ...}
    """

    OBS_DIM = 4  # range, azimuth, elevation, quality

    def __init__(self, config: Optional[USBLConfig] = None):
        self.config = config or USBLConfig()

    @property
    def observation_bounds(self) -> ObsBounds:
        """USBL 观测 4D 的范围：[range(m), azimuth(rad), elevation(rad), quality]。

        range 严格非负但无可靠硬上界（raw 物理量）→ [0, +inf)；
        azimuth/elevation 是角度 → 保留 [-pi, pi] / [-pi/2, pi/2]；
        quality ∈ [0, 1] 由构造保证 → 保留。
        """
        return ObsBounds(
            low=np.array([0.0, -np.pi, -np.pi / 2, 0.0], dtype=np.float32),
            high=np.array([np.inf, np.pi, np.pi / 2, 1.0], dtype=np.float32),
        )

    @property
    def observation_size(self) -> int:
        """返回扁平观测维度，供 BaseAUVEnv 组装 observation_space 使用。"""
        return self.OBS_DIM

    def measure(
        self,
        vehicle_position: np.ndarray,
        vehicle_attitude: np.ndarray,
        beacon_position: np.ndarray,
        np_random: Optional[np.random.Generator] = None,
    ) -> dict:
        """
        计算 USBL 测量值。

        Args:
            vehicle_position: [x, y, z] 世界坐标 (NED)
            vehicle_attitude: [roll, pitch, yaw] (rad)
            beacon_position:  [x, y, z] 信标世界坐标 (NED)
            np_random: 随机数生成器（None → 无论 config 如何都不加噪声）

        Returns:
            dict:
                range     : 归一化距离 [0, 1]
                azimuth   : 体坐标系水平方位角 (rad, [-π, π])
                elevation : 体坐标系垂直仰角 (rad, [-π/2, π/2])
                quality   : 信号质量 [0, 1]
                detected  : bool
        """
        cfg = self.config
        # 先在世界系计算信标相对向量和真实距离；量程判断在加噪声前完成，
        # 表示“声学链路是否能测到”，而不是“噪声后的读数是否合法”。
        rel_world = np.asarray(beacon_position) - np.asarray(vehicle_position)
        true_range = float(np.linalg.norm(rel_world))

        if true_range > cfg.max_range or true_range < cfg.min_range:
            # 未探测到时仍返回固定形状 dict，方便任务环境直接拼接观测。
            return {
                'range': 1.0,
                'azimuth': 0.0,
                'elevation': 0.0,
                'quality': 0.0,
                'detected': False,
            }

        # Rzyx 将艇体系向量旋到世界系；转置即可把世界系相对向量投回艇体系。
        R = Rzyx(*vehicle_attitude)
        rel_body = R.T @ rel_world

        horizontal = np.sqrt(rel_body[0]**2 + rel_body[1]**2) + 1e-8
        # azimuth 是水平方向误差；elevation 使用 -z，使“目标在上方”对应正仰角。
        true_azimuth = np.arctan2(rel_body[1], rel_body[0])
        true_elevation = np.arctan2(-rel_body[2], horizontal)

        # 距离越远质量越低；异常值会进一步降低 quality。
        quality = np.exp(-cfg.quality_decay * true_range)

        meas_range = true_range
        meas_azimuth = true_azimuth
        meas_elevation = true_elevation

        if np_random is not None and (cfg.range_alpha > 0 or cfg.range_beta > 0 or cfg.bearing_std > 0):
            range_std = cfg.range_alpha * true_range + cfg.range_beta
            meas_range = true_range + np_random.normal(0, max(range_std, 1e-8))
            meas_range = np.clip(meas_range, cfg.min_range, cfg.max_range)

            az_std = cfg.bearing_std
            el_std = cfg.bearing_std

            # outlier 只扩大角度噪声，不伪造距离；这样任务仍能感知“信号变差”。
            if cfg.p_outlier > 0 and np_random.random() < cfg.p_outlier:
                az_std = cfg.outlier_std
                el_std = cfg.outlier_std
                quality *= 0.3

            meas_azimuth = true_azimuth + np_random.normal(0, max(az_std, 1e-8))
            meas_elevation = true_elevation + np_random.normal(0, max(el_std, 1e-8))

        # 角度输出保持在稳定范围，避免观测在 +/-pi 附近出现大跳变。
        meas_azimuth = ssa(meas_azimuth)
        meas_elevation = float(np.clip(meas_elevation, -np.pi / 2, np.pi / 2))

        return {
            # measure 返回归一化 range，to_observation 再转换成米制；保留这个
            # 旧接口可让奖励/任务内部按需使用归一化距离。
            'range': float(np.clip(meas_range / cfg.max_range, 0, 1)),
            'azimuth': float(meas_azimuth),
            'elevation': float(meas_elevation),
            'quality': float(np.clip(quality, 0, 1)),
            'detected': True,
        }

    def to_observation(
        self,
        vehicle_position: np.ndarray,
        vehicle_attitude: np.ndarray,
        beacon_position: np.ndarray,
        np_random: Optional[np.random.Generator] = None,
        **_kwargs,
    ) -> np.ndarray:
        """
        测量并返回原始物理值的扁平观测向量 (4,)。

        Returns:
            [range(m), azimuth(rad), elevation(rad), quality∈[0,1]]
        """
        m = self.measure(vehicle_position, vehicle_attitude, beacon_position, np_random)
        # 训练观测采用米制距离，和 observation_bounds 中的 max_range 保持一致。
        raw_range = m['range'] * self.config.max_range
        return np.array([
            raw_range, m['azimuth'], m['elevation'], m['quality'],
        ], dtype=np.float32)


    def reset(self) -> None:
        """重置传感器状态（预留接口）。"""
        pass
