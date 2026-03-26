"""
DVL (Doppler Velocity Log) simulation.

模拟 AUV 上常见的 DVL 传感器：
1) water-track 速度（机体坐标系，相对水的 3D 速度）
2) bottom-track altitude（离底高度，需要 terrain）

接口设计与 FLS / USBL 对齐：
    dvl = DVL(DVLConfig.navigation())
    meas = dvl.measure(vessel, terrain)      # dict
    obs  = dvl.to_observation(vessel, terrain)  # flat (3,) 或 (4,)

噪声模型：
    velocity ~ N(true, velocity_noise_std)  各轴独立
    altitude ~ N(true, altitude_noise_std)  标量

典型配置（preset）：
    no_noise      : 无噪声（oracle / debug）
    navigation    : 低噪声速度 + altitude（默认）
    high_noise    : 高噪声（退化场景）
"""

from __future__ import annotations

from typing import Dict, TYPE_CHECKING, Optional

import numpy as np

from ....config._core.sensor import DVLConfig

if TYPE_CHECKING:
    from ....environment.terrain import Terrain

MAX_ALTITUDE_NORM = 60.0
MAX_VELOCITY_NORM = 3.0


class DVL:
    """
    DVL 传感器模拟器。

    Usage:
        dvl = DVL(DVLConfig.navigation())
        dvl.reset(seed=42)
        obs = dvl.to_observation(vessel, terrain)
    """

    def __init__(self, config: Optional[DVLConfig] = None):
        self.config = config or DVLConfig()
        self._rng = np.random.default_rng(0)

    @property
    def observation_size(self) -> int:
        """DVL 输出的观测维度：velocity(3) [+ altitude(1)]。"""
        return 4 if self.config.include_altitude else 3

    def reset(self, seed: int | None = None) -> None:
        """重置随机数生成器。"""
        if seed is None:
            return
        self._rng = np.random.default_rng(seed)

    def measure_velocity(self, vessel) -> np.ndarray:
        """测量 body-frame water-track 速度 (3,)。"""
        if not hasattr(vessel, "relative_velocity"):
            raise AttributeError(
                "vessel 缺少 relative_velocity 属性，无法模拟 DVL water-track 速度。"
            )

        v = np.asarray(vessel.relative_velocity[:3], dtype=float)
        if not np.all(np.isfinite(v)):
            return np.zeros(3, dtype=np.float32)

        if self.config.velocity_noise_std > 0:
            v = v + self._rng.normal(0.0, self.config.velocity_noise_std, size=3)

        return v.astype(np.float32)

    def measure_altitude(self, vessel, terrain: "Terrain") -> float:
        """
        底跟踪测高：altitude = vessel_z - seafloor_z (>= 0)。

        NED 坐标系中 z 为负，seafloor_z 更负，故差值为正。
        """
        if not self.config.include_altitude:
            return 0.0

        if terrain is None:
            return 0.0

        pos = np.asarray(vessel.position, dtype=float)
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
        seafloor_z = float(terrain.get_seafloor_z(x, y))
        altitude = max(0.0, z - seafloor_z)

        if self.config.altitude_noise_std > 0:
            altitude = max(0.0, altitude + self._rng.normal(0.0, self.config.altitude_noise_std))

        return float(altitude)

    def measure(self, vessel, terrain: "Terrain") -> Dict[str, np.ndarray | float]:
        """一次性测量速度与（可选的）altitude。"""
        velocity = self.measure_velocity(vessel)
        altitude = self.measure_altitude(vessel, terrain) if self.config.include_altitude else 0.0
        return {"velocity": velocity, "altitude": float(altitude)}

    def to_observation(
        self,
        vessel,
        terrain: "Terrain" = None,
    ) -> np.ndarray:
        """
        返回归一化的扁平观测向量，维度 = observation_size。

        velocity → clip(v / MAX_VELOCITY_NORM, -1, 1)
        altitude → clip(alt / MAX_ALTITUDE_NORM, 0, 1)
        """
        vel = self.measure_velocity(vessel)
        vel_norm = np.clip(vel / MAX_VELOCITY_NORM, -1.0, 1.0)

        if self.config.include_altitude:
            alt = self.measure_altitude(vessel, terrain)
            alt_norm = np.clip(alt / MAX_ALTITUDE_NORM, 0.0, 1.0)
            return np.concatenate([vel_norm, [alt_norm]]).astype(np.float32)

        return vel_norm.astype(np.float32)

    def __repr__(self) -> str:
        return f"DVL(include_altitude={self.config.include_altitude})"

