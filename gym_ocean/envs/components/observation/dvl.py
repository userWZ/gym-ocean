"""
DVL (Doppler Velocity Log) simulation.

模拟 AUV 上常见的 DVL 传感器：
1) water-track 速度（机体坐标系，相对水的 3D 速度）
2) bottom-track altitude（离底高度，需要 terrain）

接口设计：
    dvl = DVL(DVLConfig.navigation())
    meas = dvl.measure(vessel, terrain, np_random)      # dict
    obs  = dvl.to_observation(vessel, terrain, np_random)  # flat (3,) 或 (4,)

噪声模型：
    velocity ~ N(true, velocity_noise_std)  各轴独立
    altitude ~ N(true, altitude_noise_std)  标量
    np_random 为 None 时不加噪声（无论 config 如何）。

随机性约定：
    DVL 不持有内部 RNG。环境每次观测时传入 self.np_random，使 DVL 噪声与
    reset(seed=) 的整回合随机流保持一致，避免传感器单独 reseed 破坏复现性。

典型配置（preset）：
    no_noise      : 无噪声（oracle / debug）
    navigation    : 低噪声速度 + altitude（默认）
    high_noise    : 高噪声（退化场景）
"""

from __future__ import annotations

from typing import Dict, TYPE_CHECKING, Optional

import numpy as np

from ....config._core.sensor import DVLConfig
from .observation_utils import ObsBounds, DEFAULT_RANGES

if TYPE_CHECKING:
    from ....environment.terrain import Terrain

MAX_ALTITUDE = 60.0


class DVL:
    """
    DVL 传感器模拟器。

    Usage:
        dvl = DVL(DVLConfig.navigation())
        obs = dvl.to_observation(vessel, terrain, np_random)
    """

    def __init__(self, config: Optional[DVLConfig] = None):
        self.config = config or DVLConfig()

    @property
    def observation_size(self) -> int:
        """DVL 输出的观测维度：velocity(3) [+ altitude(1)]。"""
        return 4 if self.config.include_altitude else 3

    @property
    def observation_bounds(self) -> ObsBounds:
        """DVL 观测的物理范围。"""
        r = DEFAULT_RANGES
        vel_high = np.array([
            r.surge_velocity_max, r.sway_velocity_max, r.heave_velocity_max,
        ], dtype=np.float32)
        if self.config.include_altitude:
            return ObsBounds(
                low=np.concatenate([-vel_high, [0.0]]).astype(np.float32),
                high=np.concatenate([vel_high, [MAX_ALTITUDE]]).astype(np.float32),
            )
        return ObsBounds(low=-vel_high, high=vel_high)

    def reset(self) -> None:
        """重置传感器状态（无内部 RNG，预留接口，与 FLS / USBL 对齐）。"""
        # 当前 DVL 是无状态传感器；保留 reset() 让各任务 env 可以统一调用。
        pass

    def measure_velocity(
        self, vessel, np_random: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        """测量 body-frame water-track 速度 (3,)。np_random 为 None 时不加噪声。"""
        if not hasattr(vessel, "relative_velocity"):
            raise AttributeError(
                "vessel 缺少 relative_velocity 属性，无法模拟 DVL water-track 速度。"
            )

        # DVL water-track 测的是相对水速度，已经由 vehicle 动力学扣除了海流影响。
        v = np.asarray(vessel.relative_velocity[:3], dtype=float)
        if not np.all(np.isfinite(v)):
            return np.zeros(3, dtype=np.float32)

        if self.config.velocity_noise_std > 0 and np_random is not None:
            v = v + np_random.normal(0.0, self.config.velocity_noise_std, size=3)

        return v.astype(np.float32)

    def measure_altitude(
        self, vessel, terrain: "Terrain", np_random: Optional[np.random.Generator] = None
    ) -> float:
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
        # altitude 是车辆到海底的正距离；低于海底时夹到 0，表示 bottom-track
        # 已经没有物理可解释的正高度。
        altitude = max(0.0, z - seafloor_z)

        if self.config.altitude_noise_std > 0 and np_random is not None:
            altitude = max(0.0, altitude + np_random.normal(0.0, self.config.altitude_noise_std))

        return float(altitude)

    def measure(
        self, vessel, terrain: "Terrain", np_random: Optional[np.random.Generator] = None
    ) -> Dict[str, np.ndarray | float]:
        """一次性测量速度与（可选的）altitude。"""
        velocity = self.measure_velocity(vessel, np_random)
        altitude = (
            self.measure_altitude(vessel, terrain, np_random)
            if self.config.include_altitude
            else 0.0
        )
        return {"velocity": velocity, "altitude": float(altitude)}

    def to_observation(
        self,
        vessel,
        terrain: "Terrain" = None,
        np_random: Optional[np.random.Generator] = None,
        **_kwargs,
    ) -> np.ndarray:
        """
        返回原始物理值的扁平观测向量，维度 = observation_size。

        velocity → body-frame water-track 速度 (m/s)
        altitude → 离底高度 (m)
        np_random → 噪声随机源（None 时不加噪声）。
        """
        vel = self.measure_velocity(vessel, np_random)
        if self.config.include_altitude:
            alt = self.measure_altitude(vessel, terrain, np_random)
            return np.concatenate([vel, [alt]]).astype(np.float32)
        return vel.astype(np.float32)

    def __repr__(self) -> str:
        return f"DVL(include_altitude={self.config.include_altitude})"
