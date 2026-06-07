"""
Multi-scale ocean current model.

Main interface for the composite ocean current system, combining:
- Large-scale mean current (background flow + tidal)
- Mesoscale eddy field (vortices)
- Small-scale turbulence (O-U process)

Parallels terrain/terrain.py: a pure model class that receives bounds
from outside rather than managing its own configuration system.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from .components import (
    MeanCurrent,
    MeanCurrentConfig,
    EddyField,
    EddyFieldConfig,
    Turbulence,
    TurbulenceConfig,
)


@dataclass
class CurrentConfig:
    """
    Ocean current physical parameters.

    Only contains physics parameters for each component.
    Simulation parameters (bounds, seed, dt) are managed at the
    environment level, not stored here.
    """

    mean_current: MeanCurrentConfig = field(default_factory=MeanCurrentConfig)
    eddy_field: EddyFieldConfig = field(default_factory=EddyFieldConfig)
    turbulence: TurbulenceConfig = field(default_factory=TurbulenceConfig)
    domain_randomization: Optional[Dict[str, Dict]] = None


class Current:
    """
    Multi-scale composite ocean current model.

    Combines three scales of ocean dynamics:
    1. Large-scale: Mean current with tidal variation and depth decay
    2. Mesoscale: Eddy field with Rankine/Lamb-Oseen vortices
    3. Small-scale: Turbulent perturbations via O-U process

    Total velocity = V_mean + V_eddy + V_turbulence

    Coordinate system: NED (North-East-Down)
        - x: North direction (m)
        - y: East direction (m)
        - z: Down direction (m, negative for underwater)

    Usage:
        # From preset
        current = Current.from_preset("moderate")

        # From config
        config = CurrentConfig(...)
        current = Current(config, x_bounds=(-250, 250), y_bounds=(-250, 250))

        # In simulation loop
        current.reset()
        for step in range(max_steps):
            current.simulate_step(dt=0.1)
            velocity = current.get_velocity(position, time)

    Attributes:
        config: Current configuration (physics parameters only)
        mean_current: Large-scale mean current component
        eddy_field: Mesoscale eddy field component
        turbulence: Small-scale turbulence component
        x_min, x_max, y_min, y_max: Spatial bounds
        current_time: Current simulation time
    """

    def __init__(
        self,
        config: Optional[CurrentConfig] = None,
        preset: Optional[str] = None,
        x_bounds: Tuple[float, float] = (-250.0, 250.0),
        y_bounds: Tuple[float, float] = (-250.0, 250.0),
        seed: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        if config is not None:
            self.config = config
        elif preset is not None:
            from .preset import get_preset
            self.config = get_preset(preset)
        else:
            self.config = CurrentConfig()

        self.x_min, self.x_max = x_bounds
        self.y_min, self.y_max = y_bounds

        # rng 优先：env 直接传共享的 np_random；standalone 用 seed 自建随机流
        self._rng = rng if rng is not None else np.random.default_rng(seed)

        self.mean_current = MeanCurrent(
            config=self.config.mean_current,
            rng=self._rng,
        )
        self.eddy_field = EddyField(
            config=self.config.eddy_field,
            bounds=(x_bounds, y_bounds),
            rng=self._rng,
        )
        self.turbulence = Turbulence(
            config=self.config.turbulence,
            rng=self._rng,
        )

        self.current_time: float = 0.0

    @classmethod
    def from_preset(
        cls,
        preset: str,
        overrides: dict = None,
        x_bounds: Tuple[float, float] = (-250.0, 250.0),
        y_bounds: Tuple[float, float] = (-250.0, 250.0),
        seed: Optional[int] = None,
    ) -> "Current":
        """Create ocean current model from preset."""
        from .preset import get_preset
        config = get_preset(preset, overrides)
        return cls(config=config, x_bounds=x_bounds, y_bounds=y_bounds, seed=seed)

    @classmethod
    def from_difficulty(
        cls,
        difficulty: float,
        x_bounds: Tuple[float, float] = (-250.0, 250.0),
        y_bounds: Tuple[float, float] = (-250.0, 250.0),
        seed: Optional[int] = None,
    ) -> "Current":
        """Create ocean current model from continuous difficulty level [0.0 - 1.0]."""
        from .preset import interpolate_difficulty
        config = interpolate_difficulty(difficulty)
        return cls(config=config, x_bounds=x_bounds, y_bounds=y_bounds, seed=seed)

    def reset(self, seed: Optional[int] = None) -> None:
        """
        Reset ocean current model.

        Args:
            seed: Optional random seed for reproducibility
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.mean_current.rng = self._rng
            self.eddy_field.rng = self._rng
            self.turbulence.rng = self._rng

        self.mean_current.reset()
        self.eddy_field.reset()
        self.turbulence.reset()
        self.current_time = 0.0

    def simulate_step(self, dt: float = 0.1) -> None:
        """
        Advance simulation by one timestep.

        Args:
            dt: Time step [s]
        """
        self.mean_current.simulate_step(dt)
        self.turbulence.simulate_step(dt)
        self.current_time += dt

    def get_velocity(
        self,
        position: np.ndarray,
        time: Optional[float] = None,
    ) -> np.ndarray:
        """
        Get total ocean current velocity at position.

        V_total = V_mean + V_eddy + V_turbulence

        Args:
            position: Position [x, y, z] in NED frame (m)
            time: Simulation time (uses current_time if None)

        Returns:
            Ocean current velocity [u, v, w] in NED frame (m/s)
        """
        if time is None:
            time = self.current_time

        position = np.asarray(position, dtype=np.float64)

        v_mean = self.mean_current.get_velocity(position, time)
        v_eddy = self.eddy_field.get_velocity(position, time)
        v_turb = self.turbulence.get_velocity(position, time)

        return v_mean + v_eddy + v_turb

    def get_velocity_batch(
        self,
        positions: np.ndarray,
        time: Optional[float] = None,
    ) -> np.ndarray:
        """
        Get total ocean current velocity at multiple positions (vectorized).

        Args:
            positions: Positions array of shape (N, 3) in NED frame
            time: Simulation time (uses current_time if None)

        Returns:
            Velocities array of shape (N, 3) in NED frame
        """
        if time is None:
            time = self.current_time

        positions = np.asarray(positions, dtype=np.float64)
        n_points = positions.shape[0]

        v_eddy = self.eddy_field.get_velocity_batch(positions, time)

        v_turb_single = self.turbulence.get_velocity(positions[0], time)

        velocities = np.zeros((n_points, 3))
        for i in range(n_points):
            v_mean = self.mean_current.get_velocity(positions[i], time)
            velocities[i] = v_mean + v_eddy[i] + v_turb_single

        return velocities

    def get_velocity_body(
        self,
        vehicle_state: np.ndarray,
    ) -> np.ndarray:
        """
        Get current velocity in vehicle body frame.

        Args:
            vehicle_state: [x, y, z, phi, theta, psi, u, v, w, p, q, r]

        Returns:
            Current velocity in body frame [u_c, v_c, w_c, 0, 0, 0]
        """
        from ...utils import geomutils as geom

        position = vehicle_state[0:3]
        roll, pitch, yaw = vehicle_state[3], vehicle_state[4], vehicle_state[5]

        vel_ned = self.get_velocity(position)
        R_body_ned = geom.Rzyx(roll, pitch, yaw)
        vel_body = R_body_ned.T @ vel_ned

        return np.array([vel_body[0], vel_body[1], vel_body[2], 0.0, 0.0, 0.0])

    def __call__(self, vehicle_state: np.ndarray) -> np.ndarray:
        """Callable interface for getting body frame velocity."""
        return self.get_velocity_body(vehicle_state)

    def is_safe_from_eddies(
        self,
        position: np.ndarray,
        safety_distance: float = 30.0,
    ) -> bool:
        """
        检查位置是否远离所有涡旋中心。

        类似 Terrain.get_clearance()，属于洋流模型自身的几何查询能力。

        Args:
            position: 待检查位置 [x, y, ...] (至少 2 维)
            safety_distance: 距涡旋中心的最小安全距离 (m)

        Returns:
            True 如果位置安全（远离所有涡旋）
        """
        eddies = getattr(self.eddy_field, 'eddies', [])
        if not eddies:
            return True
        pos_2d = np.asarray(position[:2])
        for eddy in eddies:
            if np.linalg.norm(pos_2d - eddy.center[:2]) < safety_distance:
                return False
        return True

    def get_info(self) -> dict:
        """Get current state information."""
        return {
            'current_time': self.current_time,
            'mean_current': self.mean_current.get_info(),
            'eddy_field': self.eddy_field.get_info(),
            'turbulence': self.turbulence.get_info(),
        }

    def get_field(
        self,
        x_range: tuple = None,
        y_range: tuple = None,
        depth: float = -25.0,
        resolution: float = 50.0,
        time: float = None,
    ) -> tuple:
        """
        Get velocity field for visualization.

        Args:
            x_range: (x_min, x_max) range (uses bounds if None)
            y_range: (y_min, y_max) range (uses bounds if None)
            depth: Depth for field computation
            resolution: Grid spacing
            time: Simulation time (uses current_time if None)

        Returns:
            (X, Y, U, V, speed) meshgrid arrays
        """
        if x_range is None:
            x_range = (self.x_min, self.x_max)
        if y_range is None:
            y_range = (self.y_min, self.y_max)
        if time is None:
            time = self.current_time

        x = np.arange(x_range[0], x_range[1], resolution)
        y = np.arange(y_range[0], y_range[1], resolution)
        X, Y = np.meshgrid(x, y)

        _, _, U_eddy, V_eddy = self.eddy_field.get_field(
            x_range, y_range, resolution, depth
        )

        pos_sample = np.array([0.0, 0.0, depth])
        v_mean = self.mean_current.get_velocity(pos_sample, time)
        U_mean = np.full_like(X, v_mean[0])
        V_mean = np.full_like(Y, v_mean[1])

        v_turb = self.turbulence.get_velocity(pos_sample, time)
        U_turb = np.full_like(X, v_turb[0])
        V_turb = np.full_like(Y, v_turb[1])

        U = U_mean + U_eddy + U_turb
        V = V_mean + V_eddy + V_turb
        speed = np.sqrt(U ** 2 + V ** 2)

        return X, Y, U, V, speed

    @property
    def bounds(self) -> dict:
        """Spatial bounds."""
        return {
            'x': (self.x_min, self.x_max),
            'y': (self.y_min, self.y_max),
        }

    def __repr__(self) -> str:
        components = []
        if self.config.mean_current.enabled:
            components.append(f"mean({self.config.mean_current.strength:.2f}m/s)")
        if self.config.eddy_field.enabled:
            components.append(f"eddy({len(self.eddy_field.eddies)})")
        if self.config.turbulence.enabled:
            components.append(f"turb({self.config.turbulence.intensity:.2f}m/s)")
        if not components:
            components.append("calm")
        return f"Current({', '.join(components)})"
