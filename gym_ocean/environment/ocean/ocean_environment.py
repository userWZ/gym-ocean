"""
Multi-scale ocean environment.

Main interface for the composite ocean current system, combining:
- Large-scale mean current (background flow + tidal)
- Mesoscale eddy field (vortices)
- Small-scale turbulence (O-U process)
"""

from typing import Optional, Union

import numpy as np

from .configs import OceanConfig, get_ocean_preset
from .components import MeanCurrent, EddyField, Turbulence


class OceanEnvironment:
    """
    Multi-scale composite ocean current environment.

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
        ocean = OceanEnvironment.from_preset("moderate")

        # From config
        config = OceanConfig(...)
        ocean = OceanEnvironment(config)

        # In simulation loop
        ocean.reset()
        for step in range(max_steps):
            ocean.simulate_step(dt)
            velocity = ocean.get_velocity(position, time)

    Attributes:
        config: Ocean environment configuration
        mean_current: Large-scale mean current component
        eddy_field: Mesoscale eddy field component
        turbulence: Small-scale turbulence component
        current_time: Current simulation time
    """

    def __init__(
        self,
        config: Optional[OceanConfig] = None,
        preset: Optional[str] = None,
    ):
        """
        Initialize ocean environment.

        Args:
            config: Ocean configuration (if None, uses preset or default)
            preset: Preset name ("calm", "moderate", "rough")
        """
        # Resolve configuration
        if config is not None:
            self.config = config
        elif preset is not None:
            self.config = get_ocean_preset(preset)
        else:
            self.config = OceanConfig()  # Default

        # Initialize RNG
        self._rng = np.random.default_rng(self.config.seed)

        # Initialize components
        self.mean_current = MeanCurrent(
            config=self.config.mean_current,
            rng=self._rng,
        )
        self.eddy_field = EddyField(
            config=self.config.eddy_field,
            bounds=self.config.bounds,
            rng=self._rng,
        )
        self.turbulence = Turbulence(
            config=self.config.turbulence,
            rng=self._rng,
        )

        # Simulation state
        self.current_time: float = 0.0

    @classmethod
    def from_preset(
        cls,
        preset: str,
        overrides: dict = None,
    ) -> "OceanEnvironment":
        """
        Create ocean environment from preset.

        Args:
            preset: Preset name ("calm", "moderate", "rough")
            overrides: Optional parameter overrides

        Returns:
            OceanEnvironment instance
        """
        config = get_ocean_preset(preset, overrides)
        return cls(config=config)

    @classmethod
    def from_difficulty(
        cls,
        difficulty: float,
    ) -> "OceanEnvironment":
        """
        Create ocean environment from continuous difficulty level.

        Args:
            difficulty: Difficulty level [0.0 - 1.0]
                0.0 = calm (no currents)
                0.5 = moderate (light currents)
                1.0 = rough (full environment)

        Returns:
            OceanEnvironment instance
        """
        from .configs.presets import interpolate_difficulty
        config = interpolate_difficulty(difficulty)
        return cls(config=config)

    def reset(self, seed: Optional[int] = None) -> None:
        """
        Reset ocean environment.

        Resets all components and simulation time. If using domain
        randomization, applies randomization at reset.

        Args:
            seed: Optional random seed for reproducibility
        """
        # Reset RNG if seed provided
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.mean_current.rng = self._rng
            self.eddy_field.rng = self._rng
            self.turbulence.rng = self._rng

        # Reset components
        self.mean_current.reset()
        self.eddy_field.reset()
        self.turbulence.reset()

        # Reset time
        self.current_time = 0.0

    def simulate_step(self, dt: Optional[float] = None) -> None:
        """
        Advance simulation by one timestep.

        Updates time-dependent components (mean current OU process, turbulence).

        Args:
            dt: Time step (uses config.dt if None)
        """
        if dt is None:
            dt = self.config.dt

        # Update mean current OU process
        self.mean_current.simulate_step(dt)
        
        # Update turbulence state
        self.turbulence.simulate_step(dt)

        # Advance time
        self.current_time += dt

    def get_velocity(
        self,
        position: np.ndarray,
        time: Optional[float] = None,
    ) -> np.ndarray:
        """
        Get total ocean current velocity at position and time.

        Combines contributions from all three scales:
        V_total = V_mean + V_eddy + V_turbulence

        Args:
            position: Position [x, y, z] in NED frame (m)
                z is negative for underwater (e.g., z=-25 for 25m depth)
            time: Simulation time (uses current_time if None)

        Returns:
            Ocean current velocity [u, v, w] in NED frame (m/s)
        """
        if time is None:
            time = self.current_time

        # Ensure position is numpy array
        position = np.asarray(position, dtype=np.float64)

        # Get velocity from each component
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

        Combines contributions from all three scales for each position.

        Args:
            positions: Positions array of shape (N, 3) with [x, y, z] in NED frame
            time: Simulation time (uses current_time if None)

        Returns:
            Velocities array of shape (N, 3) with [u, v, w] in NED frame
        """
        if time is None:
            time = self.current_time

        positions = np.asarray(positions, dtype=np.float64)
        n_points = positions.shape[0]

        # Get eddy field velocities (vectorized)
        v_eddy = self.eddy_field.get_velocity_batch(positions, time)

        # Mean current and turbulence are spatially uniform in current implementation
        # Compute once and broadcast
        v_mean_single = self.mean_current.get_velocity(positions[0], time)
        v_turb_single = self.turbulence.get_velocity(positions[0], time)

        # For depth-dependent mean current, compute per position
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

        Compatibility interface for existing code.

        Args:
            vehicle_state: Vehicle state [x, y, z, φ, θ, ψ, u, v, w, p, q, r]
                Position (0:3), attitude (3:6), linear vel (6:9), angular vel (9:12)

        Returns:
            Current velocity in body frame [u_c, v_c, w_c, 0, 0, 0]
        """
        # Import geometry utilities
        from ...utils import geomutils as geom

        # Extract position and attitude
        position = vehicle_state[0:3]
        roll = vehicle_state[3]
        pitch = vehicle_state[4]
        yaw = vehicle_state[5]

        # Get NED velocity
        vel_ned = self.get_velocity(position)

        # Transform to body frame
        R_body_ned = geom.Rzyx(roll, pitch, yaw)
        vel_body = R_body_ned.T @ vel_ned

        # Return 6D vector (linear velocity only, no angular)
        return np.array([vel_body[0], vel_body[1], vel_body[2], 0.0, 0.0, 0.0])

    def __call__(self, vehicle_state: np.ndarray) -> np.ndarray:
        """
        Callable interface for getting body frame velocity.

        Args:
            vehicle_state: Vehicle state vector

        Returns:
            6D current velocity in body frame
        """
        return self.get_velocity_body(vehicle_state)

    def get_info(self) -> dict:
        """
        Get current state information.

        Returns:
            Dictionary with environment state
        """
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
        Get velocity field for visualization (vectorized implementation).

        Args:
            x_range: (x_min, x_max) range (uses bounds if None)
            y_range: (y_min, y_max) range (uses bounds if None)
            depth: Depth for field computation
            resolution: Grid spacing
            time: Simulation time (uses current_time if None)

        Returns:
            Tuple of (X, Y, U, V, speed) meshgrid arrays
        """
        if x_range is None:
            x_range = self.config.bounds[0]
        if y_range is None:
            y_range = self.config.bounds[1]
        if time is None:
            time = self.current_time

        x = np.arange(x_range[0], x_range[1], resolution)
        y = np.arange(y_range[0], y_range[1], resolution)
        X, Y = np.meshgrid(x, y)

        # Get vectorized eddy field (already optimized)
        _, _, U_eddy, V_eddy = self.eddy_field.get_field(
            x_range, y_range, resolution, depth
        )

        # Mean current is spatially uniform (only depth-dependent)
        pos_sample = np.array([0.0, 0.0, depth])
        v_mean = self.mean_current.get_velocity(pos_sample, time)
        U_mean = np.full_like(X, v_mean[0])
        V_mean = np.full_like(Y, v_mean[1])

        # Turbulence is also spatially uniform in current implementation
        v_turb = self.turbulence.get_velocity(pos_sample, time)
        U_turb = np.full_like(X, v_turb[0])
        V_turb = np.full_like(Y, v_turb[1])

        # Combine all components
        U = U_mean + U_eddy + U_turb
        V = V_mean + V_eddy + V_turb

        speed = np.sqrt(U ** 2 + V ** 2)

        return X, Y, U, V, speed

    def __repr__(self) -> str:
        """String representation."""
        components = []
        if self.config.mean_current.enabled:
            components.append(f"mean({self.config.mean_current.strength:.2f}m/s)")
        if self.config.eddy_field.enabled:
            components.append(f"eddy({len(self.eddy_field.eddies)})")
        if self.config.turbulence.enabled:
            components.append(f"turb({self.config.turbulence.intensity:.2f}m/s)")

        if not components:
            components.append("calm")

        return f"OceanEnvironment({', '.join(components)})"
