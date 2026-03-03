"""
Large-scale mean current component.

Models background ocean current with optional tidal variation and depth decay.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class MeanCurrentConfig:
    """
    Large-scale mean current configuration.

    Physical model:
        V_mean(t, z) = [V_base(t) + V_tidal(t)] × exp(-depth_decay_rate × |z|)

    Attributes:
        enabled: Whether mean current is active
        strength: Base current speed [m/s], range [0.0 - 1.5]
        direction: Horizontal direction [rad], range [0 - 2π], 0=North
        vertical_angle: Vertical angle [rad], range [-π/6, π/6]
        tidal_enabled: Whether tidal variation is active
        tidal_period: Tidal period [s], default 44712s (M2 tide ~12.42h)
        tidal_amplitude: Tidal amplitude [m/s], range [0 - 0.5]
        tidal_phase: Initial tidal phase [rad]
        ou_enabled: Whether OU process variation is active
        ou_time_scale: OU correlation time [s], range [100 - 1000]
        ou_intensity: OU process intensity [m/s], range [0.01 - 0.2]
        depth_decay_rate: Depth decay rate [1/m], range [0 - 0.1]
    """
    enabled: bool = True
    strength: float = 0.3
    direction: Optional[float] = None
    vertical_angle: float = 0.0
    tidal_enabled: bool = False
    tidal_period: float = 44712.0
    tidal_amplitude: float = 0.2
    tidal_phase: float = 0.0
    ou_enabled: bool = False
    ou_time_scale: float = 300.0
    ou_intensity: float = 0.05
    depth_decay_rate: float = 0.01


class MeanCurrent:
    """
    Large-scale mean current with optional tidal and OU process variation.

    Physical model:
        V_mean(t, z) = [V_base(t) + V_tidal(t)] × exp(-depth_decay_rate × |z|)
        
        With OU process (slow temporal variation):
            dV_base = -θ(V_base - V_target)dt + σ dW
            θ = 1/ou_time_scale
        
        With tidal (periodic variation):
            V_tidal(t) = A × cos(2π/T × t + φ)

    The current flows in a fixed direction with time-varying magnitude due
    to tidal effects and/or OU process. Velocity decreases exponentially with depth.

    Coordinate system: NED (North-East-Down)
        - x: North direction (m)
        - y: East direction (m)
        - z: Down direction (m, negative for underwater)

    Attributes:
        config: Mean current configuration
        direction: Current direction (resolved at reset if None in config)
        rng: Random number generator
    """

    def __init__(
        self,
        config: MeanCurrentConfig,
        rng: Optional[np.random.Generator] = None,
    ):
        """
        Initialize mean current component.

        Args:
            config: Mean current configuration
            rng: Random number generator (creates new if None)
        """
        self.config = config
        self.rng = rng if rng is not None else np.random.default_rng()

        # Resolved direction (set on reset if config.direction is None)
        self._direction: float = 0.0
        
        # OU process state for strength variation
        self._ou_state: float = 0.0  # Deviation from base strength
        self._theta: float = 1.0 / self.config.ou_time_scale if self.config.ou_time_scale > 0 else 0.0

        # Initialize
        self.reset()

    def reset(self, seed: Optional[int] = None) -> None:
        """
        Reset mean current state.

        Resolves random direction if config.direction is None.
        Resets OU process state to zero.

        Args:
            seed: Optional random seed
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Resolve direction
        if self.config.direction is None:
            self._direction = self.rng.uniform(0, 2 * np.pi)
        else:
            self._direction = self.config.direction
        
        # Reset OU process state
        self._ou_state = 0.0
        self._theta = 1.0 / self.config.ou_time_scale if self.config.ou_time_scale > 0 else 0.0

    @property
    def direction(self) -> float:
        """Current flow direction in radians (0 = North)."""
        return self._direction
    
    def simulate_step(self, dt: float) -> None:
        """
        Advance simulation by one timestep.

        Updates OU process state for slow temporal variation.

        Args:
            dt: Time step [s]
        """
        if not self.config.ou_enabled:
            return
        
        # OU process: dV = -θ(V - μ)dt + σ dW
        # μ = 0 (mean deviation from base strength)
        theta = self._theta
        mu = 0.0
        sigma = self.config.ou_intensity
        
        # Euler-Maruyama integration
        drift = theta * (mu - self._ou_state) * dt
        diffusion = sigma * np.sqrt(dt) * self.rng.standard_normal()
        
        self._ou_state = self._ou_state + drift + diffusion

    def get_velocity(
        self,
        position: np.ndarray,
        time: float,
    ) -> np.ndarray:
        """
        Get mean current velocity at given position and time.

        Args:
            position: Position [x, y, z] in NED frame (m), z is negative underwater
            time: Current simulation time (s)

        Returns:
            Current velocity [u, v, w] in NED frame (m/s)
        """
        if not self.config.enabled:
            return np.zeros(3)

        # Base strength with OU process variation
        strength = self.config.strength
        if self.config.ou_enabled:
            strength = strength + self._ou_state

        # Add tidal variation
        if self.config.tidal_enabled:
            tidal = self.config.tidal_amplitude * np.cos(
                2 * np.pi / self.config.tidal_period * time + self.config.tidal_phase
            )
            strength = strength + tidal
        
        # Ensure non-negative strength
        strength = max(0.0, strength)

        # Depth decay (z is negative underwater, so use |z|)
        depth = abs(position[2])
        depth_factor = np.exp(-self.config.depth_decay_rate * depth)
        strength = strength * depth_factor

        # Convert to NED velocity components
        # Direction: 0 = North (positive x), π/2 = East (positive y)
        horizontal_factor = np.cos(self.config.vertical_angle)
        vertical_factor = np.sin(self.config.vertical_angle)

        u = strength * np.cos(self._direction) * horizontal_factor  # North
        v = strength * np.sin(self._direction) * horizontal_factor  # East
        w = strength * vertical_factor  # Down (positive = downward)

        return np.array([u, v, w])

    def get_info(self) -> dict:
        """
        Get current state information.

        Returns:
            Dictionary with current state
        """
        info = {
            'enabled': self.config.enabled,
            'strength': self.config.strength,
            'direction': self._direction,
            'direction_deg': np.degrees(self._direction),
            'vertical_angle': self.config.vertical_angle,
            'tidal_enabled': self.config.tidal_enabled,
            'tidal_period': self.config.tidal_period,
            'tidal_amplitude': self.config.tidal_amplitude,
            'depth_decay_rate': self.config.depth_decay_rate,
        }
        
        if self.config.ou_enabled:
            info.update({
                'ou_enabled': True,
                'ou_state': self._ou_state,
                'ou_time_scale': self.config.ou_time_scale,
                'ou_intensity': self.config.ou_intensity,
                'effective_strength': self.config.strength + self._ou_state,
            })
        
        return info
