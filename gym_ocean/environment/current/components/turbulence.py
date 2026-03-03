"""
Small-scale turbulence component.

Uses Ornstein-Uhlenbeck process for temporally correlated random perturbations.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class TurbulenceConfig:
    """
    Small-scale turbulence configuration (Ornstein-Uhlenbeck process).

    Physical model:
        dV = -θ(V - μ)dt + σ dW
        θ = 1/time_scale, μ = 0, σ = intensity

    Attributes:
        enabled: Whether turbulence is active
        intensity: Turbulence intensity [m/s], range [0.0 - 0.3]
        time_scale: Correlation time [s], range [0.5 - 5.0]
        spatial_correlation_length: Spatial correlation length [m], 0=independent
        depth_enhancement: Whether to enhance near seafloor
        seafloor_depth: Seafloor depth [m] (negative)
        enhancement_height: Height of enhanced layer [m]
        enhancement_factor: Enhancement multiplier
    """
    enabled: bool = False
    intensity: float = 0.05
    time_scale: float = 2.0
    spatial_correlation_length: float = 0.0
    depth_enhancement: bool = False
    seafloor_depth: float = -100.0
    enhancement_height: float = 10.0
    enhancement_factor: float = 2.0


class Turbulence:
    """
    Small-scale turbulence using Ornstein-Uhlenbeck process.

    Physical model (continuous):
        dV = -θ(V - μ)dt + σ dW

    Discrete form (Euler-Maruyama):
        V[t+Δt] = V[t] + θ(μ - V[t])Δt + σ√Δt × N(0,1)

    Parameters:
        θ = 1/time_scale (reversion rate)
        μ = 0 (zero mean for turbulence)
        σ = intensity (standard deviation)

    The OU process produces smooth, temporally correlated noise that models
    realistic small-scale turbulent fluctuations in ocean currents.

    Attributes:
        config: Turbulence configuration
        state: Current turbulence velocity state [u, v, w]
        rng: Random number generator
    """

    def __init__(
        self,
        config: TurbulenceConfig,
        rng: Optional[np.random.Generator] = None,
    ):
        """
        Initialize turbulence component.

        Args:
            config: Turbulence configuration
            rng: Random number generator (creates new if None)
        """
        self.config = config
        self.rng = rng if rng is not None else np.random.default_rng()

        # Internal state: 3D velocity perturbation [u, v, w]
        self._state: np.ndarray = np.zeros(3)

        # Precompute OU parameters
        self._theta = 1.0 / self.config.time_scale if self.config.time_scale > 0 else 1.0

    def reset(self, seed: Optional[int] = None) -> None:
        """
        Reset turbulence state.

        Initializes state to zero (mean of OU process).

        Args:
            seed: Optional random seed
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Reset to zero (equilibrium mean)
        self._state = np.zeros(3)

    def simulate_step(self, dt: float) -> None:
        """
        Advance turbulence simulation by one timestep.

        Uses Euler-Maruyama discretization of the OU process.

        Args:
            dt: Time step [s]
        """
        if not self.config.enabled:
            return

        # OU process parameters
        theta = self._theta
        mu = 0.0  # Zero mean for turbulence
        sigma = self.config.intensity

        # Euler-Maruyama integration
        # V[t+dt] = V[t] + θ(μ - V[t])dt + σ√dt × N(0,1)
        drift = theta * (mu - self._state) * dt
        diffusion = sigma * np.sqrt(dt) * self.rng.standard_normal(3)

        self._state = self._state + drift + diffusion

    def get_velocity(
        self,
        position: np.ndarray,
        time: float,
    ) -> np.ndarray:
        """
        Get turbulence velocity at given position and time.

        Note: Current implementation is spatially uniform (same turbulence
        everywhere). Spatial correlation can be added in future.

        Args:
            position: Position [x, y, z] in NED frame (m)
            time: Current simulation time (s) - not used in basic implementation

        Returns:
            Turbulence velocity [u, v, w] in NED frame (m/s)
        """
        if not self.config.enabled:
            return np.zeros(3)

        velocity = self._state.copy()

        # Optional depth enhancement near seafloor
        if self.config.depth_enhancement:
            depth = abs(position[2])
            seafloor_depth = abs(self.config.seafloor_depth)
            height_above_seafloor = seafloor_depth - depth

            if 0 < height_above_seafloor < self.config.enhancement_height:
                # Linear enhancement factor
                enhancement = 1.0 + (self.config.enhancement_factor - 1.0) * \
                    (1.0 - height_above_seafloor / self.config.enhancement_height)
                velocity = velocity * enhancement

        return velocity

    @property
    def state(self) -> np.ndarray:
        """Current turbulence state [u, v, w]."""
        return self._state.copy()

    def get_info(self) -> dict:
        """
        Get current state information.

        Returns:
            Dictionary with current state
        """
        return {
            'enabled': self.config.enabled,
            'intensity': self.config.intensity,
            'time_scale': self.config.time_scale,
            'state': self._state.copy(),
            'state_magnitude': np.linalg.norm(self._state),
        }

    def get_statistics(self, n_samples: int = 1000, dt: float = 0.1) -> dict:
        """
        Compute empirical statistics of the OU process.

        Useful for verification that the process behaves as expected.
        Theoretical values:
            - Mean: 0
            - Variance: σ² / (2θ) = intensity² × time_scale / 2

        Args:
            n_samples: Number of samples to generate
            dt: Time step for simulation

        Returns:
            Dictionary with empirical statistics
        """
        # Save current state
        saved_state = self._state.copy()

        # Generate samples
        samples = []
        self._state = np.zeros(3)

        # Burn-in period
        for _ in range(100):
            self.simulate_step(dt)

        # Collect samples
        for _ in range(n_samples):
            self.simulate_step(dt)
            samples.append(self._state.copy())

        samples = np.array(samples)

        # Restore state
        self._state = saved_state

        # Theoretical variance
        theoretical_var = (self.config.intensity ** 2) * self.config.time_scale / 2

        return {
            'mean': np.mean(samples, axis=0),
            'std': np.std(samples, axis=0),
            'variance': np.var(samples, axis=0),
            'theoretical_variance': theoretical_var,
            'min': np.min(samples, axis=0),
            'max': np.max(samples, axis=0),
        }
