"""
Ocean environment configuration dataclasses.

Defines configuration structures for the multi-scale ocean current system.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class MeanCurrentConfig:
    """
    Large-scale mean current configuration.

    Models background ocean current with optional tidal variation,
    depth-dependent decay, and OU process for slow temporal variation.

    Physical model:
        V_mean(t, z) = [V_base(t) + V_tidal(t)] × exp(-depth_decay_rate × |z|)
        
        With OU process (if ou_enabled=True):
            dV_base = -θ(V_base - V_target)dt + σ dW
            θ = 1/ou_time_scale
        
        With tidal (if tidal_enabled=True):
            V_tidal(t) = tidal_amplitude × cos(2π/tidal_period × t + tidal_phase)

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

    # Base flow parameters
    strength: float = 0.3
    direction: Optional[float] = None  # None = random on reset
    vertical_angle: float = 0.0

    # Tidal parameters
    tidal_enabled: bool = False
    tidal_period: float = 44712.0  # M2 tide period in seconds (~12.42h)
    tidal_amplitude: float = 0.2
    tidal_phase: float = 0.0

    # OU process for slow temporal variation
    ou_enabled: bool = False
    ou_time_scale: float = 300.0  # Correlation time [s], ~5 minutes
    ou_intensity: float = 0.05    # Variation intensity [m/s]

    # Depth decay
    depth_decay_rate: float = 0.01  # e^(-0.01*100m) ≈ 37% at 100m depth


@dataclass
class EddyConfig:
    """
    Single eddy (vortex) configuration.

    Attributes:
        center: Eddy center position [x, y] in meters
        strength: Maximum tangential velocity [m/s]
        radius: Core radius [m]
        rotation: Rotation direction: +1=counterclockwise, -1=clockwise
        depth_range: Effective depth range (z_min, z_max) in meters (negative values)
    """
    center: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0]))
    strength: float = 0.25
    radius: float = 200.0
    rotation: int = 1  # +1 counterclockwise, -1 clockwise
    depth_range: Tuple[float, float] = (-200.0, 0.0)  # z_min, z_max

    def __post_init__(self):
        """Ensure center is numpy array."""
        if not isinstance(self.center, np.ndarray):
            self.center = np.array(self.center)


@dataclass
class EddyFieldConfig:
    """
    Mesoscale eddy field configuration.

    Models multiple vortices using Rankine, Lamb-Oseen, or Gaussian vortex model.

    Physical model (Rankine vortex):
        r < R:  V_θ = V_max × (r/R)     (solid body rotation)
        r ≥ R:  V_θ = V_max × (R/r)     (potential flow)

    Physical model (Lamb-Oseen vortex):
        V_θ = (Γ/2πr) × [1 - exp(-r²/R²)]

    Physical model (Gaussian vortex):
        u_eddy = V_max × exp(-r²/L²) × [-sin(θ), cos(θ)]
        where:
            r = distance from center
            θ = atan2(y - y_i, x - x_i)
            L = characteristic length scale

    Attributes:
        enabled: Whether eddy field is active
        model: Vortex model type ("rankine", "lamb_oseen", or "gaussian")
        count: Number of randomly generated eddies
        strength_range: Range of eddy strengths [m/s]
        radius_range: Range of eddy radii (or length scales for Gaussian) [m]
        eddies: List of fixed eddy configurations (overrides random generation)
        dynamic: Whether eddies move/evolve (future extension)
        drift_speed: Eddy drift speed [m/s] (if dynamic=True)
    """
    enabled: bool = False
    model: str = "rankine"  # "rankine", "lamb_oseen", or "gaussian"

    # Random generation parameters
    count: int = 0
    strength_range: Tuple[float, float] = (0.15, 0.35)
    radius_range: Tuple[float, float] = (150.0, 400.0)

    # Fixed eddies (if specified, overrides random generation)
    eddies: Optional[List[EddyConfig]] = None

    # Dynamic evolution (future extension)
    dynamic: bool = False
    drift_speed: float = 0.05

    # Performance optimization
    cutoff_factor: float = 3.0  # Skip eddies when r > cutoff_factor * radius


@dataclass
class TurbulenceConfig:
    """
    Small-scale turbulence configuration.

    Uses Ornstein-Uhlenbeck process for temporally correlated noise.

    Physical model (OU process):
        dV = -θ(V - μ)dt + σ dW

    Discrete form (Euler-Maruyama):
        V[t+Δt] = V[t] + θ(μ - V[t])Δt + σ√Δt × N(0,1)

    Parameters:
        θ = 1/time_scale (reversion rate)
        μ = 0 (zero mean for turbulence)
        σ = intensity (standard deviation)

    Attributes:
        enabled: Whether turbulence is active
        intensity: Turbulence intensity [m/s], standard deviation, range [0.0 - 0.3]
        time_scale: Correlation time [s], range [0.5 - 5.0]
        spatial_correlation_length: Spatial correlation length [m], 0=spatially independent
        depth_enhancement: Whether to enhance turbulence near seafloor
        seafloor_depth: Seafloor depth [m] (negative)
        enhancement_height: Height of enhanced layer [m]
        enhancement_factor: Enhancement multiplier
    """
    enabled: bool = False

    # Core OU process parameters
    intensity: float = 0.05  # Standard deviation [m/s]
    time_scale: float = 2.0  # Correlation time [s]

    # Spatial variation (future extension)
    spatial_correlation_length: float = 0.0  # 0 = spatially independent

    # Depth enhancement (future extension)
    depth_enhancement: bool = False
    seafloor_depth: float = -100.0
    enhancement_height: float = 10.0
    enhancement_factor: float = 2.0


@dataclass
class OceanConfig:
    """
    Complete ocean environment configuration.

    Composes configurations for all ocean current components:
    - Mean current (large-scale background flow)
    - Eddy field (mesoscale vortices)
    - Turbulence (small-scale random perturbations)

    Attributes:
        mean_current: Large-scale mean current configuration
        eddy_field: Mesoscale eddy field configuration
        turbulence: Small-scale turbulence configuration
        seed: Random seed for reproducibility (None = random)
        dt: Time step [s]
        bounds: Spatial bounds ((x_min, x_max), (y_min, y_max)) in meters
        domain_randomization: Domain randomization configuration
    """
    mean_current: MeanCurrentConfig = field(default_factory=MeanCurrentConfig)
    eddy_field: EddyFieldConfig = field(default_factory=EddyFieldConfig)
    turbulence: TurbulenceConfig = field(default_factory=TurbulenceConfig)

    # Global parameters
    seed: Optional[int] = None
    dt: float = 0.1
    bounds: Tuple[Tuple[float, float], Tuple[float, float]] = (
        (0.0, 5000.0),
        (0.0, 5000.0),
    )

    # Domain randomization (future extension)
    domain_randomization: Optional[Dict[str, Dict]] = None
