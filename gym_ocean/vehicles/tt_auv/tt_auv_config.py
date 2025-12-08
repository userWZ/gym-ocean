from dataclasses import dataclass, field
from typing import Any, Dict, Tuple
import math
import numpy as np


@dataclass
class TTAUVConfig:
    """
    Configuration for the TT_OA-based AUV model.

    The parameters mirror the TT_OA dynamics while exposing common physical
    and control limits expected by gym-ocean vehicles.
    """

    # Basic physical parameters
    length: float = 2.38
    mass: float = 167.0
    rho: float = 1000.0
    g: float = 9.81

    # Centers of gravity and buoyancy
    xg: float = 0.0
    yg: float = 0.0
    zg: float = 0.0
    xb: float = 0.0
    yb: float = 0.0
    zb: float = -0.06

    # Moments of inertia
    Ix: float = 4.73
    Iy: float = 70.27
    Iz: float = 71.38

    # Hydrodynamic coefficients
    x_u_: float = -4.8e-3
    y_r_: float = -9.67e-4
    y_v_: float = -3.66e-2
    y_r: float = -4.8e-3
    y_v: float = -0.0569
    y_delta_r: float = -0.0215
    z_q_: float = -1.86e-4
    z_w_: float = -6.8e-2
    z_q: float = -0.0761
    z_w: float = -0.0830
    z_delta_s: float = -0.0330
    k_vq: float = 0.0
    k_wr: float = 0.0
    m_q_: float = -4.1e-3
    m_w_: float = -1.82e-4
    m_q: float = -0.0207
    m_w: float = 0.0372
    m_delta_s: float = 0.0213
    n_r_: float = -2.4e-3
    n_v_: float = 9.54e-4
    n_r: float = -9.67e-4
    n_v: float = -0.0186
    n_delta_r: float = 0.0099
    x_uu: float = -0.0093

    # Actuator limits
    thrust_min: float = 0.0
    thrust_max: float = 500.0
    max_rudder: float = math.radians(25.0)
    max_rudder_rate: float = math.radians(60.0)  # rad/s
    thrust_rate_limit: float = 500.0  # N/s
    T_delta: float = 0.2  # s
    T_n: float = 0.5  # s

    # Simulation and safety
    step_size: float = 0.1
    safety_radius: float = 1.0

    # Initial state
    initial_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    initial_attitude: np.ndarray = field(default_factory=lambda: np.zeros(3))
    initial_velocity: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    initial_angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))

    # Simple energy model
    base_power: float = 50.0
    thrust_power_coeff: float = 100.0
    control_power_coeff: float = 20.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization or logging."""
        return {
            'length': self.length,
            'mass': self.mass,
            'rho': self.rho,
            'g': self.g,
            'safety_radius': self.safety_radius,
            'step_size': self.step_size,
            'thrust_min': self.thrust_min,
            'thrust_max': self.thrust_max,
            'max_rudder': self.max_rudder,
        }

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> 'TTAUVConfig':
        """Create configuration from a dictionary."""
        params = cfg.copy()
        for key in ['initial_position', 'initial_attitude',
                    'initial_velocity', 'initial_angular_velocity']:
            if key in params:
                params[key] = np.array(params[key], dtype=float)
        if 'max_rudder_angle' in params:  # Backward compatibility
            params['max_rudder'] = params.pop('max_rudder_angle')
        return cls(**params)
