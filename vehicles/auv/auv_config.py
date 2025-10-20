"""
AUV configuration dataclass.

Defines all physical parameters and configuration options for an AUV.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class AUVConfig:
    """
    Configuration for an Autonomous Underwater Vehicle.
    
    Contains all physical parameters, control limits, and initial conditions.
    """
    
    # Mass properties
    mass: float = 30.5  # kg
    weight: float = 299.0  # N
    buoyancy: float = 306.0  # N
    
    # Inertia properties (kg·m²)
    Ix: float = 3.45
    Iy: float = 3.45
    Iz: float = 0.65
    
    # Dimensions (m)
    length: float = 1.6
    diameter: float = 0.19
    safety_radius: float = 1.0
    
    # Added mass coefficients
    X_udot: float = -1.0
    Y_vdot: float = -10.0
    Z_wdot: float = -10.0
    K_pdot: float = -0.2
    M_qdot: float = -3.0
    N_rdot: float = -3.0
    
    # Linear drag coefficients
    X_u: float = -1.62
    Y_v: float = -23.0
    Z_w: float = -23.0
    K_p: float = -0.5
    M_q: float = -3.0
    N_r: float = -3.0
    
    # Quadratic drag coefficients
    X_uu: float = -1.8
    Y_vv: float = -80.0
    Z_ww: float = -80.0
    K_pp: float = -0.3
    M_qq: float = -9.0
    N_rr: float = -9.0
    
    # Control effectiveness
    Y_uv: float = -28.0
    Z_uw: float = -28.0
    M_uw: float = 24.0
    N_uv: float = -24.0
    
    # Actuator limits
    max_thrust: float = 100.0  # N
    max_rudder: float = np.pi / 6  # 30 degrees
    max_elevator: float = np.pi / 12  # 15 degrees
    
    # Control input mapping
    thrust_gain: float = 1.0
    rudder_gain: float = 1.0
    elevator_gain: float = 1.0
    
    # Energy model parameters
    base_power: float = 20.0  # W (base power consumption)
    thrust_power_coeff: float = 100.0  # W per unit thrust
    control_power_coeff: float = 5.0  # W per unit control surface deflection
    
    # Initial state
    initial_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    initial_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    initial_attitude: np.ndarray = field(default_factory=lambda: np.zeros(3))
    initial_angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    # Simulation parameters
    step_size: float = 0.1  # seconds
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        # Ensure numpy arrays
        if not isinstance(self.initial_position, np.ndarray):
            self.initial_position = np.array(self.initial_position)
        if not isinstance(self.initial_velocity, np.ndarray):
            self.initial_velocity = np.array(self.initial_velocity)
        if not isinstance(self.initial_attitude, np.ndarray):
            self.initial_attitude = np.array(self.initial_attitude)
        if not isinstance(self.initial_angular_velocity, np.ndarray):
            self.initial_angular_velocity = np.array(self.initial_angular_velocity)
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return {
            'mass': self.mass,
            'weight': self.weight,
            'buoyancy': self.buoyancy,
            'Ix': self.Ix,
            'Iy': self.Iy,
            'Iz': self.Iz,
            'length': self.length,
            'diameter': self.diameter,
            'safety_radius': self.safety_radius,
            'max_thrust': self.max_thrust,
            'max_rudder': self.max_rudder,
            'max_elevator': self.max_elevator,
            'step_size': self.step_size,
        }
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> 'AUVConfig':
        """Create configuration from dictionary."""
        return cls(**config_dict)

