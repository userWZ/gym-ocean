"""
NTNU AUV Configuration.

Physical parameters from gym_auv (NTNU's 3D AUV model).
This model is optimized for RL training with simpler dynamics
compared to the high-fidelity Remus100 model.

Reference: gym_auv/utils/state_space_3d.py
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import math


@dataclass
class NTNUConfig:
    """
    Configuration for NTNU AUV model (from gym_auv).

    Physical Specifications:
        - Length: 1.08 m
        - Diameter: 0.15 m
        - Mass: 18 kg
        - Max speed: 2 m/s
        - Max thrust: 14 N
        - Max rudder/elevator: 30°

    This model is designed for RL training and has:
        - Simpler thrust model (direct force input)
        - Larger control surface angles
        - Slightly positive buoyancy
    """

    # =========================================================================
    # Basic Physical Parameters
    # =========================================================================
    mass: float = 18.0                  # Mass (kg)
    length: float = 1.08                # Length (m)
    diameter: float = 0.15              # Cylinder diameter (m)
    rho: float = 1000.0                 # Water density (kg/m³)
    g: float = 9.81                     # Gravity (m/s²)

    # =========================================================================
    # Geometry
    # =========================================================================
    @property
    def radius(self) -> float:
        """Radius (m)"""
        return self.diameter / 2

    # =========================================================================
    # Weight and Buoyancy
    # =========================================================================
    @property
    def W(self) -> float:
        """Weight (N)"""
        return self.mass * self.g

    @property
    def B(self) -> float:
        """Buoyancy (N) - slightly positive buoyancy"""
        return self.W + 1.0  # 1N positive buoyancy

    # Center of gravity (w.r.t. CO)
    z_G: float = 0.01                   # CG z-coordinate (m)

    @property
    def r_G(self) -> np.ndarray:
        """Center of gravity position"""
        return np.array([0.0, 0.0, self.z_G])

    # =========================================================================
    # Moments of Inertia
    # =========================================================================
    @property
    def I_x(self) -> float:
        """Roll moment of inertia (kg·m²)"""
        return (2/5) * self.mass * self.radius**2

    @property
    def I_y(self) -> float:
        """Pitch moment of inertia (kg·m²)"""
        return (1/5) * self.mass * ((self.length/2)**2 + self.radius**2)

    @property
    def I_z(self) -> float:
        """Yaw moment of inertia (kg·m²)"""
        return self.I_y

    # =========================================================================
    # Added Mass (Lamb's k-factors)
    # =========================================================================
    def compute_lamb_factors(self) -> dict:
        """Compute Lamb's k-factors for ellipsoid added mass."""
        r = self.radius
        L = self.length

        # Eccentricity
        e = math.sqrt(1 - (r / (L/2))**2)

        # Auxiliary parameters
        alpha_0 = 2 * (1 - e**2) / e**3 * (0.5 * math.log((1+e)/(1-e)) - e)
        beta_0 = 1 / e**2 - (1 - e**2) / (2 * e**3) * math.log((1+e)/(1-e))

        # k-factors
        k1 = alpha_0 / (2 - alpha_0)
        k2 = beta_0 / (2 - beta_0)
        k = e**4 * (beta_0 - alpha_0) / (
            (2 - e**2) * (2*e**2 - (2 - e**2)*(beta_0 - alpha_0))
        )

        return {
            'e': e,
            'alpha_0': alpha_0,
            'beta_0': beta_0,
            'k1': k1,
            'k2': k2,
            'k': k
        }

    @property
    def added_mass_coefficients(self) -> dict:
        """Added mass coefficients."""
        lamb = self.compute_lamb_factors()
        m = self.mass

        return {
            'X_udot': -m * lamb['k1'],
            'Y_vdot': -m * lamb['k2'],
            'Z_wdot': -m * lamb['k2'],
            'K_pdot': 0.0,
            'M_qdot': -lamb['k'] * self.I_y,
            'N_rdot': -lamb['k'] * self.I_z,
        }

    # =========================================================================
    # Actuator Limits
    # =========================================================================
    thrust_min: float = 0.0             # Minimum thrust (N)
    thrust_max: float = 14.0            # Maximum thrust (N)
    rudder_max: float = 30.0 * math.pi / 180.0   # Max rudder angle (rad) = 30°
    elevator_max: float = 30.0 * math.pi / 180.0  # Max elevator angle (rad) = 30°
    U_max: float = 2.0                  # Maximum speed (m/s)

    # =========================================================================
    # Linear Damping Coefficients
    # =========================================================================
    X_u: float = -2.4
    Y_v: float = -23.0
    Y_r: float = 11.5
    Z_w: float = -23.0                  # = Y_v
    Z_q: float = -11.5                  # = -Y_r
    K_p: float = -0.3
    M_w: float = 3.1
    M_q: float = -9.7
    N_v: float = -3.1                   # = -M_w
    N_r: float = -9.7                   # = M_q

    # =========================================================================
    # Nonlinear Damping Coefficients
    # =========================================================================
    X_uu: float = -2.4
    Y_vv: float = -80.0
    Y_rr: float = 0.3
    Z_ww: float = -80.0                 # = Y_vv
    Z_qq: float = -0.3                  # = -Y_rr
    K_pp: float = -6e-4
    M_ww: float = 1.5
    M_qq: float = -9.1
    N_vv: float = -1.5                  # = -M_ww
    N_rr: float = -9.1                  # = M_qq

    # =========================================================================
    # Lift Parameters
    # =========================================================================
    C_LB: float = 1.24                  # Body-lift coefficient
    C_LF: float = 3.0                   # Fin-lift coefficient
    S_fin: float = 64e-4                # Fin area (m²)
    x_b: float = -0.4                   # Body lift position (m)
    x_fin: float = -0.4                 # Fin position (m)

    @property
    def lift_coefficients(self) -> dict:
        """Lift force coefficients."""
        r = self.radius
        rho = self.rho

        # Body Lift
        Z_uwb = -0.5 * rho * math.pi * r**2 * self.C_LB
        M_uwb = -(-0.65 * self.length - self.x_b) * Z_uwb
        Y_uvb = Z_uwb
        N_uvb = -M_uwb

        # Fin lift in Y and N
        Y_uvf = rho * self.C_LF * self.S_fin * (-1)
        N_uvf = self.x_fin * Y_uvf
        Y_urf = rho * self.C_LF * self.S_fin * (-self.x_fin)
        N_urf = self.x_fin * Y_urf
        Y_uudr = rho * self.C_LF * self.S_fin
        N_uudr = self.x_fin * Y_uudr

        # Fin lift in Z and M
        Z_uwf = -rho * self.C_LF * self.S_fin
        M_uwf = -self.x_fin * Z_uwf
        Z_uqf = -rho * self.C_LF * self.S_fin * (-self.x_fin)
        M_uqf = -self.x_fin * Z_uqf
        Z_uuds = -rho * self.C_LF * self.S_fin
        M_uuds = -self.x_fin * Z_uuds

        return {
            'Z_uwb': Z_uwb, 'M_uwb': M_uwb, 'Y_uvb': Y_uvb, 'N_uvb': N_uvb,
            'Y_uvf': Y_uvf, 'N_uvf': N_uvf, 'Y_urf': Y_urf, 'N_urf': N_urf,
            'Y_uudr': Y_uudr, 'N_uudr': N_uudr,
            'Z_uwf': Z_uwf, 'M_uwf': M_uwf, 'Z_uqf': Z_uqf, 'M_uqf': M_uqf,
            'Z_uuds': Z_uuds, 'M_uuds': M_uuds,
        }

    # =========================================================================
    # Rudder/Elevator Low-pass Filter
    # =========================================================================
    lowpass_tau: float = 0.2            # Low-pass filter time constant (s)

    # =========================================================================
    # Simulation Parameters
    # =========================================================================
    step_size: float = 0.1              # Time step (s)
    safety_radius: float = 1.0          # Safety radius for collision (m)

    # =========================================================================
    # Initial Conditions
    # =========================================================================
    initial_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    initial_attitude: np.ndarray = field(default_factory=lambda: np.zeros(3))
    initial_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    initial_angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        """Validate configuration after initialization."""
        if not isinstance(self.initial_position, np.ndarray):
            self.initial_position = np.array(self.initial_position)
        if not isinstance(self.initial_attitude, np.ndarray):
            self.initial_attitude = np.array(self.initial_attitude)
        if not isinstance(self.initial_velocity, np.ndarray):
            self.initial_velocity = np.array(self.initial_velocity)
        if not isinstance(self.initial_angular_velocity, np.ndarray):
            self.initial_angular_velocity = np.array(self.initial_angular_velocity)

    @classmethod
    def from_dict(cls, config_dict: dict) -> 'NTNUConfig':
        """
        Create configuration from dictionary.
        
        Args:
            config_dict: Dictionary with configuration parameters
        
        Returns:
            NTNUConfig instance
        """
        config = cls()
        
        # Update with provided values
        for key, value in config_dict.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        return config
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return {
            'mass': self.mass,
            'length': self.length,
            'diameter': self.diameter,
            'thrust_max': self.thrust_max,
            'rudder_max': self.rudder_max,
            'elevator_max': self.elevator_max,
            'safety_radius': self.safety_radius,
            'step_size': self.step_size,
        }
