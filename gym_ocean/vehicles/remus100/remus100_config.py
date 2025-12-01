"""
Remus100 AUV Configuration based on Fossen's model.

Physical parameters from:
- T. I. Fossen (2021). Handbook of Marine Craft Hydrodynamics and Motion Control. 
  2nd Edition, Wiley. Section 8.4.2
- B. Allen et al. (2000). Propulsion system performance enhancements on REMUS AUVs.

References:
    B. Allen, W. S. Vorus and T. Prestero, "Propulsion system performance 
    enhancements on REMUS AUVs," OCEANS 2000 MTS/IEEE Conference and 
    Exhibition. Conference Proceedings, 2000, pp. 1869-1873 vol.3, 
    doi: 10.1109/OCEANS.2000.882209.
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import math


@dataclass
class Remus100Config:
    """
    Configuration for Remus 100 AUV based on Fossen's implementation.
    
    Physical Specifications:
        - Length: 1.6 m
        - Diameter: 0.19 m
        - Mass: ~31.9 kg (computed via Lamb's theory)
        - Max speed: 2.5 m/s @ 1525 rpm
        - Max depth: 100 m
    """
    
    # =========================================================================
    # Basic Physical Parameters (from Fossen)
    # =========================================================================
    length: float = 1.6                 # Length (m)
    diameter: float = 0.19              # Cylinder diameter (m)
    rho: float = 1026.0                 # Water density (kg/m³)
    g: float = 9.81                     # Gravity (m/s²)
    
    # =========================================================================
    # Geometry (Ellipsoid Approximation for Lamb's Theory)
    # =========================================================================
    # Semi-axes: a = L/2, b = diam/2
    @property
    def semi_axis_a(self) -> float:
        """Semi-axis in surge direction (m)"""
        return self.length / 2
    
    @property
    def semi_axis_b(self) -> float:
        """Semi-axis in sway/heave direction (m)"""
        return self.diameter / 2
    
    # =========================================================================
    # Mass and Inertia (computed using Lamb's theory)
    # =========================================================================
    @property
    def mass(self) -> float:
        """Mass of ellipsoid (kg) - Fossen Eq. (8.45)"""
        a = self.semi_axis_a
        b = self.semi_axis_b
        return (4.0/3.0) * math.pi * self.rho * a * b**2
    
    @property
    def Ix(self) -> float:
        """Roll moment of inertia (kg·m²) - Fossen Eq. (8.46)"""
        m = self.mass
        b = self.semi_axis_b
        return (2.0/5.0) * m * b**2
    
    @property
    def Iy(self) -> float:
        """Pitch moment of inertia (kg·m²) - Fossen Eq. (8.46)"""
        m = self.mass
        a = self.semi_axis_a
        b = self.semi_axis_b
        return (1.0/5.0) * m * (a**2 + b**2)
    
    @property
    def Iz(self) -> float:
        """Yaw moment of inertia (kg·m²) - Fossen Eq. (8.46)"""
        return self.Iy
    
    # =========================================================================
    # Center of Gravity and Buoyancy (w.r.t. CO)
    # =========================================================================
    r_bg: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.02]))  # CG w.r.t. CO (m)
    r_bb: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))   # CB w.r.t. CO (m)
    
    @property
    def W(self) -> float:
        """Weight (N)"""
        return self.mass * self.g
    
    @property
    def B(self) -> float:
        """Buoyancy (N) - approximately equal to weight for neutral buoyancy"""
        return self.W
    
    # =========================================================================
    # Hydrodynamics - Surface Area for Drag
    # =========================================================================
    @property
    def S(self) -> float:
        """Characteristic surface area (m²) - 70% of rectangle L × diam"""
        return 0.7 * self.length * self.diameter
    
    # Parasitic drag coefficient (from Allen et al. 2000)
    Cd: float = 0.42                    # Drag coefficient for cylinder
    
    @property
    def CD_0(self) -> float:
        """Zero-lift drag coefficient - Fossen Eq. (8.47)"""
        b = self.semi_axis_b
        return self.Cd * math.pi * b**2 / self.S
    
    # =========================================================================
    # Actuator Limits
    # =========================================================================
    # Control surface angles (rad)
    max_rudder: float = 15.0 * math.pi / 180.0        # 15 degrees
    max_stern_plane: float = 15.0 * math.pi / 180.0   # 15 degrees
    
    # Propeller
    max_rpm: float = 1525.0             # Maximum propeller revolution (rpm)
    
    # Actuator time constants (s)
    T_delta: float = 0.1                # Control surface time constant
    T_n: float = 1.0                    # Propeller time constant
    
    # =========================================================================
    # Propeller Parameters (Wageningen B-series)
    # =========================================================================
    D_prop: float = 0.14                # Propeller diameter (m) - 5.5 inches
    t_prop: float = 0.1                 # Thrust deduction number
    wake_factor: float = 0.944          # Wake fraction (Va = 0.944 * U)
    
    # Wageningen coefficients at zero advance (from Fossen's code)
    KT_0: float = 0.4566                # Thrust coefficient at Ja=0
    KQ_0: float = 0.0700                # Torque coefficient at Ja=0
    
    # Wageningen coefficients at Ja_max = 0.6632 (U=2.5 m/s, n=1525 rpm)
    KT_max: float = 0.1798              # Thrust coefficient at Ja_max
    KQ_max: float = 0.0312              # Torque coefficient at Ja_max
    Ja_max: float = 0.6632              # Maximum advance ratio
    
    # =========================================================================
    # Control Surface Parameters
    # =========================================================================
    S_fin: float = 0.00665              # Single fin area (m²)
    
    # Tail rudder
    CL_delta_r: float = 0.5             # Rudder lift coefficient
    A_r: float = 2 * 0.00665            # Rudder area (m²) - 2 fins
    
    # Stern plane
    CL_delta_s: float = 0.7             # Stern-plane lift coefficient
    A_s: float = 2 * 0.00665            # Stern-plane area (m²) - 2 fins
    
    @property
    def x_r(self) -> float:
        """Rudder x-position (m) - at tail"""
        return -self.semi_axis_a
    
    @property
    def x_s(self) -> float:
        """Stern-plane x-position (m) - at tail"""
        return -self.semi_axis_a
    
    # =========================================================================
    # Damping Parameters
    # =========================================================================
    # Low-speed linear damping time constants (s)
    T_surge: float = 20.0               # Surge time constant
    T_sway: float = 20.0                # Sway time constant
    T_heave: float = 20.0               # Heave time constant (equal to sway)
    T_yaw: float = 1.0                  # Yaw time constant
    
    # Relative damping ratios
    zeta_roll: float = 0.3              # Roll damping ratio
    zeta_pitch: float = 0.8             # Pitch damping ratio
    
    # Added mass roll coefficient
    r44: float = 0.3                    # A44 = r44 * Ix
    
    # =========================================================================
    # Control Gains (for normalization)
    # =========================================================================
    thrust_gain: float = 1.0            # Thrust scaling factor
    rudder_gain: float = 1.0            # Rudder scaling factor
    elevator_gain: float = 1.0          # Elevator scaling factor
    
    # =========================================================================
    # Energy Model Parameters
    # =========================================================================
    base_power: float = 20.0            # Base power consumption (W)
    thrust_power_coeff: float = 100.0   # W per unit thrust
    control_power_coeff: float = 5.0    # W per unit control deflection
    
    # =========================================================================
    # Initial Conditions
    # =========================================================================
    initial_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    initial_attitude: np.ndarray = field(default_factory=lambda: np.zeros(3))
    initial_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    initial_angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    # =========================================================================
    # Simulation Parameters
    # =========================================================================
    step_size: float = 0.1              # Time step (s)
    safety_radius: float = 1.0          # Safety radius for collision (m)
    
    # =========================================================================
    # Lamb's k-factors (for added mass computation)
    # =========================================================================
    def compute_lamb_factors(self) -> dict:
        """
        Compute Lamb's k-factors for ellipsoid added mass.
        
        Returns:
            Dictionary with k1, k2, k_prime, alpha_0, beta_0, e
            
        Reference: Fossen (2021), Section 8.4.2, Eq. (8.48)-(8.50)
        """
        a = self.semi_axis_a
        b = self.semi_axis_b
        
        # Eccentricity
        e = math.sqrt(1 - (b/a)**2)
        
        # Auxiliary parameters
        alpha_0 = (2 * (1 - e**2) / e**3) * (0.5 * math.log((1+e)/(1-e)) - e)
        beta_0 = 1/e**2 - (1 - e**2)/(2 * e**3) * math.log((1+e)/(1-e))
        
        # k-factors
        k1 = alpha_0 / (2 - alpha_0)
        k2 = beta_0 / (2 - beta_0)
        k_prime = e**4 * (beta_0 - alpha_0) / (
            (2 - e**2) * (2*e**2 - (2 - e**2)*(beta_0 - alpha_0))
        )
        
        return {
            'e': e,
            'alpha_0': alpha_0,
            'beta_0': beta_0,
            'k1': k1,
            'k2': k2,
            'k_prime': k_prime
        }
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        # Ensure numpy arrays
        if not isinstance(self.r_bg, np.ndarray):
            self.r_bg = np.array(self.r_bg)
        if not isinstance(self.r_bb, np.ndarray):
            self.r_bb = np.array(self.r_bb)
        if not isinstance(self.initial_position, np.ndarray):
            self.initial_position = np.array(self.initial_position)
        if not isinstance(self.initial_attitude, np.ndarray):
            self.initial_attitude = np.array(self.initial_attitude)
        if not isinstance(self.initial_velocity, np.ndarray):
            self.initial_velocity = np.array(self.initial_velocity)
        if not isinstance(self.initial_angular_velocity, np.ndarray):
            self.initial_angular_velocity = np.array(self.initial_angular_velocity)
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary for compatibility."""
        return {
            'mass': self.mass,
            'length': self.length,
            'diameter': self.diameter,
            'Ix': self.Ix,
            'Iy': self.Iy,
            'Iz': self.Iz,
            'max_rudder': self.max_rudder,
            'max_stern_plane': self.max_stern_plane,
            'max_rpm': self.max_rpm,
            'safety_radius': self.safety_radius,
            'step_size': self.step_size,
        }
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> 'Remus100Config':
        """
        Create configuration from dictionary with backward compatibility.
        
        Maps old parameter names to new ones:
        - max_thrust -> Not used (Remus100 uses max_rpm)
        - max_rudder_angle -> max_rudder
        - max_elevator_angle -> max_stern_plane
        """
        # Create a copy to avoid modifying original
        params = config_dict.copy()
        
        # Map old names to new names
        if 'max_rudder_angle' in params:
            params['max_rudder'] = params.pop('max_rudder_angle')
        if 'max_elevator_angle' in params:
            params['max_stern_plane'] = params.pop('max_elevator_angle')
        
        # Remove unsupported parameters
        params.pop('max_thrust', None)  # Remus100 uses max_rpm instead
        
        return cls(**params)

