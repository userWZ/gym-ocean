"""
Remus100 Actuator System based on Fossen's model.

Implements:
1. Wageningen B-series propeller model
2. Control surface force generation (rudder and stern plane)
3. Actuator dynamics (first-order lag)
4. Power consumption model

Reference:
    Fossen (2021), Handbook of Marine Craft Hydrodynamics and Motion Control
"""

import numpy as np
import math
from typing import Tuple

from .remus100_config import Remus100Config


class Remus100Actuators:
    """
    Actuator system for Remus 100 AUV.
    
    Components:
    - Propeller: Wageningen B-series model with thrust and torque
    - Rudder: Vertical control surface for yaw control
    - Stern plane (elevator): Horizontal control surfaces for pitch control
    
    Control Input (normalized):
        action = [thrust_cmd, rudder_cmd, elevator_cmd]
        - thrust_cmd: [0, 1] -> maps to [0, max_rpm]
        - rudder_cmd: [-1, 1] -> maps to [-max_rudder, max_rudder]
        - elevator_cmd: [-1, 1] -> maps to [-max_stern_plane, max_stern_plane]
    """
    
    def __init__(self, config: Remus100Config):
        """
        Initialize actuator system.
        
        Args:
            config: Remus100 configuration
        """
        self.config = config
        
        # Actual actuator states (physical units)
        self.n = 0.0           # Propeller revolution (rpm)
        self.delta_r = 0.0     # Rudder angle (rad)
        self.delta_s = 0.0     # Stern plane angle (rad)
        
        # Power tracking
        self.current_power = 0.0
        self.total_energy = 0.0
        
    def reset(self) -> None:
        """Reset actuators to neutral position."""
        self.n = 0.0
        self.delta_r = 0.0
        self.delta_s = 0.0
        self.current_power = 0.0
        self.total_energy = 0.0
    
    def set_controls(self, action: np.ndarray) -> Tuple[float, float, float]:
        """
        Set actuator commands with saturation (without dynamics).
        
        This sets the commanded values. The actual values evolve according
        to actuator dynamics in update_actuator_dynamics().
        
        Args:
            action: Normalized control vector [thrust_cmd, rudder_cmd, elevator_cmd]
                   - thrust_cmd: [0, 1]
                   - rudder_cmd: [-1, 1]
                   - elevator_cmd: [-1, 1]
        
        Returns:
            Tuple of (n_cmd, delta_r_cmd, delta_s_cmd) in physical units
        """
        cfg = self.config
        
        # Saturate inputs
        thrust_cmd = np.clip(action[0], 0.0, 1.0)
        rudder_cmd = np.clip(action[1], -1.0, 1.0)
        elevator_cmd = np.clip(action[2], -1.0, 1.0)
        
        # Convert to physical units
        n_cmd = thrust_cmd * cfg.max_rpm * cfg.thrust_gain
        delta_r_cmd = rudder_cmd * cfg.max_rudder * cfg.rudder_gain
        delta_s_cmd = elevator_cmd * cfg.max_stern_plane * cfg.elevator_gain
        
        return n_cmd, delta_r_cmd, delta_s_cmd
    
    def update_actuator_dynamics(
        self,
        n_cmd: float,
        delta_r_cmd: float,
        delta_s_cmd: float,
        dt: float
    ) -> None:
        """
        Update actuator states using first-order dynamics.
        
        ṅ = (n_cmd - n) / T_n
        δ̇_r = (δ_r_cmd - δ_r) / T_delta
        δ̇_s = (δ_s_cmd - δ_s) / T_delta
        
        Args:
            n_cmd: Commanded propeller rpm
            delta_r_cmd: Commanded rudder angle (rad)
            delta_s_cmd: Commanded stern plane angle (rad)
            dt: Time step (s)
        """
        cfg = self.config
        
        # First-order lag dynamics
        self.n += dt * (n_cmd - self.n) / cfg.T_n
        self.delta_r += dt * (delta_r_cmd - self.delta_r) / cfg.T_delta
        self.delta_s += dt * (delta_s_cmd - self.delta_s) / cfg.T_delta
        
        # Saturation
        self.n = np.clip(self.n, 0.0, cfg.max_rpm)
        self.delta_r = np.clip(self.delta_r, -cfg.max_rudder, cfg.max_rudder)
        self.delta_s = np.clip(self.delta_s, -cfg.max_stern_plane, cfg.max_stern_plane)
    
    def compute_propeller_thrust(self, U: float) -> Tuple[float, float]:
        """
        Compute propeller thrust and torque using Wageningen B-series model.
        
        The thrust coefficient KT and torque coefficient KQ are approximated
        as linear functions of advance ratio Ja:
            KT ≈ KT_0 + (KT_max - KT_0)/Ja_max * Ja
            KQ ≈ KQ_0 + (KQ_max - KQ_0)/Ja_max * Ja
        
        where Ja = Va/(n*D) is the advance ratio.
        
        Args:
            U: Vehicle speed (m/s)
            
        Returns:
            Tuple of (X_prop, K_prop) - thrust force and roll moment
            
        Reference: Fossen (2021), Section 11.2.2
        """
        cfg = self.config
        
        # Propeller revolution in rps
        n_rps = self.n / 60.0
        
        if abs(n_rps) < 1e-6:
            return 0.0, 0.0
        
        # Advance speed (accounting for wake)
        Va = cfg.wake_factor * U
        
        # Advance ratio
        if abs(n_rps) > 1e-6:
            Ja = Va / (abs(n_rps) * cfg.D_prop)
        else:
            Ja = 0.0
        
        # Thrust and torque coefficients (linear interpolation)
        if n_rps > 0:  # Forward thrust
            # Saturate Ja to valid range
            Ja = min(Ja, cfg.Ja_max)
            
            KT = cfg.KT_0 + (cfg.KT_max - cfg.KT_0) / cfg.Ja_max * Ja
            KQ = cfg.KQ_0 + (cfg.KQ_max - cfg.KQ_0) / cfg.Ja_max * Ja
        else:  # Reverse thrust (backing)
            KT = cfg.KT_0
            KQ = cfg.KQ_0
        
        # Thrust force: T = ρ * n² * D⁴ * KT
        X_prop = cfg.rho * cfg.D_prop**4 * KT * abs(n_rps) * n_rps
        
        # Propeller-induced roll moment: K = ρ * n² * D⁵ * KQ
        K_prop = cfg.rho * cfg.D_prop**5 * KQ * abs(n_rps) * n_rps
        
        return X_prop, K_prop
    
    def compute_control_surface_forces(
        self,
        nu_r: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute forces and moments from rudder and stern planes.
        
        Control surface forces use the standard formula:
            F = 0.5 * ρ * U² * A * CL * δ
        
        where:
            ρ: water density
            U: relative flow speed (horizontal for rudder, vertical for stern)
            A: control surface area
            CL: lift coefficient
            δ: deflection angle
        
        Args:
            nu_r: 6D relative velocity [u, v, w, p, q, r]
            
        Returns:
            Tuple of (forces, moments) - 3D vectors
            
        Reference: Fossen (2021), Section 11.2.3
        """
        cfg = self.config
        
        u_r = nu_r[0]
        v_r = nu_r[1]
        w_r = nu_r[2]
        
        # Horizontal-plane relative speed (for rudder)
        U_rh = math.sqrt(u_r**2 + v_r**2)
        
        # Vertical-plane relative speed (for stern plane)
        U_rv = math.sqrt(u_r**2 + w_r**2)
        
        forces = np.zeros(3)
        moments = np.zeros(3)
        
        # --- Rudder forces and moments ---
        if U_rh > 0.1:  # Avoid division by zero
            # Drag force (opposes motion)
            X_r = -0.5 * cfg.rho * U_rh**2 * cfg.A_r * cfg.CL_delta_r * self.delta_r**2
            
            # Sway force (proportional to deflection)
            Y_r = -0.5 * cfg.rho * U_rh**2 * cfg.A_r * cfg.CL_delta_r * self.delta_r
            
            # Yaw moment (force × lever arm)
            N_r = cfg.x_r * Y_r
            
            forces[0] += X_r
            forces[1] += Y_r
            moments[2] += N_r
        
        # --- Stern plane forces and moments ---
        if U_rv > 0.1:  # Avoid division by zero
            # Drag force (opposes motion)
            X_s = -0.5 * cfg.rho * U_rv**2 * cfg.A_s * cfg.CL_delta_s * self.delta_s**2
            
            # Heave force (proportional to deflection)
            Z_s = -0.5 * cfg.rho * U_rv**2 * cfg.A_s * cfg.CL_delta_s * self.delta_s
            
            # Pitch moment (force × lever arm)
            M_s = -cfg.x_s * Z_s
            
            forces[0] += X_s
            forces[2] += Z_s
            moments[1] += M_s
        
        return forces, moments
    
    def compute_forces_moments(
        self,
        U: float,
        nu_r: np.ndarray
    ) -> np.ndarray:
        """
        Compute total actuator forces and moments.
        
        Args:
            U: Vehicle speed (m/s)
            nu_r: 6D relative velocity [u, v, w, p, q, r]
            
        Returns:
            6D force/moment vector [X, Y, Z, K, M, N]
        """
        cfg = self.config
        
        # Propeller thrust and torque
        X_prop, K_prop = self.compute_propeller_thrust(U)
        
        # Control surface forces
        forces, moments = self.compute_control_surface_forces(nu_r)
        
        # Assemble total force/moment vector
        tau = np.array([
            (1 - cfg.t_prop) * X_prop + forces[0],  # X with thrust deduction
            forces[1],                               # Y
            forces[2],                               # Z
            K_prop / 10.0,                          # K (scaled down to match experiments)
            moments[1],                              # M
            moments[2]                               # N
        ])
        
        return tau
    
    def compute_power_consumption(self, dt: float) -> Tuple[float, float]:
        """
        Compute power consumption and energy usage.
        
        Power model:
            P = P_base + P_thrust + P_control
        
        where:
            P_base: Base power for electronics/sensors
            P_thrust: Propulsion power ∝ n²
            P_control: Control surface actuation ∝ |δ|
        
        Args:
            dt: Time step (s)
            
        Returns:
            Tuple of (current_power, energy_consumed)
        """
        cfg = self.config
        
        # Base power
        base_power = cfg.base_power
        
        # Thrust power (proportional to rpm squared)
        n_normalized = self.n / cfg.max_rpm
        thrust_power = cfg.thrust_power_coeff * (n_normalized ** 2)
        
        # Control surface power
        rudder_normalized = abs(self.delta_r / cfg.max_rudder)
        stern_normalized = abs(self.delta_s / cfg.max_stern_plane)
        control_power = cfg.control_power_coeff * (rudder_normalized + stern_normalized)
        
        # Total power
        self.current_power = base_power + thrust_power + control_power
        
        # Energy consumed this timestep
        energy_consumed = self.current_power * dt
        self.total_energy += energy_consumed
        
        return self.current_power, energy_consumed
    
    def get_state(self) -> dict:
        """
        Get current actuator state.
        
        Returns:
            Dictionary with actuator states and power info
        """
        return {
            'n': self.n,
            'delta_r': self.delta_r,
            'delta_s': self.delta_s,
            'power': self.current_power,
            'total_energy': self.total_energy,
        }
    
    @property
    def thrust(self) -> float:
        """Get current propeller rpm (for compatibility)."""
        return self.n
    
    @property
    def rudder(self) -> float:
        """Get current rudder angle (rad)."""
        return self.delta_r
    
    @property
    def elevator(self) -> float:
        """Get current stern plane angle (rad)."""
        return self.delta_s
