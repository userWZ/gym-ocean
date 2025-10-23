"""
Simple stochastic ocean current model.

Refactored from objects/current3d.py with improvements.
"""

from typing import Optional

import numpy as np


class SimpleCurrent:
    """
    Simple stochastic ocean current model.
    
    Models ocean current as a first-order stochastic differential equation:
    dVc/dt = -μ*Vc + w(t)
    
    where:
    - μ: damping coefficient
    - w(t): white noise
    
    This provides:
    - Random time-varying currents
    - Bounded velocity
    - Smooth evolution
    - Coordinate transformation to body frame
    
    Attributes:
        mu: Current damping coefficient (controls smoothness)
        V_min: Minimum current velocity [m/s]
        V_max: Maximum current velocity [m/s]
        V_current: Current velocity magnitude [m/s]
        alpha: Horizontal direction angle [rad] (0 = North)
        beta: Vertical direction angle [rad] (positive = downward)
        dt: Simulation timestep [s]
    """
    
    def __init__(
        self,
        mu: float = 0.2,
        V_min: float = 0.0,
        V_max: float = 1.0,
        V_init: float = 0.5,
        alpha_init: float = 0.0,
        beta_init: float = 0.0,
        dt: float = 0.1
    ):
        """
        Initialize simple current model.
        
        Args:
            mu: Damping coefficient (0.1-0.5, higher = smoother)
            V_min: Minimum current speed [m/s]
            V_max: Maximum current speed [m/s]
            V_init: Initial current speed [m/s]
            alpha_init: Initial horizontal angle [rad]
            beta_init: Initial vertical angle [rad]
            dt: Simulation timestep [s]
        """
        self.mu = mu
        self.V_min = V_min
        self.V_max = V_max
        self.V_current = V_init
        self.alpha = alpha_init
        self.beta = beta_init
        self.dt = dt
        
        # History for analysis
        self.velocity_history = []
        self.direction_history = []
    
    def reset(
        self,
        V_init: Optional[float] = None,
        alpha_init: Optional[float] = None,
        beta_init: Optional[float] = None
    ) -> None:
        """
        Reset current to initial or random state.
        
        Args:
            V_init: Initial velocity (random if None)
            alpha_init: Initial horizontal angle (random if None)
            beta_init: Initial vertical angle (random if None)
        """
        if V_init is not None:
            self.V_current = V_init
        else:
            self.V_current = np.random.uniform(self.V_min, self.V_max)
        
        if alpha_init is not None:
            self.alpha = alpha_init
        else:
            self.alpha = np.random.uniform(0, 2*np.pi)
        
        if beta_init is not None:
            self.beta = beta_init
        else:
            self.beta = np.random.uniform(-np.pi/6, np.pi/6)
        
        self.velocity_history = []
        self.direction_history = []
    
    def simulate_step(self) -> None:
        """
        Simulate current evolution for one timestep.
        
        Uses Euler integration with low-pass filtering.
        """
        # Random disturbance
        w = np.random.normal(0, 1)
        
        # Check boundaries
        if (self.V_current >= self.V_max and w >= 0) or \
           (self.V_current <= self.V_min and w <= 0):
            V_dot = 0
        else:
            V_dot = -self.mu * self.V_current + w
        
        # Euler integration
        V_new = self.V_current + V_dot * self.dt
        
        # Low-pass filter for smoothness
        self.V_current = 0.99 * self.V_current + 0.01 * V_new
        
        # Optional: slowly varying direction (uncomment for random direction changes)
        # self.alpha += np.random.normal(0, 0.01)
        # self.beta += np.random.normal(0, 0.005)
        # self.beta = np.clip(self.beta, -np.pi/4, np.pi/4)
        
        # Record history
        self.velocity_history.append(self.V_current)
        self.direction_history.append((self.alpha, self.beta))
    
    def get_velocity_ned(self) -> np.ndarray:
        """
        Get current velocity in NED frame.
        
        Returns:
            3D velocity vector [North, East, Down]
        """
        return np.array([
            self.V_current * np.cos(self.alpha) * np.cos(self.beta),  # North
            self.V_current * np.sin(self.alpha) * np.cos(self.beta),  # East  
            self.V_current * np.sin(self.beta),                       # Down
        ])
    
    def get_velocity_body(self, vehicle_state: np.ndarray) -> np.ndarray:
        """
        Get current velocity in vehicle body frame.
        
        Args:
            vehicle_state: Vehicle state vector (at least 12D with attitude at [3:6])
            
        Returns:
            6D current velocity in body frame [u_c, v_c, w_c, 0, 0, 0]
        """
        # Import geometry utilities (relative import to avoid circular dependency)
        from ...utils import geomutils as geom
        
        # Extract attitude
        roll = vehicle_state[3]
        pitch = vehicle_state[4]
        yaw = vehicle_state[5]
        omega_body = vehicle_state[9:12] if len(vehicle_state) >= 12 else np.zeros(3)
        
        # Get NED velocity
        vel_current_ned = self.get_velocity_ned()
        
        # Transform to body frame
        R_body_ned = geom.Rzyx(roll, pitch, yaw)
        vel_current_body = R_body_ned.T @ vel_current_ned
        
        # Consider rotational effects: -ω × v_c
        vel_current_body_dot = -geom.S_skew(omega_body) @ vel_current_body
        
        # Return 6D current (linear velocities only, no angular)
        return np.array([*vel_current_body, 0, 0, 0])
    
    def __call__(self, vehicle_state: np.ndarray) -> np.ndarray:
        """
        Convenience method for getting body frame velocity.
        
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
            Dictionary with current state
        """
        return {
            'velocity': self.V_current,
            'alpha': self.alpha,
            'beta': self.beta,
            'velocity_ned': self.get_velocity_ned(),
        }


# Compatibility alias for backward compatibility
Current = SimpleCurrent

