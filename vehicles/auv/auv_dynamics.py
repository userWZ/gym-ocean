"""
AUV dynamics module.

Implements the 6-DOF equations of motion for underwater vehicles.
"""

import numpy as np

from .auv_config import AUVConfig
from .auv_kinematics import AUVKinematics


class AUVDynamics:
    """
    6-DOF dynamics model for AUV.
    
    Implements the rigid body dynamics including:
    - Mass and inertia
    - Added mass effects
    - Hydrodynamic damping
    - Coriolis and centripetal forces
    - Restoring forces (buoyancy and gravity)
    """
    
    def __init__(self, config: AUVConfig):
        """
        Initialize dynamics model.
        
        Args:
            config: AUV configuration
        """
        self.config = config
        
        # Precompute mass matrix and its inverse
        self._M = self._compute_mass_matrix()
        self._M_inv = np.linalg.inv(self._M)
    
    def _compute_mass_matrix(self) -> np.ndarray:
        """
        Compute system mass matrix (including added mass).
        
        Returns:
            6x6 mass matrix
        """
        cfg = self.config
        
        M = np.diag([
            cfg.mass - cfg.X_udot,  # Surge
            cfg.mass - cfg.Y_vdot,  # Sway
            cfg.mass - cfg.Z_wdot,  # Heave
            cfg.Ix - cfg.K_pdot,    # Roll
            cfg.Iy - cfg.M_qdot,    # Pitch
            cfg.Iz - cfg.N_rdot,    # Yaw
        ])
        
        return M
    
    def compute_damping_matrix(self, velocity: np.ndarray) -> np.ndarray:
        """
        Compute velocity-dependent damping matrix.
        
        Includes both linear and quadratic drag terms.
        
        Args:
            velocity: Body frame velocity [u, v, w, p, q, r]
            
        Returns:
            6x6 damping matrix
        """
        cfg = self.config
        u, v, w, p, q, r = velocity
        
        # Linear + quadratic damping
        D = np.diag([
            -(cfg.X_u + cfg.X_uu * abs(u)),
            -(cfg.Y_v + cfg.Y_vv * abs(v)),
            -(cfg.Z_w + cfg.Z_ww * abs(w)),
            -(cfg.K_p + cfg.K_pp * abs(p)),
            -(cfg.M_q + cfg.M_qq * abs(q)),
            -(cfg.N_r + cfg.N_rr * abs(r)),
        ])
        
        # Cross-coupling terms
        D[1, 0] = cfg.Y_uv * abs(u)  # Y from u*v
        D[2, 0] = cfg.Z_uw * abs(u)  # Z from u*w
        D[4, 0] = cfg.M_uw * abs(u)  # M from u*w
        D[5, 0] = cfg.N_uv * abs(u)  # N from u*v
        
        return D
    
    def compute_coriolis_matrix(self, velocity: np.ndarray) -> np.ndarray:
        """
        Compute Coriolis and centripetal matrix.
        
        Args:
            velocity: Body frame velocity [u, v, w, p, q, r]
            
        Returns:
            6x6 Coriolis matrix
        """
        cfg = self.config
        u, v, w, p, q, r = velocity
        
        # Mass terms
        m = cfg.mass
        m_u = cfg.mass - cfg.X_udot
        m_v = cfg.mass - cfg.Y_vdot
        m_w = cfg.mass - cfg.Z_wdot
        
        # Inertia terms
        I_x = cfg.Ix - cfg.K_pdot
        I_y = cfg.Iy - cfg.M_qdot
        I_z = cfg.Iz - cfg.N_rdot
        
        # Coriolis matrix (simplified version)
        C = np.zeros((6, 6))
        
        # Linear velocity coupling
        C[0, 1] = -m_v * v
        C[0, 2] = -m_w * w
        C[1, 0] = m_u * u
        C[2, 0] = m_u * u
        
        # Angular velocity coupling
        C[3, 4] = -I_y * q
        C[3, 5] = -I_z * r
        C[4, 3] = I_x * p
        C[4, 5] = -I_z * r
        C[5, 3] = I_x * p
        C[5, 4] = I_y * q
        
        return C
    
    def compute_restoring_forces(self, attitude: np.ndarray) -> np.ndarray:
        """
        Compute gravitational and buoyancy restoring forces.
        
        Args:
            attitude: Euler angles [roll, pitch, yaw]
            
        Returns:
            6D restoring force/moment vector
        """
        cfg = self.config
        roll, pitch, yaw = attitude
        
        W = cfg.weight
        B = cfg.buoyancy
        
        # Gravitational and buoyancy forces in body frame
        g = np.array([
            (W - B) * np.sin(pitch),
            -(W - B) * np.cos(pitch) * np.sin(roll),
            -(W - B) * np.cos(pitch) * np.cos(roll),
            0,  # Assuming centers of gravity and buoyancy are aligned
            0,
            0,
        ])
        
        return g
    
    def compute_acceleration(
        self,
        velocity: np.ndarray,
        attitude: np.ndarray,
        forces_moments: np.ndarray
    ) -> np.ndarray:
        """
        Compute acceleration given current state and applied forces.
        
        This is the core dynamics equation:
        M * nu_dot = tau - D(nu)*nu - C(nu)*nu - g(eta)
        
        Args:
            velocity: Body frame velocity [u, v, w, p, q, r]
            attitude: Euler angles [roll, pitch, yaw]
            forces_moments: Applied forces/moments [X, Y, Z, K, M, N]
            
        Returns:
            Body frame acceleration [u_dot, v_dot, w_dot, p_dot, q_dot, r_dot]
        """
        # Compute matrices
        D = self.compute_damping_matrix(velocity)
        C = self.compute_coriolis_matrix(velocity)
        g = self.compute_restoring_forces(attitude)
        
        # Equations of motion: M * nu_dot = tau - D*nu - C*nu - g
        nu_dot = self._M_inv @ (
            forces_moments
            - D @ velocity
            - C @ velocity
            - g
        )
        
        return nu_dot
    
    def state_derivative(
        self,
        state: np.ndarray,
        forces_moments: np.ndarray
    ) -> np.ndarray:
        """
        Compute state derivative for integration.
        
        State: [position (3), attitude (3), velocity (3), angular_velocity (3)]
        
        Args:
            state: 12D state vector
            forces_moments: Applied forces/moments
            
        Returns:
            12D state derivative
        """
        # Extract state components
        position = state[0:3]
        attitude = state[3:6]
        velocity = state[6:9]
        angular_velocity = state[9:12]
        
        # Full 6D velocity
        nu = np.hstack([velocity, angular_velocity])
        
        # Compute acceleration
        nu_dot = self.compute_acceleration(nu, attitude, forces_moments)
        
        # Position rate (transform body velocity to world frame)
        position_dot = AUVKinematics.body_to_world_velocity(
            velocity, attitude[0], attitude[1], attitude[2]
        )
        
        # Attitude rate
        attitude_dot = AUVKinematics.angular_velocity_to_euler_rates(
            angular_velocity, attitude[0], attitude[1]
        )
        
        # Assemble state derivative
        state_dot = np.hstack([
            position_dot,
            attitude_dot,
            nu_dot[0:3],  # Linear acceleration
            nu_dot[3:6],  # Angular acceleration
        ])
        
        return state_dot
    
    @property
    def mass_matrix(self) -> np.ndarray:
        """Get mass matrix."""
        return self._M
    
    @property
    def mass_matrix_inv(self) -> np.ndarray:
        """Get inverse mass matrix."""
        return self._M_inv

