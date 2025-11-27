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

    性能优化：预分配矩阵缓存，避免每次计算时重复分配内存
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

        # 预分配矩阵缓存 (避免每次计算时重新分配)
        self._D = np.zeros((6, 6), dtype=np.float64)
        self._C = np.zeros((6, 6), dtype=np.float64)
        self._g = np.zeros(6, dtype=np.float64)
        self._nu = np.zeros(6, dtype=np.float64)
        self._state_dot = np.zeros(12, dtype=np.float64)

        # 预计算常量 (这些值不会改变)
        cfg = config
        self._m_u = cfg.mass - cfg.X_udot
        self._m_v = cfg.mass - cfg.Y_vdot
        self._m_w = cfg.mass - cfg.Z_wdot
        self._I_x = cfg.Ix - cfg.K_pdot
        self._I_y = cfg.Iy - cfg.M_qdot
        self._I_z = cfg.Iz - cfg.N_rdot
        self._W_minus_B = cfg.weight - cfg.buoyancy
    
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
        Compute velocity-dependent damping matrix (in-place update).

        Includes both linear and quadratic drag terms.

        Args:
            velocity: Body frame velocity [u, v, w, p, q, r]

        Returns:
            6x6 damping matrix (reference to internal buffer)
        """
        cfg = self.config
        u, v, w, p, q, r = velocity

        # 重置矩阵 (只需清零，因为大部分元素是0)
        self._D.fill(0.0)

        # 对角线元素: Linear + quadratic damping
        self._D[0, 0] = -(cfg.X_u + cfg.X_uu * abs(u))
        self._D[1, 1] = -(cfg.Y_v + cfg.Y_vv * abs(v))
        self._D[2, 2] = -(cfg.Z_w + cfg.Z_ww * abs(w))
        self._D[3, 3] = -(cfg.K_p + cfg.K_pp * abs(p))
        self._D[4, 4] = -(cfg.M_q + cfg.M_qq * abs(q))
        self._D[5, 5] = -(cfg.N_r + cfg.N_rr * abs(r))

        # Cross-coupling terms
        abs_u = abs(u)
        self._D[1, 0] = cfg.Y_uv * abs_u  # Y from u*v
        self._D[2, 0] = cfg.Z_uw * abs_u  # Z from u*w
        self._D[4, 0] = cfg.M_uw * abs_u  # M from u*w
        self._D[5, 0] = cfg.N_uv * abs_u  # N from u*v

        return self._D

    def compute_coriolis_matrix(self, velocity: np.ndarray) -> np.ndarray:
        """
        Compute Coriolis and centripetal matrix (in-place update).

        Args:
            velocity: Body frame velocity [u, v, w, p, q, r]

        Returns:
            6x6 Coriolis matrix (reference to internal buffer)
        """
        u, v, w, p, q, r = velocity

        # 重置矩阵
        self._C.fill(0.0)

        # Linear velocity coupling (使用预计算的常量)
        self._C[0, 1] = -self._m_v * v
        self._C[0, 2] = -self._m_w * w
        self._C[1, 0] = self._m_u * u
        self._C[2, 0] = self._m_u * u

        # Angular velocity coupling
        self._C[3, 4] = -self._I_y * q
        self._C[3, 5] = -self._I_z * r
        self._C[4, 3] = self._I_x * p
        self._C[4, 5] = -self._I_z * r
        self._C[5, 3] = self._I_x * p
        self._C[5, 4] = self._I_y * q

        return self._C

    def compute_restoring_forces(self, attitude: np.ndarray) -> np.ndarray:
        """
        Compute gravitational and buoyancy restoring forces (in-place update).

        Args:
            attitude: Euler angles [roll, pitch, yaw]

        Returns:
            6D restoring force/moment vector (reference to internal buffer)
        """
        roll, pitch, yaw = attitude

        # 使用预计算的 W - B
        sin_pitch = np.sin(pitch)
        cos_pitch = np.cos(pitch)
        sin_roll = np.sin(roll)
        cos_roll = np.cos(roll)

        # Gravitational and buoyancy forces in body frame
        self._g[0] = self._W_minus_B * sin_pitch
        self._g[1] = -self._W_minus_B * cos_pitch * sin_roll
        self._g[2] = -self._W_minus_B * cos_pitch * cos_roll
        # g[3:6] = 0 (已在初始化时设置)

        return self._g
    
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

    def state_derivative_with_current(
        self,
        state: np.ndarray,
        forces_moments: np.ndarray,
        current_velocity: np.ndarray = None
    ) -> np.ndarray:
        """
        Compute state derivative with ocean current effects.

        The key insight is that hydrodynamic forces (drag, Coriolis) depend on
        the velocity of the AUV relative to the water, not absolute velocity.

        v_relative = v_auv - v_current

        State: [position (3), attitude (3), velocity (3), angular_velocity (3)]

        Args:
            state: 12D state vector
            forces_moments: Applied forces/moments from actuators
            current_velocity: Ocean current velocity in body frame [u_c, v_c, w_c, 0, 0, 0] (m/s)
                             If None, assumes still water

        Returns:
            12D state derivative
        """
        # Extract state components
        position = state[0:3]
        attitude = state[3:6]
        velocity = state[6:9]  # AUV velocity in body frame (absolute)
        angular_velocity = state[9:12]

        # Compute relative velocity (what the AUV "feels" hydrodynamically)
        if current_velocity is not None:
            current_vel_linear = current_velocity[:3]
            relative_velocity = velocity - current_vel_linear
        else:
            relative_velocity = velocity

        # Full 6D relative velocity for hydrodynamics
        # Angular velocity is not affected by current (no angular current component)
        nu_relative = np.hstack([relative_velocity, angular_velocity])

        # Compute acceleration using RELATIVE velocity for hydrodynamic terms
        # This is physically correct: drag and Coriolis forces depend on flow velocity
        nu_dot = self.compute_acceleration(nu_relative, attitude, forces_moments)

        # Position rate: use ABSOLUTE velocity transformed to world frame
        # The AUV moves through space at its absolute velocity
        position_dot = AUVKinematics.body_to_world_velocity(
            velocity, attitude[0], attitude[1], attitude[2]
        )

        # Attitude rate (using absolute angular velocity)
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

