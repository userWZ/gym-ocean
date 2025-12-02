"""
NTNU AUV 6-DOF Dynamics.

Implements the dynamics model from gym_auv (NTNU's 3D AUV model).
This is a simpler model compared to Remus100, optimized for RL training.

Physical model:
    M * ν̇ = B(ν) * u - D(ν) * ν - C(ν) * ν - G(η)

Where:
    M: Mass matrix (rigid body + added mass)
    B: Input matrix (velocity-dependent for control surfaces)
    D: Damping matrix (linear + quadratic + lift)
    C: Coriolis-centripetal matrix
    G: Restoring forces (gravity + buoyancy)

Reference: gym_auv/utils/state_space_3d.py
"""

import numpy as np
from numpy.linalg import inv
from math import cos, sin, sqrt
from typing import Tuple

from .ntnu_config import NTNUConfig


def S_skew(a: np.ndarray) -> np.ndarray:
    """
    Skew-symmetric matrix S(a) such that a × b = S(a)b.

    S(a) = [  0  -a3   a2 ]
           [ a3    0  -a1 ]
           [-a2   a1    0 ]
    """
    return np.array([
        [0, -a[2], a[1]],
        [a[2], 0, -a[0]],
        [-a[1], a[0], 0]
    ])


def move_to_CO(M_CG: np.ndarray, r_G: np.ndarray) -> np.ndarray:
    """
    Transform mass matrix from CG to CO (center of origin).

    H = [I  -S(r)]
        [0   I  ]

    M_CO = H^T * M_CG * H
    """
    I3 = np.eye(3)
    zero3 = np.zeros((3, 3))

    H = np.vstack([
        np.hstack([I3, -S_skew(r_G)]),
        np.hstack([zero3, I3])
    ])

    return H.T @ M_CG @ H


def J(eta: np.ndarray) -> np.ndarray:
    """
    6D rotation matrix J(η) from body to NED frame.

    J = [R(η)   0  ]
        [ 0    T(η)]
    """
    phi = eta[3]    # roll
    theta = eta[4]  # pitch
    psi = eta[5]    # yaw

    cphi = cos(phi)
    sphi = sin(phi)
    cth = cos(theta)
    sth = sin(theta)
    cpsi = cos(psi)
    spsi = sin(psi)

    # Rotation matrix R (ZYX Euler angles)
    R = np.array([
        [cpsi*cth, cpsi*sth*sphi - spsi*cphi, cpsi*sth*cphi + spsi*sphi],
        [spsi*cth, spsi*sth*sphi + cpsi*cphi, spsi*sth*cphi - cpsi*sphi],
        [-sth, cth*sphi, cth*cphi]
    ])

    # Transformation matrix T (angular velocity to Euler rates)
    if abs(cth) > 1e-6:
        T = np.array([
            [1, sphi*sth/cth, cphi*sth/cth],
            [0, cphi, -sphi],
            [0, sphi/cth, cphi/cth]
        ])
    else:
        T = np.eye(3)

    J_mat = np.zeros((6, 6))
    J_mat[0:3, 0:3] = R
    J_mat[3:6, 3:6] = T

    return J_mat


def ssa(angle: float) -> float:
    """Smallest signed angle (wrap to [-π, π])."""
    return ((angle + np.pi) % (2 * np.pi)) - np.pi


class NTNUDynamics:
    """
    6-DOF dynamics model for NTNU AUV (from gym_auv).

    This class implements the dynamics equations from gym_auv/utils/state_space_3d.py
    with explicit damping coefficients and velocity-dependent input matrix.
    """

    def __init__(self, config: NTNUConfig):
        """
        Initialize dynamics model.

        Args:
            config: NTNU configuration
        """
        self.config = config
        self._current_input = np.zeros(3)  # Initialize control input
        self._compute_matrices()

    def _compute_matrices(self) -> None:
        """Compute mass matrices and other constant matrices."""
        cfg = self.config
        m = cfg.mass
        r_G = cfg.r_G

        # Inertia tensor at CG
        I3 = np.eye(3)
        Ig = np.diag([cfg.I_x, cfg.I_y, cfg.I_z])

        # Rigid body mass matrix at CG
        M_RB_CG = np.vstack([
            np.hstack([m * I3, np.zeros((3, 3))]),
            np.hstack([np.zeros((3, 3)), Ig])
        ])

        # Transform to CO
        self.M_RB = move_to_CO(M_RB_CG, r_G)

        # Added mass matrix
        am = cfg.added_mass_coefficients
        self.M_A = -np.diag([
            am['X_udot'], am['Y_vdot'], am['Z_wdot'],
            am['K_pdot'], am['M_qdot'], am['N_rdot']
        ])

        # Total mass matrix
        self.M = self.M_RB + self.M_A
        self.M_inv = inv(self.M)

        # Store config reference for later use
        self._m = m
        self._r_G = r_G
        self._Ig = Ig

        # Cache added mass values for Coriolis computation
        self._X_udot = am['X_udot']
        self._Y_vdot = am['Y_vdot']
        self._Z_wdot = am['Z_wdot']
        self._K_pdot = am['K_pdot']
        self._M_qdot = am['M_qdot']
        self._N_rdot = am['N_rdot']

        # Cache lift coefficients
        self._lift = cfg.lift_coefficients

    def compute_C_RB(self, nu: np.ndarray) -> np.ndarray:
        """
        Compute rigid body Coriolis matrix.

        Args:
            nu: 6D velocity [u, v, w, p, q, r]

        Returns:
            6x6 Coriolis matrix
        """
        nu_2 = nu[3:6]  # angular velocity
        m = self._m
        r_G = self._r_G
        Ig = self._Ig

        Ib = Ig - m * S_skew(r_G) @ S_skew(r_G)

        C_RB = np.vstack([
            np.hstack([m * S_skew(nu_2), -m * S_skew(nu_2) @ S_skew(r_G)]),
            np.hstack([m * S_skew(r_G) @ S_skew(nu_2), -S_skew(Ib @ nu_2)])
        ])

        return C_RB

    def compute_C_A(self, nu: np.ndarray) -> np.ndarray:
        """
        Compute added mass Coriolis matrix.

        Args:
            nu: 6D velocity [u, v, w, p, q, r]

        Returns:
            6x6 added mass Coriolis matrix
        """
        u, v, w, p, q, r = nu

        C_11 = np.zeros((3, 3))
        C_12 = np.array([
            [0, -self._Z_wdot*w, self._Y_vdot*v],
            [self._Z_wdot*w, 0, -self._X_udot*u],
            [-self._Y_vdot*v, self._X_udot*u, 0]
        ])
        C_21 = C_12.copy()
        C_22 = np.array([
            [0, -self._N_rdot*r, self._M_qdot*q],
            [self._N_rdot*r, 0, -self._K_pdot*p],
            [-self._M_qdot*q, self._K_pdot*p, 0]
        ])

        C_A = np.vstack([
            np.hstack([C_11, C_12]),
            np.hstack([C_21, C_22])
        ])

        return C_A

    def compute_coriolis_matrix(self, nu: np.ndarray) -> np.ndarray:
        """
        Compute total Coriolis-centripetal matrix C(ν).

        Args:
            nu: 6D velocity [u, v, w, p, q, r]

        Returns:
            6x6 Coriolis matrix
        """
        return self.compute_C_RB(nu) + self.compute_C_A(nu)

    def compute_damping_matrix(self, nu: np.ndarray) -> np.ndarray:
        """
        Compute damping matrix D(ν).

        Includes linear damping, quadratic damping, and lift effects.

        Args:
            nu: 6D velocity [u, v, w, p, q, r]

        Returns:
            6x6 damping matrix
        """
        cfg = self.config
        lift = self._lift

        u = abs(nu[0])
        v = abs(nu[1])
        w = abs(nu[2])
        p = abs(nu[3])
        q = abs(nu[4])
        r = abs(nu[5])

        # Linear damping
        D_lin = -np.array([
            [cfg.X_u, 0, 0, 0, 0, 0],
            [0, cfg.Y_v, 0, 0, 0, cfg.Y_r],
            [0, 0, cfg.Z_w, 0, cfg.Z_q, 0],
            [0, 0, 0, cfg.K_p, 0, 0],
            [0, 0, cfg.M_w, 0, cfg.M_q, 0],
            [0, cfg.N_v, 0, 0, 0, cfg.N_r]
        ])

        # Nonlinear (quadratic) damping
        D_quad = -np.array([
            [cfg.X_uu*u, 0, 0, 0, 0, 0],
            [0, cfg.Y_vv*v, 0, 0, 0, cfg.Y_rr*r],
            [0, 0, cfg.Z_ww*w, 0, cfg.Z_qq*q, 0],
            [0, 0, 0, cfg.K_pp*p, 0, 0],
            [0, 0, cfg.M_ww*w, 0, cfg.M_qq*q, 0],
            [0, cfg.N_vv*v, 0, 0, 0, cfg.N_rr*r]
        ])

        # Lift forces (velocity dependent)
        L = -np.array([
            [0, 0, 0, 0, 0, 0],
            [0, lift['Y_uvb']+lift['Y_uvf'], 0, 0, 0, lift['Y_urf']],
            [0, 0, lift['Z_uwb']+lift['Z_uwf'], 0, lift['Z_uqf'], 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, lift['M_uwb']+lift['M_uwf'], 0, lift['M_uqf'], 0],
            [0, lift['N_uvb']+lift['N_uvf'], 0, 0, 0, lift['N_urf']]
        ])

        return D_lin + D_quad + L * abs(nu[0])

    def compute_input_matrix(self, nu: np.ndarray) -> np.ndarray:
        """
        Compute input matrix B(ν).

        The control effectiveness depends on velocity squared.

        Args:
            nu: 6D velocity [u, v, w, p, q, r]

        Returns:
            6x3 input matrix
        """
        lift = self._lift
        u = nu[0]

        B = np.array([
            [1, 0, 0],
            [0, lift['Y_uudr'] * u**2, 0],
            [0, 0, lift['Z_uuds'] * u**2],
            [0, 0, 0],
            [0, 0, lift['M_uuds'] * u**2],
            [0, lift['N_uudr'] * u**2, 0]
        ])

        return B

    def compute_restoring_forces(self, eta: np.ndarray) -> np.ndarray:
        """
        Compute restoring force vector G(η).

        Args:
            eta: 6D position/attitude [x, y, z, φ, θ, ψ]

        Returns:
            6D restoring force/moment vector
        """
        cfg = self.config
        phi = eta[3]
        theta = eta[4]

        W = cfg.W
        B = cfg.B
        z_G = cfg.z_G

        G = np.array([
            (W - B) * sin(theta),
            -(W - B) * cos(theta) * sin(phi),
            -(W - B) * cos(theta) * cos(phi),
            z_G * W * cos(theta) * sin(phi),
            z_G * W * sin(theta),
            0
        ])

        return G

    def state_dot(self, state: np.ndarray, nu_c: np.ndarray) -> np.ndarray:
        """
        Compute state derivative (RHS of ODE).

        This is the main dynamics equation used by the integrator.

        Args:
            state: 12D state [η, ν]
            nu_c: 6D current velocity in body frame

        Returns:
            12D state derivative [η̇, ν̇]
        """
        eta = state[:6]
        nu_r = state[6:]  # relative velocity (nu - nu_c already applied)

        # Kinematics
        eta_dot = J(eta) @ (nu_r + nu_c)

        # Dynamics (using stored input from last step)
        C = self.compute_coriolis_matrix(nu_r)
        D = self.compute_damping_matrix(nu_r)
        G = self.compute_restoring_forces(eta)
        B = self.compute_input_matrix(nu_r)

        nu_r_dot = self.M_inv @ (
            B @ self._current_input
            - D @ nu_r
            - C @ nu_r
            - G
        )

        return np.hstack([eta_dot, nu_r_dot])

    def dynamics(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        u: np.ndarray,
        nu_c: np.ndarray = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute state derivatives: η̇ and ν̇.

        Args:
            eta: 6D position/attitude [x, y, z, φ, θ, ψ]
            nu: 6D velocity [u, v, w, p, q, r]
            u: 3D control input [thrust, rudder_angle, elevator_angle]
            nu_c: 6D current velocity (optional)

        Returns:
            Tuple of (eta_dot, nu_dot)
        """
        if nu_c is None:
            nu_c = np.zeros(6)

        # Relative velocity
        nu_r = nu - nu_c

        # Store input for state_dot function
        self._current_input = u

        # Compute matrices
        C = self.compute_coriolis_matrix(nu_r)
        D = self.compute_damping_matrix(nu_r)
        G = self.compute_restoring_forces(eta)
        B = self.compute_input_matrix(nu_r)

        # Dynamics: M * nu_dot = B*u - D*nu - C*nu - G
        nu_dot = self.M_inv @ (B @ u - D @ nu_r - C @ nu_r - G)

        # Kinematics: eta_dot = J * nu
        eta_dot = J(eta) @ nu

        return eta_dot, nu_dot

    @property
    def mass_matrix(self) -> np.ndarray:
        """Get total mass matrix."""
        return self.M

    def set_input(self, u: np.ndarray) -> None:
        """
        Set current control input.
        
        Args:
            u: Control input [thrust, rudder_angle, elevator_angle]
        """
        self._current_input = np.asarray(u)

    @property
    def mass_matrix(self) -> np.ndarray:
        """Get total mass matrix."""
        return self.M

    @property
    def mass_matrix_inv(self) -> np.ndarray:
        """Get inverse mass matrix."""
        return self.M_inv
