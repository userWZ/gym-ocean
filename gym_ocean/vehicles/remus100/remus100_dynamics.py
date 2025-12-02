"""
Remus100 6-DOF Dynamics based on Fossen's model.

Implements the rigid body dynamics equations of motion for underwater vehicles
following Fossen (2021), Handbook of Marine Craft Hydrodynamics and Motion Control.

Physical model:
    M * ν̇ + C(ν) * ν + D(ν) * ν + g(η) = τ + τ_hydro

Where:
    M: Mass matrix (rigid body + added mass)
    C: Coriolis-centripetal matrix
    D: Damping matrix (linear + quadratic + crossflow)
    g: Restoring forces (gravity + buoyancy)
    τ: Control forces from actuators
    τ_hydro: Hydrodynamic forces (lift, drag)
"""

import numpy as np
import math
from typing import Tuple

from .remus100_config import Remus100Config


def Hmtrx(r: np.ndarray) -> np.ndarray:
    """
    Transformation matrix for translating between reference points.
    
    H = [I  -S(r)]
        [0   I  ]
    
    where S(r) is the skew-symmetric matrix.
    
    Reference: Fossen (2021), Eq. (3.44)
    """
    H = np.eye(6)
    H[0:3, 3:6] = -Smtrx(r)
    return H


def Smtrx(a: np.ndarray) -> np.ndarray:
    """
    Skew-symmetric matrix S(a) such that a × b = S(a)b.
    
    S(a) = [  0  -a3   a2 ]
           [ a3    0  -a1 ]
           [-a2   a1    0 ]
    
    Reference: Fossen (2021), Eq. (2.34)
    """
    return np.array([
        [0, -a[2], a[1]],
        [a[2], 0, -a[0]],
        [-a[1], a[0], 0]
    ])


def m2c(M: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """
    Coriolis-centripetal matrix from mass matrix and velocity.
    
    C(ν) = [  0₃ₓ₃      -S(M₁₁ν₁ + M₁₂ν₂) ]
           [ -S(M₁₁ν₁ + M₁₂ν₂)  -S(M₂₁ν₁ + M₂₂ν₂) ]
    
    Reference: Fossen (2021), Eq. (6.43)
    """
    M11 = M[0:3, 0:3]
    M12 = M[0:3, 3:6]
    M21 = M[3:6, 0:3]
    M22 = M[3:6, 3:6]
    
    nu1 = nu[0:3]
    nu2 = nu[3:6]
    
    C = np.zeros((6, 6))
    C[0:3, 3:6] = -Smtrx(M11 @ nu1 + M12 @ nu2)
    C[3:6, 0:3] = -Smtrx(M11 @ nu1 + M12 @ nu2)
    C[3:6, 3:6] = -Smtrx(M21 @ nu1 + M22 @ nu2)
    
    return C


def gvect(W: float, B: float, theta: float, phi: float,
          r_bg: np.ndarray, r_bb: np.ndarray) -> np.ndarray:
    """
    Restoring force vector due to gravity and buoyancy.

    g(η) = [ (W-B)sin(θ)                                                           ]
           [-(W-B)cos(θ)sin(φ)                                                      ]
           [-(W-B)cos(θ)cos(φ)                                                      ]
           [-(yg*W - yb*B)cos(θ)cos(φ) + (zg*W - zb*B)cos(θ)sin(φ)                 ]
           [ (zg*W - zb*B)sin(θ)       + (xg*W - xb*B)cos(θ)cos(φ)                 ]
           [-(xg*W - xb*B)cos(θ)sin(φ) - (yg*W - yb*B)sin(θ)                       ]

    Reference: Fossen (2021), Eq. (4.6) / gnc.py gvect function
    """
    sth = math.sin(theta)
    cth = math.cos(theta)
    sphi = math.sin(phi)
    cphi = math.cos(phi)

    g = np.array([
        (W - B) * sth,
        -(W - B) * cth * sphi,
        -(W - B) * cth * cphi,
        -(r_bg[1]*W - r_bb[1]*B) * cth * cphi + (r_bg[2]*W - r_bb[2]*B) * cth * sphi,
        (r_bg[2]*W - r_bb[2]*B) * sth + (r_bg[0]*W - r_bb[0]*B) * cth * cphi,
        -(r_bg[0]*W - r_bb[0]*B) * cth * sphi - (r_bg[1]*W - r_bb[1]*B) * sth
    ])

    return g


def crossFlowDrag(L: float, B_ship: float, T: float, nu_r: np.ndarray) -> np.ndarray:
    """
    Crossflow drag forces and moments (Hoerner's formula).
    
    Reference: Fossen (2021), Section 8.4.3
    """
    rho = 1026.0
    Cd_2D = 1.0  # 2D drag coefficient
    
    v_r = nu_r[1]
    w_r = nu_r[2]
    p = nu_r[3]
    q = nu_r[4]
    r = nu_r[5]
    
    tau_crossflow = np.zeros(6)
    
    # Simplified crossflow model for cylindrical AUV
    # Y ~ -0.5 * rho * Cd * diam * |v| * v
    # Z ~ -0.5 * rho * Cd * diam * |w| * w
    
    tau_crossflow[1] = -0.5 * rho * Cd_2D * B_ship * L * abs(v_r) * v_r
    tau_crossflow[2] = -0.5 * rho * Cd_2D * B_ship * L * abs(w_r) * w_r
    
    # Moments from crossflow (lever arm ~ L/2)
    tau_crossflow[4] = -0.5 * rho * Cd_2D * B_ship * L**2 / 2 * abs(w_r) * w_r
    tau_crossflow[5] = 0.5 * rho * Cd_2D * B_ship * L**2 / 2 * abs(v_r) * v_r
    
    return tau_crossflow


def forceLiftDrag(b: float, S: float, CD_0: float, alpha: float, U_r: float) -> np.ndarray:
    """
    Lift and drag forces for streamlined body.
    
    Reference: Fossen (2021), Section 8.4.4
    """
    rho = 1026.0
    
    # Lift coefficient (linear with angle of attack)
    CL = math.pi * alpha  # Simple linear model
    
    # Total drag (parasitic + induced)
    CD = CD_0 + (CL**2) / (math.pi * (b/S))
    
    # Dynamic pressure
    q_dyn = 0.5 * rho * U_r**2
    
    # Forces in stability axes
    F_drag = -q_dyn * S * CD
    F_lift = q_dyn * S * CL
    
    # Transform to body frame
    # X = F_drag * cos(alpha) - F_lift * sin(alpha)
    # Z = -F_drag * sin(alpha) - F_lift * cos(alpha)
    
    tau = np.zeros(6)
    tau[0] = F_drag * math.cos(alpha) - F_lift * math.sin(alpha)
    tau[2] = -F_drag * math.sin(alpha) - F_lift * math.cos(alpha)
    
    return tau


class Remus100Dynamics:
    """
    6-DOF dynamics model for Remus 100 AUV based on Fossen's implementation.
    
    This class implements the full nonlinear dynamics including:
    - Rigid body and added mass (via Lamb's theory)
    - Coriolis and centripetal forces
    - Linear, quadratic, and crossflow damping
    - Lift and drag forces
    - Restoring forces (gravity and buoyancy)
    """
    
    def __init__(self, config: Remus100Config):
        """
        Initialize dynamics model.
        
        Args:
            config: Remus100 configuration
        """
        self.config = config
        
        # Precompute Lamb factors FIRST (needed by mass matrix computation)
        self.lamb_factors = config.compute_lamb_factors()
        
        # Compute mass matrices (uses lamb_factors)
        self._compute_mass_matrices()
        
        # Compute natural frequencies (uses mass matrices)
        self._compute_natural_frequencies()
    
    def _compute_mass_matrices(self) -> None:
        """Compute rigid body and added mass matrices."""
        cfg = self.config
        
        # Rigid body mass matrix in CO
        m = cfg.mass
        Ix = cfg.Ix
        Iy = cfg.Iy
        Iz = cfg.Iz
        
        MRB_CG = np.diag([m, m, m, Ix, Iy, Iz])
        
        # Transform from CG to CO
        H_rg = Hmtrx(cfg.r_bg)
        self.MRB = H_rg.T @ MRB_CG @ H_rg
        
        # Added mass using Lamb's theory
        lamb = self.lamb_factors
        k1 = lamb['k1']
        k2 = lamb['k2']
        k_prime = lamb['k_prime']
        
        # Added mass in roll (empirical factor)
        MA_44 = cfg.r44 * Ix
        
        self.MA = np.diag([
            m * k1,      # Surge
            m * k2,      # Sway
            m * k2,      # Heave
            MA_44,       # Roll
            k_prime * Iy,  # Pitch
            k_prime * Iz   # Yaw
        ])
        
        # Total mass matrix
        self.M = self.MRB + self.MA
        self.Minv = np.linalg.inv(self.M)
    
    def _compute_natural_frequencies(self) -> None:
        """Compute natural frequencies in roll and pitch."""
        cfg = self.config
        
        # ω = sqrt(GZ / I)
        # where GZ = (W - B) * (zg - zb) for small angles
        
        GZ = cfg.W * (cfg.r_bg[2] - cfg.r_bb[2])
        
        self.w_roll = math.sqrt(abs(GZ) / self.M[3, 3]) if GZ != 0 else 0.0
        self.w_pitch = math.sqrt(abs(GZ) / self.M[4, 4]) if GZ != 0 else 0.0
    
    def compute_coriolis_matrix(self, nu: np.ndarray) -> np.ndarray:
        """
        Compute Coriolis-centripetal matrix C(ν).
        
        Args:
            nu: 6D velocity vector [u, v, w, p, q, r]
            
        Returns:
            6x6 Coriolis matrix
            
        Reference: Fossen (2021), Eq. (6.43)
        """
        CRB = m2c(self.MRB, nu)
        CA = m2c(self.MA, nu)
        
        # CA terms in roll, pitch, yaw can be unstable without quadratic damping
        # Set them to zero as in Fossen's code
        CA[4, 0] = 0
        CA[0, 4] = 0
        CA[4, 2] = 0
        CA[2, 4] = 0
        CA[5, 0] = 0
        CA[0, 5] = 0
        CA[5, 1] = 0
        CA[1, 5] = 0
        
        return CRB + CA
    
    def compute_damping_matrix(self, nu_r: np.ndarray) -> np.ndarray:
        """
        Compute damping matrix D(ν).
        
        Includes linear damping that vanishes at high speed where
        quadratic drag dominates.
        
        Args:
            nu_r: 6D relative velocity [u, v, w, p, q, r]
            
        Returns:
            6x6 damping matrix
            
        Reference: Fossen (2021), Section 8.4.2
        """
        cfg = self.config
        U_r = math.sqrt(nu_r[0]**2 + nu_r[1]**2 + nu_r[2]**2)
        
        # Linear damping coefficients (from time constants)
        D = np.diag([
            self.M[0, 0] / cfg.T_surge,
            self.M[1, 1] / cfg.T_sway,
            self.M[2, 2] / cfg.T_heave,
            self.M[3, 3] * 2 * cfg.zeta_roll * self.w_roll,
            self.M[4, 4] * 2 * cfg.zeta_pitch * self.w_pitch,
            self.M[5, 5] / cfg.T_yaw
        ])
        
        # Linear damping vanishes at high speed (exp decay)
        D[0, 0] *= math.exp(-3 * U_r)
        D[1, 1] *= math.exp(-3 * U_r)
        
        return D
    
    def compute_restoring_forces(self, eta: np.ndarray) -> np.ndarray:
        """
        Compute restoring force vector g(η).
        
        Args:
            eta: 6D position/attitude [x, y, z, φ, θ, ψ]
            
        Returns:
            6D restoring force/moment vector
            
        Reference: Fossen (2021), Eq. (6.45)
        """
        cfg = self.config
        phi = eta[3]
        theta = eta[4]
        
        return gvect(cfg.W, cfg.B, theta, phi, cfg.r_bg, cfg.r_bb)
    
    def compute_hydrodynamic_forces(self, nu_r: np.ndarray) -> np.ndarray:
        """
        Compute hydrodynamic forces (lift, drag, crossflow).
        
        Args:
            nu_r: 6D relative velocity [u, v, w, p, q, r]
            
        Returns:
            6D force/moment vector
        """
        cfg = self.config
        
        # Relative speed
        U_r = math.sqrt(nu_r[0]**2 + nu_r[1]**2 + nu_r[2]**2)
        
        if U_r < 0.01:
            return np.zeros(6)
        
        # Angle of attack
        alpha = math.atan2(nu_r[2], nu_r[0])
        
        # Lift and drag forces
        tau_liftdrag = forceLiftDrag(cfg.diameter, cfg.S, cfg.CD_0, alpha, U_r)
        
        # Crossflow drag
        tau_crossflow = crossFlowDrag(cfg.length, cfg.diameter, cfg.diameter, nu_r)
        
        return tau_liftdrag + tau_crossflow
    
    def dynamics(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        tau: np.ndarray,
        nu_c: np.ndarray = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute state derivatives: η̇ and ν̇.
        
        This is the core dynamics equation:
            M * ν̇ = τ - C(ν)*ν - D(ν_r)*ν_r - g(η) + τ_hydro(ν_r)
        
        Args:
            eta: 6D position/attitude [x, y, z, φ, θ, ψ]
            nu: 6D velocity [u, v, w, p, q, r]
            tau: 6D control forces/moments
            nu_c: 6D current velocity (optional)
            
        Returns:
            Tuple of (eta_dot, nu_dot)
        """
        # Compute relative velocity
        if nu_c is not None:
            nu_r = nu - nu_c
            # Derivative of current velocity in body frame
            # Dnu_c = [r*v_c, -r*u_c, 0, 0, 0, 0] for horizontal current
            Dnu_c = np.array([
                nu[5] * nu_c[1],
                -nu[5] * nu_c[0],
                0, 0, 0, 0
            ])
        else:
            nu_r = nu
            Dnu_c = np.zeros(6)
        
        # Compute matrices and forces
        C = self.compute_coriolis_matrix(nu_r)
        D = self.compute_damping_matrix(nu_r)
        g = self.compute_restoring_forces(eta)
        tau_hydro = self.compute_hydrodynamic_forces(nu_r)
        
        # Equation of motion
        tau_sum = tau + tau_hydro - C @ nu_r - D @ nu_r - g
        nu_dot = Dnu_c + self.Minv @ tau_sum
        
        # Kinematics
        J = self._rotation_matrix(eta[3:6])
        eta_dot = J @ nu
        
        return eta_dot, nu_dot
    
    def _rotation_matrix(self, attitude: np.ndarray) -> np.ndarray:
        """
        6D rotation matrix J(η) from body to NED frame.
        
        J = [R(η)   0  ]
            [ 0    T(η)]
        
        Reference: Fossen (2021), Eq. (2.22)
        """
        phi, theta, psi = attitude
        
        cphi = math.cos(phi)
        sphi = math.sin(phi)
        cth = math.cos(theta)
        sth = math.sin(theta)
        cpsi = math.cos(psi)
        spsi = math.sin(psi)
        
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
            # Singularity at theta = ±90°
            T = np.eye(3)
        
        J = np.zeros((6, 6))
        J[0:3, 0:3] = R
        J[3:6, 3:6] = T
        
        return J
    
    @property
    def mass_matrix(self) -> np.ndarray:
        """Get total mass matrix."""
        return self.M
    
    @property
    def mass_matrix_inv(self) -> np.ndarray:
        """Get inverse mass matrix."""
        return self.Minv

