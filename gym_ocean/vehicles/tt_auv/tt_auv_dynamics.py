from typing import Optional, Sequence
import numpy as np

from .tt_auv_config import TTAUVConfig


class TTAUVDynamics:
    """6-DOF dynamics based on the TT_OA model."""

    def __init__(self, config: TTAUVConfig):
        self.config = config

    def compute_nu_dot(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        delta: np.ndarray,
        thrust: float,
        current_velocity: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute velocity derivative (nu_dot).

        Args:
            eta: 6D pose [x, y, z, phi, theta, psi]
            nu: 6D velocity [u, v, w, p, q, r]
            delta: Control surface vector [delta_r, 0, delta_s]
            thrust: Surge thrust force
            current_velocity: Ocean current in body frame; hydrodynamics use relative speed
        """
        eta = np.asarray(eta, dtype=float)
        nu = np.asarray(nu, dtype=float)
        delta = np.asarray(delta, dtype=float)

        nu_c = np.zeros(6)
        if current_velocity is not None:
            nu_c[:len(current_velocity)] = current_velocity[:6]

        # Hydrodynamics use relative velocity; pose changes use body velocity
        nu_rel = nu - nu_c
        u, v, w, p, q, r = nu_rel
        phi, theta, _ = eta[3:6]
        delta_r = float(delta[0])
        delta_s = float(delta[2])

        cfg = self.config
        params = {
            'rho': cfg.rho,
            'length': cfg.length,
            'mass': cfg.mass,
            'Ix': cfg.Ix,
            'Iy': cfg.Iy,
            'Iz': cfg.Iz,
            'x_u_': cfg.x_u_,
            'y_r_': cfg.y_r_,
            'y_v_': cfg.y_v_,
            'y_r': cfg.y_r,
            'y_v_lin': cfg.y_v,
            'y_delta_r': cfg.y_delta_r,
            'z_q_': cfg.z_q_,
            'z_w_': cfg.z_w_,
            'z_q': cfg.z_q,
            'z_w_lin': cfg.z_w,
            'z_delta_s': cfg.z_delta_s,
            'k_vq': cfg.k_vq,
            'k_wr': cfg.k_wr,
            'm_q_': cfg.m_q_,
            'm_w_': cfg.m_w_,
            'm_q': cfg.m_q,
            'm_w_lin': cfg.m_w,
            'm_delta_s': cfg.m_delta_s,
            'n_r_': cfg.n_r_,
            'n_v_': cfg.n_v_,
            'n_r': cfg.n_r,
            'n_v_lin': cfg.n_v,
            'n_delta_r': cfg.n_delta_r,
            'x_uu': cfg.x_uu,
        }

        rho = params['rho']
        L = params['length']
        m = params['mass']
        Ix = params['Ix']
        Iy = params['Iy']
        Iz = params['Iz']

        M = np.array([
            [m - 0.5 * rho * (L ** 3) * params['x_u_'], 0, 0, 0, 0, 0],
            [0, m - 0.5 * rho * (L ** 3) * params['y_v_'], 0, 0, 0,
             -0.5 * rho * (L ** 4) * params['y_r_']],
            [0, 0, m - 0.5 * rho * (L ** 3) * params['z_w_'], 0,
             -0.5 * rho * (L ** 4) * params['z_q_'], 0],
            [0, 0, 0, Ix, 0, 0],
            [0, 0, -0.5 * rho * (L ** 4) * params['m_w_'], 0,
             Iy - 0.5 * rho * (L ** 5) * params['m_q_'], 0],
            [0, -0.5 * rho * (L ** 4) * params['n_v_'], 0, 0, 0,
             Iz - 0.5 * rho * (L ** 5) * params['n_r_']],
        ])

        C = np.array([
            [0.5 * rho * (L ** 2) * params['x_uu'] * abs(u), 0, 0, 0, m * w, -m * v],
            [0.5 * rho * (L ** 3) * params['y_r'] * r + 0.5 * rho * (L ** 3) * params['y_v_lin'] * v,
             0, 0, -m * w, 0, m * u],
            [0.5 * rho * (L ** 3) * params['z_q'] * q + 0.5 * rho * (L ** 3) * params['z_w_lin'] * w,
             0, 0, m * v, -m * u, 0],
            [0, 0.5 * rho * (L ** 4) * params['k_vq'] * q,
             0.5 * rho * (L ** 4) * params['k_wr'] * r, 0, Iz * r, -Iy * q],
            [0.5 * rho * (L ** 4) * params['m_q'] * q + 0.5 * rho * (L ** 3) * params['m_w_lin'] * w,
             0, 0, -Iz * r, 0, Ix * p],
            [0.5 * rho * (L ** 4) * params['n_r'] * r + 0.5 * rho * (L ** 4) * params['n_v_lin'] * v,
             0, 0, Iy * q, -Ix * p, 0],
        ])

        G = np.array([
            [0.0],
            [0.0],
            [0.0],
            [-m * cfg.g * (cfg.zg - cfg.zb) * np.cos(theta) * np.sin(phi)],
            [-m * cfg.g * (cfg.zg - cfg.zb) * np.sin(theta)],
            [0.0],
        ])

        rudder = np.array([
            [0.0],
            [0.5 * rho * (L ** 2) * params['y_delta_r'] * (u ** 2) * delta_r],
            [0.5 * rho * (L ** 2) * params['z_delta_s'] * (u ** 2) * delta_s],
            [0.0],
            [0.5 * rho * (L ** 3) * params['m_delta_s'] * (u ** 2) * delta_s],
            [0.5 * rho * (L ** 3) * params['n_delta_r'] * (u ** 2) * delta_r],
        ])

        tau = np.zeros((6, 1))
        tau[0, 0] = thrust

        rhs = C @ nu_rel.reshape(6, 1) + rudder + tau + G
        nu_dot = np.linalg.solve(M, rhs)
        return nu_dot.flatten()

    def compute_eta_dot(self, eta: np.ndarray, nu: np.ndarray) -> np.ndarray:
        """Compute eta_dot using the same transform as TT_OA."""
        eta = np.asarray(eta, dtype=float)
        nu = np.asarray(nu, dtype=float)

        phi, theta, psi = eta[3:6]
        cos_theta = np.cos(theta)
        cos_theta = np.clip(cos_theta, 1e-6, None)

        inv_T = np.array([
            [np.cos(psi) * np.cos(theta),
             np.cos(psi) * np.sin(theta) * np.sin(phi) - np.sin(psi) * np.cos(phi),
             np.cos(psi) * np.sin(theta) * np.cos(phi) + np.sin(psi) * np.sin(phi),
             0, 0, 0],
            [np.sin(psi) * np.cos(theta),
             np.sin(psi) * np.sin(theta) * np.sin(phi) + np.cos(psi) * np.cos(phi),
             np.sin(psi) * np.sin(theta) * np.cos(phi) - np.cos(psi) * np.sin(phi),
             0, 0, 0],
            [-np.sin(theta),
             np.cos(theta) * np.sin(phi),
             np.cos(phi) / cos_theta,
             0, 0, 0],
            [0, 0, 0, 1, np.sin(phi) * np.tan(theta), np.cos(phi) * np.tan(theta)],
            [0, 0, 0, 0, np.cos(phi), -np.sin(phi)],
            [0, 0, 0, 0, np.sin(phi) / cos_theta, np.cos(phi) / cos_theta],
        ])

        return inv_T @ nu.reshape(6, 1)
