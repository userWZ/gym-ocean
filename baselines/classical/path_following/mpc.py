"""
MPC (Model Predictive Control) for PathFollowing task.

Uses a simplified kinematic model with receding horizon optimization.
This implementation uses scipy.optimize for solving the MPC problem,
avoiding the need for cvxpy dependency.

Control strategy:
1. Predict future states using kinematic model
2. Optimize control sequence to minimize tracking error
3. Apply first control action, repeat
"""

import numpy as np
from scipy.optimize import minimize
from typing import Dict, Any, Optional, Tuple


class MPCController:
    """
    Model Predictive Controller for PathFollowing task.

    Uses a simplified 2D kinematic model for prediction:
        x_{k+1} = x_k + v * cos(psi) * dt
        y_{k+1} = y_k + v * sin(psi) * dt
        psi_{k+1} = psi_k + omega * dt

    The optimization minimizes:
        - Cross-track error
        - Heading error
        - Control effort
    """

    def __init__(
        self,
        horizon: int = 10,
        dt: float = 0.1,
        # Cost weights
        Q_cross_track: float = 10.0,
        Q_heading: float = 5.0,
        Q_speed: float = 1.0,
        R_thrust: float = 0.1,
        R_rudder: float = 0.1,
        R_elevator: float = 0.1,
        # Constraints
        max_speed: float = 2.0,
        cruise_speed: float = 1.5,
    ):
        """
        Initialize MPC controller.

        Args:
            horizon: Prediction horizon (number of steps)
            dt: Time step
            Q_*: State cost weights
            R_*: Control cost weights
            max_speed: Maximum vehicle speed
            cruise_speed: Desired cruise speed
        """
        self.horizon = horizon
        self.dt = dt

        # Cost weights
        self.Q_cross_track = Q_cross_track
        self.Q_heading = Q_heading
        self.Q_speed = Q_speed
        self.R_thrust = R_thrust
        self.R_rudder = R_rudder
        self.R_elevator = R_elevator

        self.max_speed = max_speed
        self.cruise_speed = cruise_speed

        # Previous solution for warm start
        self._prev_solution = None

    def reset(self):
        """Reset controller state."""
        self._prev_solution = None

    def _predict_trajectory(
        self,
        x0: np.ndarray,
        controls: np.ndarray,
    ) -> np.ndarray:
        """
        Predict trajectory using kinematic model.

        Args:
            x0: Initial state [x, y, z, psi, speed]
            controls: Control sequence [N, 3] (thrust, rudder, elevator)

        Returns:
            Predicted states [N+1, 5]
        """
        N = len(controls)
        states = np.zeros((N + 1, 5))
        states[0] = x0

        for k in range(N):
            x, y, z, psi, v = states[k]
            thrust, rudder, elevator = controls[k]

            # Simplified dynamics
            # Speed changes with thrust
            v_new = v + (thrust * 2.0 - 0.5) * self.dt  # thrust [0,1] -> acceleration
            v_new = np.clip(v_new, 0, self.max_speed)

            # Heading changes with rudder
            omega = rudder * 0.5  # rad/s
            psi_new = psi + omega * self.dt

            # Position update
            x_new = x + v_new * np.cos(psi_new) * self.dt
            y_new = y + v_new * np.sin(psi_new) * self.dt

            # Depth changes with elevator
            z_new = z + elevator * 0.5 * self.dt

            states[k + 1] = [x_new, y_new, z_new, psi_new, v_new]

        return states

    def _compute_cost(
        self,
        controls_flat: np.ndarray,
        x0: np.ndarray,
        path_follower,
        path,
        progress: float,
    ) -> float:
        """Compute MPC cost function."""
        controls = controls_flat.reshape(-1, 3)
        states = self._predict_trajectory(x0, controls)

        cost = 0.0

        for k in range(self.horizon):
            x, y, z, psi, v = states[k + 1]

            # Get path info at predicted progress
            pred_progress = progress + v * self.dt * (k + 1) / path.length
            pred_progress = min(pred_progress, 1.0)

            path_pos = path(pred_progress)
            chi_path, upsilon_path = path.get_direction_angles(pred_progress)

            # Cross-track error (simplified 2D)
            error_vec = np.array([x, y, z]) - path_pos
            cross_track = np.linalg.norm(error_vec[:2])

            # Heading error
            heading_error = psi - chi_path
            heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))

            # Speed error
            speed_error = v - self.cruise_speed

            # State costs
            cost += self.Q_cross_track * cross_track ** 2
            cost += self.Q_heading * heading_error ** 2
            cost += self.Q_speed * speed_error ** 2

            # Control costs
            thrust, rudder, elevator = controls[k]
            cost += self.R_thrust * thrust ** 2
            cost += self.R_rudder * rudder ** 2
            cost += self.R_elevator * elevator ** 2

        return cost

    def compute_action(self, env) -> np.ndarray:
        """
        Compute control action using MPC.

        Args:
            env: AUVEnv instance

        Returns:
            action: [thrust, rudder, elevator]
        """
        vehicle = env.vehicle
        pf = getattr(env, 'tracker', None) or getattr(env, 'path_follower', None)

        x0 = np.array([
            vehicle.position[0],
            vehicle.position[1],
            vehicle.position[2],
            vehicle.attitude[2],  # yaw
            np.linalg.norm(vehicle.relative_velocity[:2]),  # speed
        ])

        # Current progress
        progress = pf.progress / env.path.length if env.path else 0.0

        # Initial guess (warm start or default)
        if self._prev_solution is not None:
            # Shift previous solution
            u0 = np.zeros(self.horizon * 3)
            u0[:-3] = self._prev_solution[3:]
            u0[-3:] = self._prev_solution[-3:]
        else:
            # Default: cruise thrust, no steering
            u0 = np.zeros(self.horizon * 3)
            u0[::3] = 0.5  # thrust

        # Control bounds
        bounds = []
        for _ in range(self.horizon):
            bounds.extend([
                (0.0, 1.0),    # thrust
                (-1.0, 1.0),   # rudder
                (-1.0, 1.0),   # elevator
            ])

        # Solve optimization
        try:
            result = minimize(
                self._compute_cost,
                u0,
                args=(x0, pf, env.path, progress),
                method='SLSQP',
                bounds=bounds,
                options={'maxiter': 50, 'ftol': 1e-4}
            )

            if result.success:
                self._prev_solution = result.x
                controls = result.x.reshape(-1, 3)
                return controls[0].astype(np.float32)
            else:
                # Fallback to simple control
                return self._fallback_control(env)

        except Exception:
            return self._fallback_control(env)

    def _fallback_control(self, env) -> np.ndarray:
        """Simple fallback control when optimization fails."""
        pf = getattr(env, 'tracker', None) or getattr(env, 'path_follower', None)

        thrust = 0.5 + 0.3 * pf.speed_error
        thrust = np.clip(thrust, 0, 1)

        rudder = -0.5 * pf.heading_error
        rudder = np.clip(rudder, -1, 1)

        elevator = -0.5 * pf.pitch_error
        elevator = np.clip(elevator, -1, 1)

        return np.array([thrust, rudder, elevator], dtype=np.float32)

    def get_action(self, env) -> np.ndarray:
        """Alias for compute_action."""
        return self.compute_action(env)

    @classmethod
    def get_default_config(cls) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'horizon': 10,
            'dt': 0.1,
            'Q_cross_track': 10.0,
            'Q_heading': 5.0,
            'Q_speed': 1.0,
            'R_thrust': 0.1,
            'R_rudder': 0.1,
            'R_elevator': 0.1,
            'max_speed': 2.0,
            'cruise_speed': 1.5,
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'MPCController':
        """Create controller from config dict."""
        default = cls.get_default_config()
        default.update(config)
        return cls(**default)
