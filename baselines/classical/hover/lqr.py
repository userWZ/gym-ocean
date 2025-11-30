"""
LQR (Linear Quadratic Regulator) Controller for Hover task.

Uses linearized dynamics around hover point and computes optimal
feedback gains using the discrete-time algebraic Riccati equation.

Control strategy:
1. Linearize 6-DOF dynamics around hover equilibrium
2. Compute LQR gain matrix K
3. Apply u = -K * (x - x_target)
"""

import numpy as np
from scipy import linalg
from typing import Dict, Any, Optional, Tuple


class LQRController:
    """
    LQR Controller for Hover (station-keeping) task.

    Uses a simplified linearized model:
        State: [x, y, z, vx, vy, vz, roll, pitch, yaw, p, q, r]
        Control: [thrust, rudder, elevator] mapped to forces/moments

    For simplicity, we use a reduced-order model focusing on:
        - Position (x, y, z)
        - Velocity (vx, vy, vz)
        - Yaw angle and rate
    """

    def __init__(
        self,
        # LQR weights
        Q_position: float = 10.0,
        Q_velocity: float = 1.0,
        Q_yaw: float = 5.0,
        Q_yaw_rate: float = 0.5,
        R_thrust: float = 1.0,
        R_rudder: float = 1.0,
        R_elevator: float = 1.0,
        # System parameters
        dt: float = 0.1,
        mass: float = 30.0,
        # Damping coefficients (simplified)
        drag_linear: float = 5.0,
        drag_angular: float = 2.0,
    ):
        """
        Initialize LQR controller.

        Args:
            Q_*: State cost weights
            R_*: Control cost weights
            dt: Time step
            mass: Vehicle mass
            drag_linear: Linear drag coefficient
            drag_angular: Angular drag coefficient
        """
        self.dt = dt
        self.mass = mass
        self.drag_linear = drag_linear
        self.drag_angular = drag_angular

        # Build Q and R matrices
        # State: [x, y, z, vx, vy, vz, yaw, yaw_rate]
        self.Q = np.diag([
            Q_position, Q_position, Q_position,  # x, y, z
            Q_velocity, Q_velocity, Q_velocity,  # vx, vy, vz
            Q_yaw, Q_yaw_rate                     # yaw, yaw_rate
        ])

        self.R = np.diag([R_thrust, R_rudder, R_elevator])

        # Compute LQR gains
        self.K = self._compute_lqr_gain()

        self.target_position: Optional[np.ndarray] = None
        self.target_yaw: float = 0.0

    def _build_system_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build linearized system matrices A and B.

        Using a simplified decoupled model that's guaranteed to be controllable:
        - Thrust controls forward motion (x when aligned)
        - Rudder controls yaw (and indirectly y through heading changes)
        - Elevator controls depth (z)

        State: [x, y, z, vx, vy, vz, yaw, yaw_rate]
        """
        m = self.mass
        d = self.drag_linear
        d_ang = self.drag_angular
        I_yaw = m * 0.5  # Simplified moment of inertia

        # Continuous-time A matrix (8x8)
        A_c = np.zeros((8, 8))
        # Position derivatives = velocity
        A_c[0, 3] = 1.0  # dx/dt = vx
        A_c[1, 4] = 1.0  # dy/dt = vy
        A_c[2, 5] = 1.0  # dz/dt = vz
        # Velocity derivatives (drag terms)
        A_c[3, 3] = -d / m  # dvx/dt ~ -drag * vx
        A_c[4, 4] = -d / m  # dvy/dt ~ -drag * vy
        A_c[5, 5] = -d / m  # dvz/dt ~ -drag * vz
        # Yaw dynamics
        A_c[6, 7] = 1.0  # dyaw/dt = yaw_rate
        A_c[7, 7] = -d_ang / I_yaw  # dyaw_rate/dt ~ -drag * yaw_rate

        # Continuous-time B matrix (8x3)
        # Control: [thrust, rudder, elevator]
        B_c = np.zeros((8, 3))
        thrust_scale = 100.0 / m  # max_thrust / mass
        moment_scale = 50.0 / I_yaw  # moment coefficient
        elevator_scale = 50.0 / m  # vertical force coefficient

        # Thrust affects both x and y (assuming vehicle can orient)
        B_c[3, 0] = thrust_scale  # thrust -> dvx/dt
        B_c[4, 0] = thrust_scale * 0.1  # Small coupling to ensure controllability
        B_c[5, 2] = elevator_scale  # elevator -> dvz/dt
        B_c[7, 1] = moment_scale  # rudder -> dyaw_rate/dt

        # Discretize using Euler method
        A_d = np.eye(8) + A_c * self.dt
        B_d = B_c * self.dt

        return A_d, B_d

    def _compute_lqr_gain(self) -> np.ndarray:
        """
        Compute LQR gain matrix using discrete-time Riccati equation.

        Returns:
            K: Feedback gain matrix (3x8)
        """
        A, B = self._build_system_matrices()

        try:
            # Solve discrete-time algebraic Riccati equation
            P = linalg.solve_discrete_are(A, B, self.Q, self.R)

            # Compute gain: K = (R + B'PB)^(-1) * B'PA
            K = np.linalg.inv(self.R + B.T @ P @ B) @ B.T @ P @ A

            return K

        except Exception as e:
            # Fallback to simple proportional gains
            print(f"LQR computation failed: {e}, using fallback gains")
            K = np.zeros((3, 8))
            K[0, 0] = 0.1  # x -> thrust
            K[0, 3] = 0.2  # vx -> thrust
            K[1, 6] = 0.5  # yaw -> rudder
            K[1, 7] = 0.2  # yaw_rate -> rudder
            K[2, 2] = 0.1  # z -> elevator
            K[2, 5] = 0.2  # vz -> elevator
            return K

    def reset(self):
        """Reset controller state."""
        self.target_position = None
        self.target_yaw = 0.0

    def set_target(self, target_position: np.ndarray, target_yaw: float = 0.0):
        """Set target hover position and yaw."""
        self.target_position = np.array(target_position)
        self.target_yaw = target_yaw

    def compute_action(self, env) -> np.ndarray:
        """
        Compute control action using LQR feedback.

        Args:
            env: AUVEnv instance

        Returns:
            action: [thrust, rudder, elevator]
        """
        # Get target from task if not set
        if self.target_position is None:
            task = env.primary_task
            if hasattr(task, 'target_position') and task.target_position is not None:
                self.target_position = task.target_position.copy()
            else:
                self.target_position = np.array([0.0, 0.0, 0.0])

        # Get current state
        vehicle = env.vehicle
        pos = vehicle.position
        vel = vehicle.relative_velocity[:3]
        yaw = vehicle.attitude[2]
        yaw_rate = vehicle.relative_velocity[5] if len(vehicle.relative_velocity) > 5 else 0.0

        # Transform velocity to world frame (simplified - ignore roll/pitch)
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        vx_world = vel[0] * cos_yaw - vel[1] * sin_yaw
        vy_world = vel[0] * sin_yaw + vel[1] * cos_yaw
        vz_world = vel[2]

        # Build state vector
        x = np.array([
            pos[0], pos[1], pos[2],
            vx_world, vy_world, vz_world,
            yaw, yaw_rate
        ])

        # Build target state (hover at target_position with zero velocity)
        x_target = np.array([
            self.target_position[0],
            self.target_position[1],
            self.target_position[2],
            0.0, 0.0, 0.0,  # zero velocity
            self.target_yaw, 0.0  # target yaw, zero yaw rate
        ])

        # State error
        x_error = x - x_target

        # Wrap yaw error to [-pi, pi]
        x_error[6] = np.arctan2(np.sin(x_error[6]), np.cos(x_error[6]))

        # Compute control: u = -K * x_error
        u = -self.K @ x_error

        # Map to action space
        # u[0] -> thrust [0, 1]
        # u[1] -> rudder [-1, 1]
        # u[2] -> elevator [-1, 1]

        thrust = 0.5 + np.clip(u[0], -0.5, 0.5)  # Center at 0.5
        thrust = np.clip(thrust, 0.0, 1.0)

        rudder = np.clip(u[1], -1.0, 1.0)
        elevator = np.clip(u[2], -1.0, 1.0)

        return np.array([thrust, rudder, elevator], dtype=np.float32)

    def get_action(self, env) -> np.ndarray:
        """Alias for compute_action."""
        return self.compute_action(env)

    @classmethod
    def get_default_config(cls) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'Q_position': 10.0,
            'Q_velocity': 1.0,
            'Q_yaw': 5.0,
            'Q_yaw_rate': 0.5,
            'R_thrust': 1.0,
            'R_rudder': 1.0,
            'R_elevator': 1.0,
            'dt': 0.1,
            'mass': 30.0,
            'drag_linear': 5.0,
            'drag_angular': 2.0,
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'LQRController':
        """Create controller from config dict."""
        default = cls.get_default_config()
        default.update(config)
        return cls(**default)
