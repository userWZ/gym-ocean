"""
Baseline controller adapters for Residual RL.

Provides a unified interface for different classical controllers so
that ``ResidualRLWrapper`` can work with any of them transparently.

Supported adapters:
  - ``PIDBaselineController``  – PathFollowing (LOS + PID)
  - ``LOSPIDBaselineController`` – TerrainFollowing (LOS + PID + altitude)
  - ``HoverPIDBaselineController`` – Hover / Station-keeping (Position PID)
  - ``HoverLQRBaselineController`` – Hover / Station-keeping (LQR)
  - ``TrajectoryTrackingBaselineController`` – TrajectoryTracking (PD tracker)
  - ``DockingPIDBaselineController`` – Docking (approach + alignment PID)

Each adapter extracts the necessary state from the environment
and returns an action in the environment's native action format.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np


class BaselineController(ABC):
    """Unified interface for baseline controllers used in Residual RL."""

    @abstractmethod
    def compute_action(self, env) -> np.ndarray:
        """Compute the baseline action given the current environment state.

        Args:
            env: The unwrapped AUV environment instance (BaseAUVEnv subclass).

        Returns:
            Action array matching env.action_space shape and bounds.
        """

    @abstractmethod
    def reset(self) -> None:
        """Reset internal controller state (integrators, etc.)."""

    def get_info(self) -> Dict[str, Any]:
        """Return controller diagnostics for logging."""
        return {}


class PIDBaselineController(BaselineController):
    """Adapter for ``baselines/classical/path_following/pid.py::PIDController``.

    Works with PathFollowingEnv. The underlying PID controller uses the
    environment's ``path_follower`` to read heading/pitch/speed errors
    and outputs ``[thrust, rudder, elevator]``.

    In *auto* thrust mode the thrust channel is stripped, yielding
    ``[rudder, elevator]`` to match the 2-D action space.
    """

    def __init__(self, pid_gains: Optional[Dict[str, float]] = None):
        from baselines.classical.path_following.pid import (
            PIDController as _PIDController,
        )

        gains = _PIDController.get_default_config()
        if pid_gains:
            gains.update(pid_gains)
        self._ctrl = _PIDController(**gains)

    def compute_action(self, env) -> np.ndarray:
        action_3d = self._ctrl.compute_action(env)  # [thrust, rudder, elevator]
        if env.thrust_mode == 'auto':
            return action_3d[1:]  # [rudder, elevator]
        return action_3d

    def reset(self) -> None:
        self._ctrl.reset()

    def get_info(self) -> Dict[str, Any]:
        return {
            'heading_integral': self._ctrl.heading_pid.integral,
            'pitch_integral': self._ctrl.pitch_pid.integral,
        }


class LOSPIDBaselineController(BaselineController):
    """Adapter for ``baselines/classical/terrain_following/los_pid.py::LOSPIDController``.

    Works with TerrainFollowingEnv. Extracts vehicle state, clearance,
    and path information from the environment and delegates to the
    LOS + PID controller. Output order is normalised to match the
    environment's ``[rudder, elevator]`` convention (auto mode).
    """

    def __init__(self, controller_config: Optional[Dict[str, Any]] = None):
        from baselines.classical.terrain_following.los_pid import (
            LOSPIDController as _LOSPIDController,
            create_los_pid_controller,
        )

        self._ctrl: _LOSPIDController = create_los_pid_controller(
            controller_config
        )

    def compute_action(self, env) -> np.ndarray:
        vehicle = env.vehicle
        clearance = env._compute_clearance()

        tracker = getattr(env, 'tracker', None)
        if tracker is not None:
            progress = tracker.progress
        else:
            wp_idx = getattr(env, '_current_waypoint_idx', 0)
            progress = env.path.get_closest_u(vehicle.position, wp_idx)

        # QPMI path uses __call__ / calculate_gradient, but LOSPIDController
        # expects path.evaluate / path.get_tangent.  Bridge the gap with a
        # thin adapter object.
        path_adapter = _QPMIPathAdapter(env.path)

        action_ep_rd = self._ctrl.compute_action(
            position=vehicle.position,
            velocity=vehicle.relative_velocity,
            attitude=vehicle.attitude,
            clearance=clearance,
            path=path_adapter,
            progress=progress,
        )
        # LOSPIDController returns [elevator, rudder]
        rudder = float(action_ep_rd[1])
        elevator = float(action_ep_rd[0])

        if env.thrust_mode == 'auto':
            return np.array([rudder, elevator], dtype=np.float32)
        # Manual mode: prepend a default cruise thrust
        return np.array([0.5, rudder, elevator], dtype=np.float32)

    def reset(self) -> None:
        self._ctrl.reset()

    def get_info(self) -> Dict[str, Any]:
        return self._ctrl.get_info()


class _QPMIPathAdapter:
    """Thin adapter bridging QPMI's interface to LOSPIDController expectations.

    QPMI uses ``path(u)`` and ``path.calculate_gradient(u)``, while
    LOSPIDController calls ``path.evaluate(u)`` and ``path.get_tangent(u)``.
    """

    def __init__(self, qpmi_path):
        self._path = qpmi_path

    def evaluate(self, u: float) -> np.ndarray:
        return self._path(u)

    def get_tangent(self, u: float) -> np.ndarray:
        return self._path.calculate_gradient(u)


class HoverPIDBaselineController(BaselineController):
    """Adapter for ``baselines/classical/hover/pid.py::PIDController``.

    Works with HoverEnv.  Uses position + heading + depth PID to hold
    the AUV at its target hover position.
    """

    def __init__(self, pid_gains: Optional[Dict[str, Any]] = None):
        from baselines.classical.hover.pid import (
            PIDController as _HoverPID,
        )

        gains = _HoverPID.get_default_config()
        if pid_gains:
            gains.update(pid_gains)
        self._ctrl = _HoverPID(**gains)

    def compute_action(self, env) -> np.ndarray:
        # HoverEnv stores target on env._target_position; the
        # underlying PIDController looks for env.primary_task.
        # Pre-set the target to avoid the AttributeError.
        if self._ctrl.target_position is None:
            target = getattr(env, '_target_position', None)
            if target is not None:
                self._ctrl.set_target(target)
            else:
                self._ctrl.set_target(np.zeros(3))

        action_3d = self._ctrl.compute_action(env)  # [thrust, rudder, elevator]
        if env.thrust_mode == 'auto':
            return action_3d[1:]  # [rudder, elevator]
        return action_3d

    def reset(self) -> None:
        self._ctrl.reset()

    def get_info(self) -> Dict[str, Any]:
        return {
            'position_integral': self._ctrl.position_pid.integral,
            'heading_integral': self._ctrl.heading_pid.integral,
            'depth_integral': self._ctrl.depth_pid.integral,
        }


class HoverLQRBaselineController(BaselineController):
    """Adapter for ``baselines/classical/hover/lqr.py::LQRController``.

    Works with HoverEnv.  Uses an LQR feedback law around the hover
    equilibrium for optimal station-keeping.
    """

    def __init__(self, lqr_config: Optional[Dict[str, Any]] = None):
        from baselines.classical.hover.lqr import (
            LQRController as _LQR,
        )

        cfg = _LQR.get_default_config()
        if lqr_config:
            cfg.update(lqr_config)
        self._ctrl = _LQR(**cfg)

    def compute_action(self, env) -> np.ndarray:
        if self._ctrl.target_position is None:
            target = getattr(env, '_target_position', None)
            if target is not None:
                self._ctrl.set_target(target)
            else:
                self._ctrl.set_target(np.zeros(3))

        action_3d = self._ctrl.compute_action(env)  # [thrust, rudder, elevator]
        if env.thrust_mode == 'auto':
            return action_3d[1:]
        return action_3d

    def reset(self) -> None:
        self._ctrl.reset()

    def get_info(self) -> Dict[str, Any]:
        return {}


class TrajectoryTrackingBaselineController(BaselineController):
    """PD-based baseline for TrajectoryTrackingEnv.

    Uses the environment's ``trajectory_tracker`` component to get
    desired position / velocity, then applies proportional-derivative
    control to compute ``[thrust, rudder, elevator]``.

    This is a simple controller that:
      1. Queries the reference point on the trajectory for the current
         simulation time.
      2. Computes heading and pitch errors toward that reference.
      3. Applies PD gains to generate control signals.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        config = config or {}
        self._Kp_heading = config.get('Kp_heading', 0.6)
        self._Kd_heading = config.get('Kd_heading', 0.1)
        self._Kp_pitch = config.get('Kp_pitch', 0.5)
        self._Kd_pitch = config.get('Kd_pitch', 0.1)
        self._Kp_speed = config.get('Kp_speed', 0.4)
        self._cruise_thrust = config.get('cruise_thrust', 0.5)
        self._prev_heading_err = 0.0
        self._prev_pitch_err = 0.0

    def compute_action(self, env) -> np.ndarray:
        vehicle = env.vehicle
        pos = vehicle.position
        att = vehicle.attitude
        yaw = att[2]
        pitch = att[1]

        # Reference point from trajectory
        ref_pos = self._get_reference_position(env)

        # Errors
        delta = ref_pos - pos
        dist = np.linalg.norm(delta[:2]) + 1e-8

        desired_yaw = np.arctan2(delta[1], delta[0])
        heading_err = np.arctan2(
            np.sin(desired_yaw - yaw), np.cos(desired_yaw - yaw)
        )

        desired_pitch = -np.arctan2(delta[2], dist)
        pitch_err = desired_pitch - pitch
        pitch_err = np.arctan2(np.sin(pitch_err), np.cos(pitch_err))

        # PD control
        d_heading = heading_err - self._prev_heading_err
        rudder = -(self._Kp_heading * heading_err + self._Kd_heading * d_heading)
        rudder = float(np.clip(rudder, -1.0, 1.0))

        d_pitch = pitch_err - self._prev_pitch_err
        elevator = -(self._Kp_pitch * pitch_err + self._Kd_pitch * d_pitch)
        elevator = float(np.clip(elevator, -1.0, 1.0))

        speed_err = max(dist - 2.0, 0.0)
        thrust = float(np.clip(
            self._cruise_thrust + self._Kp_speed * speed_err, 0.0, 1.0
        ))

        self._prev_heading_err = heading_err
        self._prev_pitch_err = pitch_err

        if env.thrust_mode == 'auto':
            return np.array([rudder, elevator], dtype=np.float32)
        return np.array([thrust, rudder, elevator], dtype=np.float32)

    def _get_reference_position(self, env) -> np.ndarray:
        """Extract the current target position on the trajectory."""
        traj = getattr(env, 'trajectory', None)

        if traj is not None and hasattr(traj, 'position'):
            sim_time = getattr(env, 'current_time', 0.0)
            return np.asarray(traj.position(sim_time), dtype=np.float64)

        if traj is not None and callable(traj):
            sim_time = getattr(env, 'current_time', 0.0)
            duration = getattr(traj, 'duration', 100.0)
            t = min(sim_time, duration)
            return np.asarray(traj(t / duration), dtype=np.float64)

        if hasattr(env, 'waypoints') and env.waypoints is not None:
            wp_idx = getattr(env, '_current_waypoint_idx', 0)
            wp_idx = min(wp_idx, len(env.waypoints) - 1)
            return np.asarray(env.waypoints[wp_idx], dtype=np.float64)

        return env.vehicle.position.copy()

    def reset(self) -> None:
        self._prev_heading_err = 0.0
        self._prev_pitch_err = 0.0

    def get_info(self) -> Dict[str, Any]:
        return {
            'heading_error': self._prev_heading_err,
            'pitch_error': self._prev_pitch_err,
        }


class DockingPIDBaselineController(BaselineController):
    """PID controller for DockingEnv.

    Two-phase strategy:
      * **Approach**: Head toward the docking station with cruise speed,
        aligning heading and pitch.
      * **Final**: Reduce speed and precisely align with the docking
        station's approach direction.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        config = config or {}
        self._Kp_heading = config.get('Kp_heading', 0.8)
        self._Ki_heading = config.get('Ki_heading', 0.02)
        self._Kd_heading = config.get('Kd_heading', 0.15)
        self._Kp_depth = config.get('Kp_depth', 0.6)
        self._Ki_depth = config.get('Ki_depth', 0.02)
        self._Kd_depth = config.get('Kd_depth', 0.1)
        self._approach_thrust = config.get('approach_thrust', 0.5)
        self._final_thrust = config.get('final_thrust', 0.25)
        self._final_distance = config.get('final_distance', 10.0)

        self._heading_integral = 0.0
        self._depth_integral = 0.0
        self._prev_heading_err = 0.0
        self._prev_depth_err = 0.0
        self._dt = config.get('dt', 0.1)

    def compute_action(self, env) -> np.ndarray:
        vehicle = env.vehicle
        pos = vehicle.position
        att = vehicle.attitude
        yaw = att[2]

        dock_pos = getattr(env, '_docking_position', None)
        if dock_pos is None:
            if env.thrust_mode == 'auto':
                return np.zeros(2, dtype=np.float32)
            return np.array([0.3, 0.0, 0.0], dtype=np.float32)

        dock_pos = np.asarray(dock_pos, dtype=np.float64)
        delta = dock_pos - pos
        distance = np.linalg.norm(delta)
        dist_xy = np.linalg.norm(delta[:2]) + 1e-8

        # Heading toward docking station
        desired_yaw = np.arctan2(delta[1], delta[0])
        heading_err = np.arctan2(
            np.sin(desired_yaw - yaw), np.cos(desired_yaw - yaw)
        )

        # Depth error
        depth_err = delta[2]

        # PID heading
        self._heading_integral += heading_err * self._dt
        self._heading_integral = np.clip(self._heading_integral, -5.0, 5.0)
        d_heading = (heading_err - self._prev_heading_err) / self._dt
        rudder = -(
            self._Kp_heading * heading_err
            + self._Ki_heading * self._heading_integral
            + self._Kd_heading * d_heading
        )
        rudder = float(np.clip(rudder, -1.0, 1.0))
        self._prev_heading_err = heading_err

        # PID depth
        # NTNU convention: positive elevator → pitch down (nose down)
        # depth_err = target_z - vehicle_z; positive → target deeper → need to pitch down → positive elevator
        self._depth_integral += depth_err * self._dt
        self._depth_integral = np.clip(self._depth_integral, -5.0, 5.0)
        d_depth = (depth_err - self._prev_depth_err) / self._dt
        elevator = (
            self._Kp_depth * depth_err
            + self._Ki_depth * self._depth_integral
            + self._Kd_depth * d_depth
        )
        elevator = float(np.clip(elevator, -1.0, 1.0))
        self._prev_depth_err = depth_err

        # Thrust: slow down near station, but always maintain minimum thrust
        # so the vehicle can approach even when heading error is large.
        min_thrust = 0.15
        if distance < self._final_distance:
            thrust = self._final_thrust * (distance / self._final_distance)
            thrust = max(thrust, 0.1)
        else:
            # cos(err/2) stays positive for all heading_err in [-π, π],
            # smoothly scaling from 1.0 (aligned) to ~0.7 (90° off).
            alignment = np.cos(heading_err / 2.0) ** 2
            thrust = self._approach_thrust * alignment
            thrust = max(thrust, min_thrust)

        thrust = float(np.clip(thrust, 0.0, 1.0))

        if env.thrust_mode == 'auto':
            return np.array([rudder, elevator], dtype=np.float32)
        return np.array([thrust, rudder, elevator], dtype=np.float32)

    def reset(self) -> None:
        self._heading_integral = 0.0
        self._depth_integral = 0.0
        self._prev_heading_err = 0.0
        self._prev_depth_err = 0.0

    def get_info(self) -> Dict[str, Any]:
        return {
            'heading_integral': self._heading_integral,
            'depth_integral': self._depth_integral,
        }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_REGISTRY: Dict[str, type] = {
    'pid': PIDBaselineController,
    'los_pid': LOSPIDBaselineController,
    'hover_pid': HoverPIDBaselineController,
    'hover_lqr': HoverLQRBaselineController,
    'trajectory_tracking': TrajectoryTrackingBaselineController,
    'docking_pid': DockingPIDBaselineController,
}


def create_baseline_controller(
    name: str,
    config: Optional[Dict[str, Any]] = None,
) -> BaselineController:
    """Create a baseline controller by name.

    Args:
        name: One of ``'pid'``, ``'los_pid'``, ``'hover_pid'``,
              ``'hover_lqr'``, ``'trajectory_tracking'``,
              ``'docking_pid'``.
        config: Optional dict forwarded to the controller constructor.

    Returns:
        A ``BaselineController`` instance ready for use with
        ``ResidualRLWrapper``.
    """
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown baseline controller '{name}'. "
            f"Available: {list(_REGISTRY.keys())}"
        )
    cls = _REGISTRY[name]
    return cls(config)
