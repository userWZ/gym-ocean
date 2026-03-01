"""
Baseline controller adapters for Residual RL.

Provides a unified interface for different classical controllers
(PID for PathFollowing, LOS+PID for TerrainFollowing) so that
ResidualRLWrapper can work with any of them.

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


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_REGISTRY: Dict[str, type] = {
    'pid': PIDBaselineController,
    'los_pid': LOSPIDBaselineController,
}


def create_baseline_controller(
    name: str,
    config: Optional[Dict[str, Any]] = None,
) -> BaselineController:
    """Create a baseline controller by name.

    Args:
        name: One of ``'pid'``, ``'los_pid'``.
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
