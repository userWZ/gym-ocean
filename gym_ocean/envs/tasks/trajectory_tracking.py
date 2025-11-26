"""
Trajectory tracking task implementation.

Rewards vehicle for accurately following a time-parameterized trajectory.

Key differences from PathFollowingTask:
- Tracks both position AND velocity (not just geometric path)
- Uses time parameter t instead of arc-length parameter s
- Penalizes both position and velocity errors
- Requires precise timing and speed control
"""

from typing import Any, Dict

import numpy as np

from ...core.task import Task


class TrajectoryTrackingTask(Task):
    """
    Trajectory tracking task.

    Objective: Follow a time-parameterized trajectory p_d(t), v_d(t) with
               minimal position and velocity errors.

    This task is more challenging than path following because:
    1. Must track both position and velocity simultaneously
    2. Timing matters - must be at the right place at the right time
    3. Speed variations are part of the trajectory

    Use cases:
    - Multi-vehicle coordination (need synchronized trajectories)
    - Rendezvous and docking (precise timing required)
    - Energy-optimal trajectories (specific velocity profiles)
    - Formation control (relative position and velocity)

    Success condition: Complete trajectory within error bounds
    Failure conditions: Excessive position/velocity errors, timeout, collision
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize trajectory tracking task.

        Args:
            config: Task configuration including:
                - max_position_error: Maximum allowed position error (m)
                - max_velocity_error: Maximum allowed velocity error (m/s)
                - max_steps: Maximum episode length
                - position_weight: Weight for position tracking reward
                - velocity_weight: Weight for velocity tracking reward
                - progress_weight: Weight for time progress reward
                - completion_bonus: Bonus for completing trajectory
        """
        super().__init__(config)

        # Error bounds
        self.max_position_error = config.get('max_position_error', 20.0)
        self.max_velocity_error = config.get('max_velocity_error', 5.0)
        self.max_steps = config.get('max_steps', 2000)

        # Reward weights
        self.position_weight = config.get('position_weight', 2.0)
        self.velocity_weight = config.get('velocity_weight', 1.0)
        self.progress_weight = config.get('progress_weight', 3.0)
        self.attitude_weight = config.get('attitude_weight', 0.5)
        self.completion_bonus = config.get('completion_bonus', 100.0)

        # Task state
        self.trajectory_duration = 0.0
        self.start_time = 0.0
        self.previous_time_progress = 0.0

    def reset(self, **kwargs) -> Dict[str, Any]:
        """
        Reset task state.

        Args:
            **kwargs: Additional reset parameters
                - trajectory_duration: Total trajectory duration (seconds)
                - start_time: Trajectory start time

        Returns:
            Task initialization info
        """
        super().reset()
        self.trajectory_duration = kwargs.get('trajectory_duration', 100.0)
        self.start_time = kwargs.get('start_time', 0.0)
        self.previous_time_progress = 0.0

        return {
            'task_type': 'trajectory_tracking',
            'trajectory_duration': self.trajectory_duration,
            'start_time': self.start_time,
        }

    def compute_reward(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute trajectory tracking reward.

        Reward components:
        1. Position tracking: Penalize position error
        2. Velocity tracking: Penalize velocity error
        3. Attitude tracking: Penalize attitude error
        4. Time progress: Reward for advancing along trajectory
        5. Completion bonus: Large reward for completing trajectory

        Args:
            state: Current state dictionary
            action: Action taken
            next_state: Resulting state dictionary

        Returns:
            Reward value
        """
        # Extract tracking errors from TrajectoryTracker
        position_error = next_state.get('position_error', np.zeros(3))
        velocity_error = next_state.get('velocity_error', np.zeros(3))
        attitude_error = next_state.get('attitude_error', np.zeros(3))
        time_progress = next_state.get('time_progress', 0.0)
        trajectory_complete = next_state.get('trajectory_complete', False)

        # 1. Position tracking reward (negative of normalized squared error)
        position_error_norm = np.linalg.norm(position_error)
        position_error_normalized = position_error_norm / self.max_position_error
        position_reward = -self.position_weight * position_error_normalized ** 2

        # 2. Velocity tracking reward (negative of normalized squared error)
        velocity_error_norm = np.linalg.norm(velocity_error)
        velocity_error_normalized = velocity_error_norm / self.max_velocity_error
        velocity_reward = -self.velocity_weight * velocity_error_normalized ** 2

        # 3. Attitude tracking reward
        attitude_error_norm = np.linalg.norm(attitude_error)
        attitude_error_normalized = attitude_error_norm / np.pi
        attitude_reward = -self.attitude_weight * attitude_error_normalized ** 2

        # 4. Time progress reward (encourage moving through trajectory)
        time_delta = time_progress - self.previous_time_progress
        self.previous_time_progress = time_progress

        # Normalize by trajectory duration and apply weight
        if self.trajectory_duration > 0:
            progress_reward = self.progress_weight * (time_delta / self.trajectory_duration)
        else:
            progress_reward = 0.0

        # 5. Completion bonus
        completion_reward = self.completion_bonus if trajectory_complete else 0.0

        # Total reward
        total_reward = (
            position_reward +
            velocity_reward +
            attitude_reward +
            progress_reward +
            completion_reward
        )

        return total_reward

    def is_terminated(self, state: Dict[str, Any]) -> bool:
        """
        Check if trajectory tracking is successfully completed.

        Args:
            state: Current state dictionary

        Returns:
            True if trajectory is successfully completed
        """
        trajectory_complete = state.get('trajectory_complete', False)

        # Optional: Also check if errors are within bounds
        position_error = state.get('position_error', np.zeros(3))
        velocity_error = state.get('velocity_error', np.zeros(3))

        position_error_acceptable = np.linalg.norm(position_error) < self.max_position_error
        velocity_error_acceptable = np.linalg.norm(velocity_error) < self.max_velocity_error

        # Succeed if trajectory is complete and errors are acceptable
        return trajectory_complete and position_error_acceptable and velocity_error_acceptable

    def is_truncated(self, state: Dict[str, Any]) -> bool:
        """
        Check if episode should be truncated (failure).

        Truncation conditions:
        1. Timeout (max steps exceeded)
        2. Excessive position error
        3. Excessive velocity error
        4. Collision with obstacles

        Args:
            state: Current state dictionary

        Returns:
            True if episode should be truncated
        """
        # 1. Timeout
        if self._step_count >= self.max_steps:
            return True

        # 2. Excessive position error
        position_error = state.get('position_error', np.zeros(3))
        position_error_norm = np.linalg.norm(position_error)
        if position_error_norm > self.max_position_error:
            return True

        # 3. Excessive velocity error (optional, less strict)
        velocity_error = state.get('velocity_error', np.zeros(3))
        velocity_error_norm = np.linalg.norm(velocity_error)
        if velocity_error_norm > 2.0 * self.max_velocity_error:  # Allow 2x tolerance
            return True

        # 4. Collision
        if state.get('collided', False):
            return True

        return False

    def get_info(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get task-specific information for logging and debugging.

        Args:
            state: Current state dictionary

        Returns:
            Information dictionary with tracking metrics
        """
        base_info = super().get_info(state)

        # Extract tracking errors
        position_error = state.get('position_error', np.zeros(3))
        velocity_error = state.get('velocity_error', np.zeros(3))
        attitude_error = state.get('attitude_error', np.zeros(3))
        time_progress = state.get('time_progress', 0.0)

        # Compute norms
        position_error_norm = np.linalg.norm(position_error)
        velocity_error_norm = np.linalg.norm(velocity_error)
        attitude_error_norm = np.linalg.norm(attitude_error)

        # Trajectory completion percentage
        if self.trajectory_duration > 0:
            completion_percentage = 100.0 * time_progress / self.trajectory_duration
        else:
            completion_percentage = 0.0

        # Add trajectory tracking specific info
        base_info.update({
            'position_error_norm': position_error_norm,
            'velocity_error_norm': velocity_error_norm,
            'attitude_error_norm': attitude_error_norm,
            'position_error_x': position_error[0],
            'position_error_y': position_error[1],
            'position_error_z': position_error[2],
            'velocity_error_x': velocity_error[0],
            'velocity_error_y': velocity_error[1],
            'velocity_error_z': velocity_error[2],
            'time_progress': time_progress,
            'trajectory_duration': self.trajectory_duration,
            'trajectory_completion': completion_percentage,
            'trajectory_complete': state.get('trajectory_complete', False),
        })

        return base_info
