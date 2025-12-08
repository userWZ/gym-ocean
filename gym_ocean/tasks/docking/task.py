"""
Docking Task.

Objective: Approach and dock with a target station.
Success: Enter docking zone with correct alignment.
Failure: Collision or excessive distance.
"""

from typing import Any, Dict, Optional

import numpy as np

from ..base import PrimaryTask


class DockingPrimaryTask(PrimaryTask):
    """
    Docking task.

    Objective: Approach and dock with a target station.
    Success: Enter docking zone with correct alignment.
    Failure: Collision or excessive distance.
    """

    name = 'docking'
    description = "Approach and dock with target station"
    required_state_keys = ['docking_distance', 'docking_alignment', 'collided']

    def _setup(self) -> None:
        self.docking_distance_threshold = self.config.get('docking_distance', 1.0)
        self.alignment_threshold = self.config.get('alignment_threshold', np.deg2rad(10))
        self.max_distance = self.config.get('max_distance', 50.0)

        # State tracking
        self.docking_position: Optional[np.ndarray] = None
        self.approach_phase: str = 'approach'  # 'approach', 'alignment', 'docking'

    def _on_reset(self, **kwargs) -> Dict[str, Any]:
        """Reset task state and initialize docking position."""
        self.docking_position = kwargs.get('docking_position', None)
        if self.docking_position is not None:
            self.docking_position = np.asarray(self.docking_position)
        self.approach_phase = 'approach'

        return {
            'task_name': self.name,
            'docking_position': self.docking_position.tolist() if self.docking_position is not None else None,
            'docking_distance_threshold': self.docking_distance_threshold,
            'alignment_threshold': np.rad2deg(self.alignment_threshold),
            'max_distance': self.max_distance,
        }

    def is_success(self, state: Dict[str, Any]) -> bool:
        distance = state.get('docking_distance', float('inf'))
        alignment = state.get('docking_alignment', float('inf'))

        return (distance <= self.docking_distance_threshold and
                alignment <= self.alignment_threshold)

    def is_failure(self, state: Dict[str, Any]) -> bool:
        if state.get('collided', False):
            return True

        if state.get('seafloor_collision', False):
            return True

        distance = state.get('docking_distance', 0.0)
        if distance > self.max_distance:
            return True

        return False

    def get_progress(self, state: Dict[str, Any]) -> float:
        distance = state.get('docking_distance', self.max_distance)
        return max(0, 1 - distance / self.max_distance)

    def get_info(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Get task-specific information."""
        info = super().get_info(state)

        distance = state.get('docking_distance', float('inf'))
        alignment = state.get('docking_alignment', float('inf'))

        # Update approach phase
        if distance <= self.docking_distance_threshold * 3 and alignment <= self.alignment_threshold * 2:
            self.approach_phase = 'alignment'
        if distance <= self.docking_distance_threshold * 1.5 and alignment <= self.alignment_threshold * 1.5:
            self.approach_phase = 'docking'

        info['docking_distance'] = distance
        info['docking_alignment'] = alignment
        info['docking_alignment_deg'] = np.rad2deg(alignment)
        info['approach_phase'] = self.approach_phase
        info['docking_position'] = self.docking_position.tolist() if self.docking_position is not None else None

        return info
