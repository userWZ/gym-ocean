"""
Docking Task.

Objective: Approach and dock with a target station.
Success: Enter docking zone with correct alignment.
Failure: Collision or excessive distance.
"""

from typing import Any, Dict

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

    def is_success(self, state: Dict[str, Any]) -> bool:
        distance = state.get('docking_distance', float('inf'))
        alignment = state.get('docking_alignment', float('inf'))

        return (distance <= self.docking_distance_threshold and
                alignment <= self.alignment_threshold)

    def is_failure(self, state: Dict[str, Any]) -> bool:
        if state.get('collided', False):
            return True

        distance = state.get('docking_distance', 0.0)
        if distance > self.max_distance:
            return True

        return False

    def get_progress(self, state: Dict[str, Any]) -> float:
        distance = state.get('docking_distance', self.max_distance)
        return max(0, 1 - distance / self.max_distance)
