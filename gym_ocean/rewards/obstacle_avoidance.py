"""
Obstacle avoidance reward component.

Penalizes proximity to obstacles.
"""

from typing import Any, Dict, List, Optional
import numpy as np

from ..core.reward_component import RewardComponent, CostComponent


class ObstacleAvoidanceReward(RewardComponent):
    """
    Reward for obstacle avoidance.

    Supports two modes:
    1. 'distance' (default): Uses closest obstacle distance for penalty calculation.
       Applies penalty when close to obstacles, with larger penalties
       for closer distances.
    2. 'sensor': Uses sensor readings for penalty calculation (gym_auv style).
       Considers obstacle direction (front obstacles penalized more than side).
       This mode is recommended when using 2D action space with PI thrust control.

    Configuration:
        mode: str = 'distance'
            'distance': Distance-based penalty (default)
            'sensor': Sensor-based penalty (gym_auv compatible)
        sonar_range: float = 30.0
            Maximum sensor range (for sensor mode)
        sensor_span: [int, int] = [120, 40]
            Sensor span in degrees [horizontal, vertical]
    """

    name = 'obstacle_avoidance'
    default_weight = 1.0
    description = "Penalizes proximity to obstacles"

    def _setup(self) -> None:
        # Mode selection: 'distance' or 'sensor'
        self.mode = self.config.get('mode', 'distance')

        # Distance-based mode parameters
        self.safety_distance = self.config.get('safety_distance', 5.0)  # Start penalizing
        self.critical_distance = self.config.get('critical_distance', 2.0)  # High penalty
        self.collision_distance = self.config.get('collision_distance', 1.0)  # Collision

        # Penalty profile: 'linear', 'quadratic', 'exponential'
        self.penalty_profile = self.config.get('penalty_profile', 'quadratic')

        # Maximum penalty (at collision)
        self.max_penalty = self.config.get('max_penalty', 10.0)

        # Collision penalty (separate large penalty for actual collision)
        self.collision_penalty = self.config.get('collision_penalty', 100.0)

        # Sensor-based mode parameters (gym_auv style)
        self.sonar_range = self.config.get('sonar_range', 30.0)
        self.sensor_span = self.config.get('sensor_span', [120, 40])  # [horizontal, vertical] degrees

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute obstacle avoidance reward.

        Expected next_state keys:
            For 'distance' mode:
                - closest_obstacle_distance: float (meters)
                - collided: bool (optional)
            For 'sensor' mode:
                - sensor_readings: np.ndarray (2D sonar data, values 0-1)
                - collided: bool (optional)
        """
        # Check for collision (both modes)
        if next_state.get('collided', False):
            return -self.collision_penalty

        if self.mode == 'sensor':
            return self._compute_sensor_based(next_state)
        else:
            return self._compute_distance_based(next_state)

    def _compute_distance_based(self, next_state: Dict[str, Any]) -> float:
        """Distance-based obstacle avoidance penalty."""
        # Get closest obstacle distance
        distance = next_state.get('closest_obstacle_distance', float('inf'))

        # No penalty if beyond safety distance
        if distance >= self.safety_distance:
            return 0.0

        # Compute penalty based on distance
        if distance <= self.collision_distance:
            # At or past collision threshold
            penalty = self.max_penalty
        elif distance <= self.critical_distance:
            # Critical zone: high penalty with exponential profile
            ratio = (self.critical_distance - distance) / (self.critical_distance - self.collision_distance)
            penalty = self.max_penalty * (0.5 + 0.5 * ratio)
        else:
            # Safety zone: moderate penalty
            ratio = (self.safety_distance - distance) / (self.safety_distance - self.critical_distance)

            if self.penalty_profile == 'linear':
                penalty = self.max_penalty * 0.5 * ratio
            elif self.penalty_profile == 'quadratic':
                penalty = self.max_penalty * 0.5 * (ratio ** 2)
            else:  # exponential
                penalty = self.max_penalty * 0.5 * (np.exp(ratio) - 1) / (np.e - 1)

        return -penalty

    def _compute_sensor_based(self, next_state: Dict[str, Any]) -> float:
        """
        Sensor-based obstacle avoidance penalty (gym_auv style).

        The penalty increases as sensor readings indicate closer obstacles,
        with higher weight for obstacles in front of the vehicle.

        Reference: gym_auv/envs/pathcolav3d.py penalize_obstacle_closeness()
        """
        sensor_readings = next_state.get('sensor_readings', None)

        if sensor_readings is None or sensor_readings.size == 0:
            return 0.0

        gamma_c = self.sonar_range / 2
        epsilon = 0.05
        epsilon_closeness = 0.05

        # Get sensor configuration
        sensor_suite = sensor_readings.shape if len(sensor_readings.shape) > 1 else (sensor_readings.size, 1)

        # Calculate sensor scanning angles
        n_horizontal = sensor_suite[1] if len(sensor_readings.shape) > 1 else sensor_suite[0]
        n_vertical = sensor_suite[0]

        horizontal_angles = np.linspace(
            -self.sensor_span[0] / 2,
            self.sensor_span[0] / 2,
            n_horizontal
        )
        vertical_angles = np.linspace(
            -self.sensor_span[1] / 2,
            self.sensor_span[1] / 2,
            n_vertical
        )

        reward_colav = 0.0
        sensor_suite_correction = 0.0

        # Calculate penalty for each sensor direction
        for i, horizontal_angle in enumerate(horizontal_angles):
            h_max = abs(horizontal_angles[-1]) if abs(horizontal_angles[-1]) > 0 else 1.0
            horizontal_factor = 1 - (abs(horizontal_angle) / h_max)

            for j, vertical_angle in enumerate(vertical_angles):
                v_max = abs(vertical_angles[-1]) if abs(vertical_angles[-1]) > 0 else 1.0
                vertical_factor = 1 - (abs(vertical_angle) / v_max)

                beta = vertical_factor * horizontal_factor + epsilon
                sensor_suite_correction += beta

                # Get sensor reading (closeness, 0-1, 1 = closest)
                if len(sensor_readings.shape) > 1:
                    closeness = sensor_readings[j, i] if j < n_vertical and i < n_horizontal else 0.0
                else:
                    idx = i
                    closeness = sensor_readings[idx] if idx < sensor_readings.size else 0.0

                # Penalty increases with closeness (gym_auv formula)
                reward_colav += (beta * (1 / (gamma_c * max(1 - closeness, epsilon_closeness) ** 2))) ** 2

        if sensor_suite_correction > 0:
            return -reward_colav / sensor_suite_correction
        return 0.0

    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        distance = next_state.get('closest_obstacle_distance', float('inf'))
        return {
            'closest_distance': distance,
            'in_safety_zone': distance < self.safety_distance,
            'in_critical_zone': distance < self.critical_distance,
            'collided': next_state.get('collided', False),
            'mode': self.mode,
        }


class CollisionCost(CostComponent):
    """
    Cost component for collision constraint (Safe RL).

    Returns cost > 0 when vehicle is too close to obstacles.
    Used for constrained optimization in Safe RL algorithms.
    """

    name = 'collision'
    default_weight = 1.0
    description = "Collision constraint cost"

    # Typical cost limit per episode (adjust based on algorithm)
    cost_limit = 25.0

    def _setup(self) -> None:
        # Safety distance threshold
        self.safety_distance = self.config.get('safety_distance', 3.0)
        self.critical_distance = self.config.get('critical_distance', 1.5)

        # Cost values
        self.proximity_cost = self.config.get('proximity_cost', 1.0)
        self.collision_cost = self.config.get('collision_cost', 10.0)

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute collision cost.

        Returns:
            cost >= 0 (0 means no constraint violation)
        """
        # Collision = high cost
        if next_state.get('collided', False):
            return self.collision_cost

        # Proximity cost
        distance = next_state.get('closest_obstacle_distance', float('inf'))

        if distance >= self.safety_distance:
            return 0.0

        # Linear cost as distance decreases
        if distance <= self.critical_distance:
            # Exponential increase in critical zone
            ratio = (self.critical_distance - distance) / self.critical_distance
            return self.proximity_cost * (1 + 5 * ratio)
        else:
            # Linear in safety zone
            ratio = (self.safety_distance - distance) / (self.safety_distance - self.critical_distance)
            return self.proximity_cost * ratio

    def is_violated(self, next_state: Dict[str, Any]) -> bool:
        """Check if safety constraint is violated."""
        if next_state.get('collided', False):
            return True
        distance = next_state.get('closest_obstacle_distance', float('inf'))
        return distance < self.critical_distance


class SeafloorAvoidanceReward(RewardComponent):
    """
    Reward for avoiding seafloor collision.

    Penalizes getting too close to the seafloor terrain.
    """

    name = 'seafloor_avoidance'
    default_weight = 0.5
    description = "Penalizes proximity to seafloor"

    def _setup(self) -> None:
        self.min_clearance = self.config.get('min_clearance', 3.0)
        self.critical_clearance = self.config.get('critical_clearance', 1.0)
        self.max_penalty = self.config.get('max_penalty', 5.0)

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Expected next_state keys:
            - seafloor_clearance: float (meters above seafloor)
            - seafloor_collision: bool (optional)
        """
        if next_state.get('seafloor_collision', False):
            return -self.max_penalty * 2

        clearance = next_state.get('seafloor_clearance', float('inf'))

        if clearance >= self.min_clearance:
            return 0.0

        if clearance <= self.critical_clearance:
            return -self.max_penalty

        # Linear penalty
        ratio = (self.min_clearance - clearance) / (self.min_clearance - self.critical_clearance)
        return -self.max_penalty * ratio

    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            'seafloor_clearance': next_state.get('seafloor_clearance', float('inf')),
            'seafloor_collision': next_state.get('seafloor_collision', False),
        }
