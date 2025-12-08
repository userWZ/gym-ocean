"""
Efficiency reward component for Area Coverage task.

Rewards energy-efficient coverage by considering the ratio
of coverage gained to resources (energy, distance) consumed.
"""

from typing import Any, Dict, Optional

import numpy as np

from ....envs.rewards.reward_component import RewardComponent


class CoverageEfficiencyReward(RewardComponent):
    """
    Reward component for coverage efficiency.
    
    Encourages the agent to maximize coverage while minimizing
    energy consumption and distance traveled. This promotes
    efficient coverage patterns over wasteful back-and-forth movement.
    
    Efficiency metrics:
    - Coverage per unit distance
    - Coverage per unit energy
    - Overlap ratio (lower is better)
    
    Configuration:
        - distance_efficiency_weight: Weight for distance efficiency
        - energy_efficiency_weight: Weight for energy efficiency
        - overlap_penalty_weight: Penalty for excessive overlapping
        - max_expected_distance: Expected max distance for normalization
    
    Example:
        reward = CoverageEfficiencyReward({
            'distance_efficiency_weight': 1.0,
            'energy_efficiency_weight': 0.5,
            'overlap_penalty_weight': 0.3,
        })
    """
    
    name = 'coverage_efficiency'
    default_weight = 0.5
    description = "Rewards efficient coverage (coverage per distance/energy)"
    
    def _setup(self) -> None:
        # Efficiency weights
        self.distance_efficiency_weight: float = self.config.get(
            'distance_efficiency_weight', 1.0
        )
        self.energy_efficiency_weight: float = self.config.get(
            'energy_efficiency_weight', 0.5
        )
        
        # Overlap penalty
        self.overlap_penalty_weight: float = self.config.get(
            'overlap_penalty_weight', 0.3
        )
        
        # Normalization constants
        self.max_expected_distance: float = self.config.get(
            'max_expected_distance', 500.0
        )
        self.max_expected_energy: float = self.config.get(
            'max_expected_energy', 1000.0
        )
        
        # Speed bonus (reward for maintaining good speed)
        self.speed_bonus_weight: float = self.config.get('speed_bonus_weight', 0.2)
        self.target_speed: float = self.config.get('target_speed', 1.5)  # m/s
        self.speed_tolerance: float = self.config.get('speed_tolerance', 0.5)
        
        # Tracking state
        self.cumulative_distance: float = 0.0
        self.cumulative_energy: float = 0.0
        self.cumulative_coverage: float = 0.0
        self.last_position: Optional[np.ndarray] = None
    
    def reset(self) -> None:
        """Reset episode state."""
        self.cumulative_distance = 0.0
        self.cumulative_energy = 0.0
        self.cumulative_coverage = 0.0
        self.last_position = None
    
    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute efficiency reward.
        
        Expected next_state keys:
            - position: Current AUV position
            - coverage_rate: Current coverage rate
            - new_covered: Newly covered cells this step
            - revisited: Revisited cells this step
            - energy_consumed: Energy used this step (optional)
            - velocity: Current velocity
        """
        reward = 0.0
        
        # Get current state info
        position = np.array(next_state.get('position', [0, 0, 0]))
        coverage_rate = next_state.get('coverage_rate', 0.0)
        new_covered = next_state.get('new_covered', 0)
        revisited = next_state.get('revisited', 0)
        
        # Calculate step distance
        step_distance = 0.0
        if self.last_position is not None:
            step_distance = np.linalg.norm(position[:2] - self.last_position[:2])
            self.cumulative_distance += step_distance
        
        # Update energy tracking
        energy_consumed = next_state.get('energy_consumed', step_distance * 0.5)
        self.cumulative_energy += energy_consumed
        
        # Update coverage tracking
        coverage_gain = coverage_rate - self.cumulative_coverage
        self.cumulative_coverage = coverage_rate
        
        # 1. Instantaneous distance efficiency
        # Reward for high coverage gain relative to distance moved
        if step_distance > 0.1:  # Only if actually moving
            instant_efficiency = new_covered / (step_distance + 1e-6)
            reward += self.distance_efficiency_weight * min(instant_efficiency, 2.0)
        
        # 2. Cumulative distance efficiency
        if self.cumulative_distance > 10.0:  # After some distance traveled
            overall_efficiency = coverage_rate / (
                self.cumulative_distance / self.max_expected_distance + 1e-6
            )
            # Small bonus for maintaining good overall efficiency
            reward += 0.1 * self.distance_efficiency_weight * min(overall_efficiency, 1.0)
        
        # 3. Energy efficiency (if tracking energy)
        if self.energy_efficiency_weight > 0 and self.cumulative_energy > 0:
            energy_efficiency = coverage_rate / (
                self.cumulative_energy / self.max_expected_energy + 1e-6
            )
            reward += 0.1 * self.energy_efficiency_weight * min(energy_efficiency, 1.0)
        
        # 4. Overlap penalty
        # Penalize if revisiting more than discovering
        if new_covered + revisited > 0:
            overlap_ratio = revisited / (new_covered + revisited)
            if overlap_ratio > 0.5:  # More than 50% overlap is inefficient
                reward -= self.overlap_penalty_weight * (overlap_ratio - 0.5)
        
        # 5. Speed bonus
        # Encourage maintaining a good cruising speed
        if self.speed_bonus_weight > 0:
            velocity = next_state.get('velocity', np.zeros(6))
            if len(velocity) >= 3:
                speed = np.linalg.norm(velocity[:3])
                speed_error = abs(speed - self.target_speed)
                
                if speed_error <= self.speed_tolerance:
                    reward += self.speed_bonus_weight * (
                        1.0 - speed_error / self.speed_tolerance
                    )
        
        # Update tracking
        self.last_position = position.copy()
        
        return reward
    
    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        """Get efficiency metrics."""
        coverage_rate = next_state.get('coverage_rate', 0.0)
        
        # Calculate efficiency metrics
        distance_efficiency = 0.0
        energy_efficiency = 0.0
        
        if self.cumulative_distance > 0:
            distance_efficiency = coverage_rate / self.cumulative_distance * 100
        
        if self.cumulative_energy > 0:
            energy_efficiency = coverage_rate / self.cumulative_energy * 100
        
        return {
            'cumulative_distance': self.cumulative_distance,
            'cumulative_energy': self.cumulative_energy,
            'distance_efficiency': distance_efficiency,
            'energy_efficiency': energy_efficiency,
            'coverage_per_100m': coverage_rate / max(0.01, self.cumulative_distance / 100),
        }
