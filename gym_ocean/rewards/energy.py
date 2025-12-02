"""
Energy efficiency reward component.

Penalizes high energy consumption and rewards energy efficiency.
"""

from typing import Any, Dict
import numpy as np

from ..core.reward_component import RewardComponent, CostComponent


class EnergyReward(RewardComponent):
    """
    Energy reward component (gym_auv compatible).

    Combines:
    1. Power penalty: penalizes high instantaneous power consumption
    2. Efficiency reward: rewards high progress-per-energy ratio

    Reference: gym_auv calculate_energy_reward()
        power_penalty = (power / 100)² × penalty_coeff
        efficiency_reward = (progress / (total_energy / 1000)) × efficiency_coeff
        energy_reward = efficiency_reward - power_penalty

    Note: The efficiency_coefficient is reduced from gym_auv's 0.2 to 0.05
    to balance the magnitude with other reward components (~0.02-0.03).
    A max_efficiency_reward cap is also applied to prevent runaway values
    early in the episode when total_energy is small.

    Configuration:
        penalty_coefficient: float = 0.1
            Coefficient for power penalty (gym_auv: energy_penalty_coeff)
        efficiency_coefficient: float = 0.05
            Coefficient for efficiency reward (reduced from gym_auv's 0.2)
        max_efficiency_reward: float = 0.05
            Maximum efficiency reward per step (prevents large values early in episode)
        power_normalization: float = 100.0
            Power normalization factor (gym_auv uses 100)
        energy_normalization: float = 1000.0
            Energy normalization factor for efficiency (gym_auv uses 1000)
    """

    name = 'energy'
    default_weight = 1.0
    description = "Energy consumption penalty and efficiency reward"

    def _setup(self) -> None:
        # Coefficients (efficiency reduced to balance with other rewards)
        self.penalty_coeff = self.config.get('penalty_coefficient', 0.1)
        self.efficiency_coeff = self.config.get('efficiency_coefficient', 0.05)

        # Maximum efficiency reward per step (prevents runaway early in episode)
        self.max_efficiency_reward = self.config.get('max_efficiency_reward', 0.05)

        # Normalization factors (gym_auv values)
        self.power_norm = self.config.get('power_normalization', 100.0)
        self.energy_norm = self.config.get('energy_normalization', 1000.0)

        # Track cumulative values
        self.total_energy = 0.0
        self.path_length = 1.0  # Will be updated from state

    def reset(self) -> None:
        self.total_energy = 0.0

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute energy reward (gym_auv style with balanced magnitude).

        Expected next_state keys:
            - power: float (current power consumption, Watts)
            - progress: float (path progress, meters)
            - path_length: float (total path length, meters)
            - energy_step: float (optional, energy consumed this step)
            - dt: float (optional, time step)
        """
        # Get power consumption
        power = next_state.get('power', 0.0)

        # Update total energy
        if 'energy_step' in next_state:
            energy_step = next_state['energy_step']
        else:
            dt = next_state.get('dt', 0.1)
            energy_step = power * dt
        self.total_energy += energy_step

        # Get path progress info
        progress = next_state.get('progress', 0.0)
        path_length = next_state.get('path_length', self.path_length)
        if path_length > 0:
            self.path_length = path_length

        # === Power penalty (gym_auv style) ===
        # power_penalty = (power / 100)² × penalty_coeff
        power_penalty = (power / self.power_norm) ** 2 * self.penalty_coeff

        # === Efficiency reward (balanced) ===
        # efficiency = (progress / path_length) / (total_energy / 1000)
        efficiency_reward = 0.0
        if self.total_energy > 0 and self.path_length > 0:
            progress_ratio = progress / self.path_length
            energy_efficiency = progress_ratio / (self.total_energy / self.energy_norm)
            efficiency_reward = energy_efficiency * self.efficiency_coeff
            # Clip to prevent large values early in episode
            efficiency_reward = min(efficiency_reward, self.max_efficiency_reward)

        # Total energy reward = efficiency - penalty
        return efficiency_reward - power_penalty

    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        progress = next_state.get('progress', 0.0)
        efficiency = 0.0
        if self.total_energy > 0 and self.path_length > 0:
            progress_ratio = progress / self.path_length
            efficiency = progress_ratio / (self.total_energy / self.energy_norm)

        return {
            'total_energy': self.total_energy,
            'power_penalty_coeff': self.penalty_coeff,
            'efficiency_reward_coeff': self.efficiency_coeff,
            'energy_efficiency': efficiency,
        }


class EnergyCost(CostComponent):
    """
    Cost component for energy constraint (Safe RL).

    Returns cost > 0 when energy consumption exceeds budget.
    """

    name = 'energy'
    default_weight = 1.0
    description = "Energy constraint cost"

    cost_limit = 50.0  # Per episode

    def _setup(self) -> None:
        self.max_power = self.config.get('max_power', 200.0)
        self.power_threshold = self.config.get('power_threshold', 150.0)
        self.energy_budget = self.config.get('energy_budget', 50000.0)

        self.cumulative_energy = 0.0

    def reset(self) -> None:
        self.cumulative_energy = 0.0

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute energy cost.

        Returns cost when:
        1. Instantaneous power exceeds threshold
        2. Cumulative energy exceeds budget
        """
        cost = 0.0

        # Get power/energy
        if 'energy_step' in next_state:
            energy_step = next_state['energy_step']
            power = energy_step / next_state.get('dt', 0.1)
        elif 'power' in next_state:
            power = next_state['power']
            energy_step = power * next_state.get('dt', 0.1)
        else:
            thrust = action[0] if len(action) > 0 else 0.0
            power = self.max_power * (thrust ** 2)
            energy_step = power * 0.1

        self.cumulative_energy += energy_step

        # Cost for exceeding power threshold
        if power > self.power_threshold:
            cost += (power - self.power_threshold) / self.max_power

        # Cost for exceeding energy budget
        if self.cumulative_energy > self.energy_budget:
            cost += (self.cumulative_energy - self.energy_budget) / self.energy_budget

        return cost

    def is_violated(self, next_state: Dict[str, Any]) -> bool:
        return self.cumulative_energy > self.energy_budget


class EnergyEfficiencyReward(RewardComponent):
    """
    Reward that balances progress with energy consumption.

    Rewards high progress-per-energy ratio (energy efficiency).
    """

    name = 'energy_efficiency'
    default_weight = 0.5
    description = "Rewards progress relative to energy consumed"

    def _setup(self) -> None:
        self.energy_per_meter = self.config.get('energy_per_meter', 100.0)  # Expected J/m
        self.previous_progress = 0.0
        self.cumulative_energy = 0.0

    def reset(self) -> None:
        self.previous_progress = 0.0
        self.cumulative_energy = 0.0

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute energy efficiency reward.

        Rewards making progress with less energy than expected.
        """
        # Get progress
        progress = next_state.get('progress', 0.0)
        progress_delta = max(0, progress - self.previous_progress)
        self.previous_progress = progress

        # Get energy
        energy_step = next_state.get('energy_step', 0.0)
        self.cumulative_energy += energy_step

        if progress_delta <= 0:
            # No progress = small penalty for energy
            return -0.01 * energy_step / self.energy_per_meter

        # Expected energy for this progress
        expected_energy = progress_delta * self.energy_per_meter

        # Reward if better than expected
        if energy_step < expected_energy:
            efficiency_bonus = (expected_energy - energy_step) / expected_energy
            return efficiency_bonus
        else:
            # Penalty if worse than expected
            efficiency_penalty = (energy_step - expected_energy) / expected_energy
            return -0.5 * efficiency_penalty

    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            'cumulative_energy': self.cumulative_energy,
            'progress': self.previous_progress,
        }
