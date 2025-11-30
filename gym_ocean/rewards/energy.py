"""
Energy efficiency reward component.

Penalizes high energy consumption.
"""

from typing import Any, Dict
import numpy as np

from ..core.reward_component import RewardComponent, CostComponent


class EnergyReward(RewardComponent):
    """
    Reward for energy efficiency.

    Penalizes high power consumption and encourages energy-efficient
    navigation. Can consider both instantaneous power and cumulative
    energy consumption.
    """

    name = 'energy'
    default_weight = 0.1
    description = "Penalizes energy consumption"

    def _setup(self) -> None:
        # Power normalization
        self.max_power = self.config.get('max_power', 200.0)  # Watts

        # Energy budget (for cumulative tracking)
        self.energy_budget = self.config.get('energy_budget', 50000.0)  # Joules

        # Penalty mode: 'power' (instantaneous) or 'cumulative'
        self.mode = self.config.get('mode', 'power')

        # Track cumulative energy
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
        Compute energy efficiency reward.

        Expected next_state keys:
            - energy_step: float (energy consumed this step, Joules)
            or
            - power: float (current power consumption, Watts)
            - dt: float (time step, seconds)
        """
        # Get energy consumption this step
        if 'energy_step' in next_state:
            energy_step = next_state['energy_step']
        elif 'power' in next_state:
            power = next_state['power']
            dt = next_state.get('dt', 0.1)
            energy_step = power * dt
        else:
            # Estimate from action (thrust)
            thrust = action[0] if len(action) > 0 else 0.0
            power = self.max_power * (thrust ** 2)  # Quadratic power model
            dt = next_state.get('dt', 0.1)
            energy_step = power * dt

        # Update cumulative energy
        self.cumulative_energy += energy_step

        if self.mode == 'power':
            # Penalize instantaneous power
            normalized_power = min(energy_step / (self.max_power * 0.1), 1.0)
            return -normalized_power ** 2
        else:
            # Penalize cumulative energy
            normalized_energy = min(self.cumulative_energy / self.energy_budget, 1.0)
            return -normalized_energy ** 2

    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            'cumulative_energy': self.cumulative_energy,
            'energy_budget_used': self.cumulative_energy / self.energy_budget,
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
