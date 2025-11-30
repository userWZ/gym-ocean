"""
Reward Component abstraction for composable reward functions.

Reward components can be combined to create complex reward structures
for different training objectives.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class RewardComponentConfig:
    """Configuration for a reward component."""
    weight: float = 1.0
    params: Dict[str, Any] = field(default_factory=dict)


class RewardComponent(ABC):
    """
    Abstract base class for composable reward components.

    Reward components encapsulate specific aspects of the reward function,
    such as tracking accuracy, obstacle avoidance, energy efficiency, etc.
    They can be combined with different weights to create task-specific
    reward structures.

    Example:
        class TrackingReward(RewardComponent):
            name = 'tracking'

            def compute(self, state, action, next_state):
                error = next_state['cross_track_error']
                return -error ** 2
    """

    # Component identifier (must be unique)
    name: str = "base_component"

    # Default weight when combined with other components
    default_weight: float = 1.0

    # Description for documentation
    description: str = "Base reward component"

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the reward component.

        Args:
            config: Component-specific configuration parameters
        """
        self.config = config or {}
        self._setup()

    def _setup(self) -> None:
        """
        Setup hook for subclasses to initialize parameters.
        Override this instead of __init__ for custom initialization.
        """
        pass

    @abstractmethod
    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute the reward value for this component.

        This method should return an unweighted reward value.
        The weight will be applied by the RewardComposer.

        Args:
            state: State before action (may be empty on first step)
            action: Action taken
            next_state: State after action

        Returns:
            Unweighted reward value (typically in range [-1, 1] or similar)
        """
        pass

    def reset(self) -> None:
        """
        Reset component state at the beginning of an episode.
        Override if the component maintains internal state.
        """
        pass

    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get component-specific information for logging.

        Args:
            next_state: Current state after action

        Returns:
            Dictionary with component-specific metrics
        """
        return {}

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', weight={self.default_weight})"


class RewardComposer:
    """
    Combines multiple reward components into a single reward function.

    The composer applies weights to each component and sums them
    to produce the final reward.

    Example:
        composer = RewardComposer([
            (TrackingReward(), 1.0),
            (ObstacleAvoidanceReward(), 0.5),
            (EnergyReward(), 0.1),
        ])

        reward, info = composer.compute(state, action, next_state)
    """

    def __init__(
        self,
        components: Optional[List[tuple]] = None,
        normalize: bool = False
    ):
        """
        Initialize the reward composer.

        Args:
            components: List of (RewardComponent, weight) tuples
            normalize: If True, normalize weights to sum to 1
        """
        self.components: List[tuple] = []  # (component, weight)
        self.normalize = normalize

        if components:
            for item in components:
                if isinstance(item, tuple):
                    component, weight = item
                else:
                    component = item
                    weight = item.default_weight
                self.add_component(component, weight)

    def add_component(
        self,
        component: RewardComponent,
        weight: Optional[float] = None
    ) -> 'RewardComposer':
        """
        Add a reward component.

        Args:
            component: The reward component to add
            weight: Weight for this component (uses default if None)

        Returns:
            Self for method chaining
        """
        if weight is None:
            weight = component.default_weight
        self.components.append((component, weight))
        return self

    def remove_component(self, name: str) -> 'RewardComposer':
        """
        Remove a component by name.

        Args:
            name: Name of the component to remove

        Returns:
            Self for method chaining
        """
        self.components = [
            (c, w) for c, w in self.components if c.name != name
        ]
        return self

    def set_weight(self, name: str, weight: float) -> 'RewardComposer':
        """
        Set the weight for a component.

        Args:
            name: Name of the component
            weight: New weight value

        Returns:
            Self for method chaining
        """
        for i, (component, _) in enumerate(self.components):
            if component.name == name:
                self.components[i] = (component, weight)
                break
        return self

    def get_weights(self) -> Dict[str, float]:
        """Get current weights for all components."""
        weights = {}
        total = sum(w for _, w in self.components) if self.normalize else 1.0
        for component, weight in self.components:
            weights[component.name] = weight / total if self.normalize else weight
        return weights

    def reset(self) -> None:
        """Reset all components."""
        for component, _ in self.components:
            component.reset()

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> tuple:
        """
        Compute the combined reward from all components.

        Args:
            state: State before action
            action: Action taken
            next_state: State after action

        Returns:
            Tuple of (total_reward, info_dict)
            info_dict contains:
                - 'reward_components': individual component rewards
                - 'reward_weighted': individual weighted rewards
                - per-component info from get_info()
        """
        total_reward = 0.0
        reward_components = {}
        reward_weighted = {}
        component_info = {}

        # Compute normalization factor
        weight_sum = sum(w for _, w in self.components) if self.normalize else 1.0

        for component, weight in self.components:
            # Compute raw reward
            raw_reward = component.compute(state, action, next_state)

            # Apply weight (and normalization if enabled)
            effective_weight = weight / weight_sum if self.normalize else weight
            weighted_reward = effective_weight * raw_reward

            # Store results
            reward_components[component.name] = raw_reward
            reward_weighted[component.name] = weighted_reward
            total_reward += weighted_reward

            # Get component-specific info
            info = component.get_info(next_state)
            if info:
                component_info[component.name] = info

        info = {
            'reward_components': reward_components,
            'reward_weighted': reward_weighted,
            'component_info': component_info,
        }

        return total_reward, info

    def __len__(self) -> int:
        return len(self.components)

    def __repr__(self) -> str:
        comp_strs = [f"{c.name}:{w:.2f}" for c, w in self.components]
        return f"RewardComposer([{', '.join(comp_strs)}])"


class CostComponent(RewardComponent):
    """
    Base class for cost components used in Safe RL.

    Cost components compute constraint violation costs rather than rewards.
    They return positive values when constraints are violated.

    The key difference from RewardComponent:
    - Rewards: higher is better (maximize)
    - Costs: lower is better (minimize), 0 means no violation
    """

    # Cost threshold for constraint (used by Safe RL algorithms)
    cost_limit: float = 0.0

    @abstractmethod
    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute the cost value for this component.

        Returns:
            Cost value (0 = no violation, >0 = violation severity)
        """
        pass

    def is_violated(self, next_state: Dict[str, Any]) -> bool:
        """
        Check if the constraint is currently violated.

        Args:
            next_state: Current state

        Returns:
            True if constraint is violated
        """
        return False


class CostComposer:
    """
    Combines multiple cost components for Safe RL.

    Similar to RewardComposer but for constraint costs.
    """

    def __init__(self, components: Optional[List[CostComponent]] = None):
        """
        Initialize the cost composer.

        Args:
            components: List of cost components
        """
        self.components: List[CostComponent] = components or []

    def add_component(self, component: CostComponent) -> 'CostComposer':
        """Add a cost component."""
        self.components.append(component)
        return self

    def reset(self) -> None:
        """Reset all components."""
        for component in self.components:
            component.reset()

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> tuple:
        """
        Compute the combined cost from all components.

        Returns:
            Tuple of (total_cost, info_dict)
        """
        total_cost = 0.0
        cost_components = {}
        violations = {}

        for component in self.components:
            cost = component.compute(state, action, next_state)
            cost_components[component.name] = cost
            violations[component.name] = component.is_violated(next_state)
            total_cost += cost

        info = {
            'cost_components': cost_components,
            'violations': violations,
            'any_violation': any(violations.values()),
            'violation_count': sum(violations.values()),
        }

        return total_cost, info

    def __len__(self) -> int:
        return len(self.components)
