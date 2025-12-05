"""
Safe RL Wrapper for adding cost constraints to environments.

This wrapper adds cost computation to any Gymnasium environment,
making it compatible with Safe RL algorithms like CPO, PPO-Lagrangian, etc.

Example:
    from gym_ocean import AUVEnv
    from gym_ocean.envs.wrappers import SafeRLWrapper

    # Basic environment
    env = AUVEnv(task='path_following')

    # Wrap with Safe RL costs
    safe_env = SafeRLWrapper(
        env,
        costs=['collision', 'velocity', 'attitude'],
        cost_limit=25.0,  # Per-episode cost limit
    )

    obs, info = safe_env.reset()
    obs, reward, terminated, truncated, info = safe_env.step(action)
    cost = info['cost']  # Single step cost
    costs = info['costs']  # Cost breakdown
"""

from typing import Any, Dict, List, Optional, Tuple
import gymnasium as gym
import numpy as np


class SafeRLWrapper(gym.Wrapper):
    """
    Wrapper that adds Safe RL cost computation to an environment.

    This allows using any gym-ocean environment with Safe RL algorithms
    by computing constraint violation costs.

    Available cost components:
        - 'collision': Cost for collisions (1.0 if collided, 0 otherwise)
        - 'velocity': Cost for exceeding velocity limits
        - 'attitude': Cost for exceeding attitude limits
        - 'depth': Cost for exceeding depth limits
        - 'energy': Cost for exceeding energy consumption rate

    Attributes:
        cost_limit: Maximum allowed cumulative cost per episode
        episode_cost: Cumulative cost in current episode
    """

    def __init__(
        self,
        env: gym.Env,
        costs: List[str] = None,
        cost_configs: Optional[Dict[str, Dict]] = None,
        cost_limit: float = 25.0,
    ):
        """
        Initialize the Safe RL wrapper.

        Args:
            env: Base Gymnasium environment
            costs: List of cost component names. Default: ['collision', 'velocity']
            cost_configs: Configuration for each cost component
            cost_limit: Maximum allowed cumulative cost per episode
        """
        super().__init__(env)

        self.costs_spec = costs or ['collision', 'velocity']
        self.cost_configs = cost_configs or {}
        self.cost_limit = cost_limit

        # Initialize cost composer
        self._init_cost_composer()

        # Episode tracking
        self.episode_cost = 0.0
        self._step_count = 0

    def _init_cost_composer(self):
        """Initialize the cost composer with specified components."""
        from gym_ocean.envs.rewards import create_cost_composer

        self.cost_composer = create_cost_composer(
            components=self.costs_spec,
            configs=self.cost_configs
        )

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment and cost tracking."""
        obs, info = self.env.reset(seed=seed, options=options)

        # Reset cost tracking
        self.episode_cost = 0.0
        self._step_count = 0
        self.cost_composer.reset()

        # Add Safe RL info
        info['cost'] = 0.0
        info['costs'] = {}
        info['cost_limit'] = self.cost_limit

        return obs, info

    def step(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Step environment and compute cost.

        Returns:
            obs, reward, terminated, truncated, info

        The info dict will contain:
            - 'cost': Step cost (float)
            - 'costs': Breakdown of cost components (dict)
            - 'episode_cost': Cumulative episode cost (float)
            - 'cost_limit': Cost limit (float)
            - 'cost_limit_exceeded': Whether limit was exceeded (bool)
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1

        # Build state dict for cost computation
        state_dict = self._extract_state_for_costs(info)

        # Compute cost
        cost, cost_info = self.cost_composer.compute({}, action, state_dict)

        # Track cumulative cost
        self.episode_cost += cost

        # Check if cost limit exceeded
        cost_limit_exceeded = self.episode_cost > self.cost_limit

        # Update info
        info['cost'] = cost
        info['costs'] = cost_info.get('cost_components', {})
        info['episode_cost'] = self.episode_cost
        info['cost_limit'] = self.cost_limit
        info['cost_limit_exceeded'] = cost_limit_exceeded

        return obs, reward, terminated, truncated, info

    def _extract_state_for_costs(self, info: Dict) -> Dict[str, Any]:
        """Extract state information needed for cost computation."""
        state_dict = {}

        # From collision info
        collision_info = info.get('collision', {})
        state_dict['collided'] = collision_info.get('collided', False)
        state_dict['closest_obstacle_distance'] = collision_info.get('closest_distance', float('inf'))
        state_dict['seafloor_collision'] = collision_info.get('seafloor_collision', False)

        # From waypoint info
        waypoint_info = info.get('waypoints', {})
        state_dict['goal_distance'] = waypoint_info.get('goal_distance', 0.0)

        # From task info
        task_info = info.get('task', {})
        state_dict.update(task_info)

        # Try to get vehicle state from env
        if hasattr(self.env, 'vehicle'):
            state_dict['velocity'] = self.env.vehicle.velocity
            state_dict['attitude'] = self.env.vehicle.attitude
            state_dict['position'] = self.env.vehicle.position

        if hasattr(self.env, 'unwrapped') and hasattr(self.env.unwrapped, 'vehicle'):
            vehicle = self.env.unwrapped.vehicle
            state_dict['velocity'] = vehicle.velocity
            state_dict['attitude'] = vehicle.attitude
            state_dict['position'] = vehicle.position

        return state_dict

    def get_cost_info(self) -> Dict[str, Any]:
        """Get current cost information."""
        return {
            'episode_cost': self.episode_cost,
            'cost_limit': self.cost_limit,
            'cost_limit_exceeded': self.episode_cost > self.cost_limit,
            'step_count': self._step_count,
        }

    @property
    def cost_components(self) -> List[str]:
        """Get list of active cost component names."""
        return self.costs_spec


def wrap_safe_rl(
    env: gym.Env,
    costs: List[str] = None,
    cost_limit: float = 25.0,
    **kwargs
) -> SafeRLWrapper:
    """
    Convenience function to wrap an environment for Safe RL.

    Args:
        env: Base Gymnasium environment
        costs: List of cost component names
        cost_limit: Maximum allowed cumulative cost per episode
        **kwargs: Additional arguments passed to SafeRLWrapper

    Returns:
        SafeRLWrapper instance

    Example:
        from gym_ocean import AUVEnv
        from gym_ocean.envs.wrappers import wrap_safe_rl

        env = AUVEnv(task='path_following')
        safe_env = wrap_safe_rl(env, costs=['collision', 'velocity'])
    """
    return SafeRLWrapper(env, costs=costs, cost_limit=cost_limit, **kwargs)
