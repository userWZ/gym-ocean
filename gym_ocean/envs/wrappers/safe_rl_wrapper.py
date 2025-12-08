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
    safe_env = SafeRLWrapper(env, cost_limit=25.0)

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

    Cost components (computed by environment's _compute_cost method):
        - collision: Cost for collisions (1.0 if collided, 0 otherwise)
        - velocity: Cost for exceeding velocity limits
        - attitude: Cost for exceeding attitude limits

    Attributes:
        cost_limit: Maximum allowed cumulative cost per episode
        episode_cost: Cumulative cost in current episode
    """

    def __init__(
        self,
        env: gym.Env,
        cost_limit: float = 25.0,
    ):
        """
        Initialize the Safe RL wrapper.

        Args:
            env: Base Gymnasium environment (must have _compute_cost method)
            cost_limit: Maximum allowed cumulative cost per episode
        """
        super().__init__(env)

        self.cost_limit = cost_limit

        # Episode tracking
        self.episode_cost = 0.0
        self._step_count = 0
        
        # 缓存 state_dict 用于 cost 计算
        self._last_state_dict: Dict[str, Any] = {}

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
        self._last_state_dict = {}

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

        # Compute cost using environment's method
        if hasattr(self.env, '_compute_cost'):
            cost, cost_info = self.env._compute_cost(state_dict, action)
        elif hasattr(self.env, 'unwrapped') and hasattr(self.env.unwrapped, '_compute_cost'):
            cost, cost_info = self.env.unwrapped._compute_cost(state_dict, action)
        else:
            # Fallback: simple collision cost
            cost = 1.0 if state_dict.get('collided', False) else 0.0
            cost_info = {'collision': cost, 'total': cost}

        # Track cumulative cost
        self.episode_cost += cost

        # Check if cost limit exceeded
        cost_limit_exceeded = self.episode_cost > self.cost_limit

        # Update info
        info['cost'] = cost
        info['costs'] = cost_info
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

        # Try to get vehicle state from env
        env = self.env.unwrapped if hasattr(self.env, 'unwrapped') else self.env
        if hasattr(env, 'vehicle'):
            state_dict['velocity'] = env.vehicle.velocity
            state_dict['attitude'] = env.vehicle.attitude
            state_dict['position'] = env.vehicle.position

        return state_dict

    def get_cost_info(self) -> Dict[str, Any]:
        """Get current cost information."""
        return {
            'episode_cost': self.episode_cost,
            'cost_limit': self.cost_limit,
            'cost_limit_exceeded': self.episode_cost > self.cost_limit,
            'step_count': self._step_count,
        }


def wrap_safe_rl(
    env: gym.Env,
    cost_limit: float = 25.0,
    **kwargs
) -> SafeRLWrapper:
    """
    Convenience function to wrap an environment for Safe RL.

    Args:
        env: Base Gymnasium environment
        cost_limit: Maximum allowed cumulative cost per episode
        **kwargs: Additional arguments passed to SafeRLWrapper

    Returns:
        SafeRLWrapper instance

    Example:
        from gym_ocean import AUVEnv
        from gym_ocean.envs.wrappers import wrap_safe_rl

        env = AUVEnv(task='path_following')
        safe_env = wrap_safe_rl(env, cost_limit=25.0)
    """
    return SafeRLWrapper(env, cost_limit=cost_limit, **kwargs)
