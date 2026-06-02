"""
Safe RL Wrapper for adding cost constraints to environments.

This wrapper adds cost computation to any Gymnasium environment,
making it compatible with Safe RL algorithms like CPO, PPO-Lagrangian, etc.

Design Philosophy (OmniSafe-inspired):
    1. Wrapper pattern: Decouple Safe RL from task implementation
    2. Use BaseAUVEnv._compute_cost() for constraint evaluation
    3. Constraints are INDEPENDENT of task rewards:
       - Collision avoidance (distance to obstacles)
       - Velocity limits (from AUV config)
       - Attitude limits (from AUV config)
       - Energy constraints (optional)
    4. Safe RL should be tested in environments WITH obstacles (Stage 4-5)
    5. Physical limits (max_speed, max_roll, etc.) are read from AUV config

Example:
    from gym_ocean.envs import TerrainFollowingEnv
    from gym_ocean.envs.wrappers import SafeRLWrapper

    # Create base environment (with obstacles!)
    env = TerrainFollowingEnv(env_config=config)
    
    # Wrap with Safe RL costs (physical limits auto-detected from AUV)
    safe_env = SafeRLWrapper(env, cost_limit=25.0)

    obs, info = safe_env.reset()
    obs, reward, terminated, truncated, info = safe_env.step(action)
    cost = info['cost']  # Single step cost
    costs = info['costs']  # Cost breakdown
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np


@dataclass
class ConstraintConfig:
    """Configuration for safety constraints.
    
    These constraints are INDEPENDENT of task objectives:
    - collision: Distance to obstacles (only relevant when obstacles exist!)
    - velocity: Speed limits for operational safety (from AUV config)
    - attitude: Roll/pitch limits for stability (from AUV config)
    - energy: Power consumption limits (optional)
    
    Physical limits (max_linear_velocity, max_roll, max_pitch) can be:
    1. Explicitly set in this config
    2. Auto-detected from AUV config (if set to None or 'auto')
    
    AUV Config Mapping:
        - NTNUConfig: U_max, rudder_max, elevator_max
        - Remus100Config: max_rpm → ~2.5 m/s, max_rudder, max_stern_plane
    """
    # Collision avoidance (Safe RL specific, not in AUV config)
    safety_distance: float = 5.0      # Start penalizing at this distance (m)
    critical_distance: float = 2.0    # Heavy penalty below this (m)
    collision_cost: float = 10.0      # Cost for collision event
    
    # Velocity limits (can be auto-detected from AUV config)
    # Set to None to auto-detect from AUV config
    max_linear_velocity: Optional[float] = None   # m/s, auto: AUV.U_max or 2.5
    max_angular_velocity: Optional[float] = None  # rad/s, auto: 0.5
    
    # Attitude limits (can be auto-detected from AUV config)
    # Set to None to auto-detect from AUV config
    max_roll: Optional[float] = None    # rad, auto: from task_config or 1.05 (~60°)
    max_pitch: Optional[float] = None   # rad, auto: from task_config or 1.22 (~70°)
    
    # Energy (optional)
    enable_energy_constraint: bool = False
    max_power: Optional[float] = None   # W, auto: from AUV config
    energy_budget: float = 50000.0      # J
    
    # Cost weights for combining constraints
    weights: Dict[str, float] = field(default_factory=lambda: {
        'collision': 1.0,
        'velocity': 0.3,
        'attitude': 0.3,
        'energy': 0.1,
    })
    
    # Which constraints to enable
    enabled_constraints: List[str] = field(default_factory=lambda: [
        'collision', 'velocity', 'attitude'
    ])
    
    def apply_auv_defaults(self, env: gym.Env) -> 'ConstraintConfig':
        """
        Apply default values from AUV config where not explicitly set.
        
        This method reads physical limits from the AUV configuration
        and fills in any None values in this config.
        
        Args:
            env: The environment (should have vehicle attribute)
            
        Returns:
            Self with defaults applied
        """
        # Get unwrapped environment
        env_unwrapped = env.unwrapped if hasattr(env, 'unwrapped') else env
        
        # Get vehicle config
        vehicle_config = None
        if hasattr(env_unwrapped, 'vehicle') and hasattr(env_unwrapped.vehicle, 'config'):
            vehicle_config = env_unwrapped.vehicle.config
        
        # Get task config for attitude limits
        task_config = None
        if hasattr(env_unwrapped, '_task_config'):
            task_config = env_unwrapped._task_config
        
        # Apply velocity defaults
        if self.max_linear_velocity is None:
            if vehicle_config and hasattr(vehicle_config, 'U_max'):
                # NTNU config has U_max
                self.max_linear_velocity = vehicle_config.U_max
            elif vehicle_config and hasattr(vehicle_config, 'max_rpm'):
                # Remus100: max_rpm 1525 → ~2.5 m/s
                self.max_linear_velocity = 2.5
            else:
                self.max_linear_velocity = 2.5  # Safe default
        
        if self.max_angular_velocity is None:
            # Default angular velocity limit
            self.max_angular_velocity = 0.5
        
        # Apply attitude defaults
        if self.max_roll is None:
            if task_config and hasattr(task_config, 'max_roll'):
                self.max_roll = task_config.max_roll
            else:
                self.max_roll = 1.05  # ~60 degrees

        if self.max_pitch is None:
            if task_config and hasattr(task_config, 'max_pitch'):
                self.max_pitch = task_config.max_pitch
            else:
                self.max_pitch = 1.22  # ~70 degrees
        
        # Apply energy defaults
        if self.max_power is None:
            if vehicle_config and hasattr(vehicle_config, 'base_power'):
                # Remus100 has base_power
                self.max_power = vehicle_config.base_power * 10  # 10x base as limit
            else:
                self.max_power = 200.0
        
        return self


class SafeRLWrapper(gym.Wrapper):
    """
    Wrapper that adds Safe RL cost computation to an environment.

    This allows using any gym-ocean environment with Safe RL algorithms
    by computing constraint violation costs.

    Key Design Principles:
        1. Constraints are INDEPENDENT of task rewards
        2. Use environment's _compute_cost() method if available
        3. Fallback to ConstraintConfig-based computation
        4. Only meaningful in environments WITH obstacles (Stage 4-5)

    Attributes:
        cost_limit: Maximum allowed cumulative cost per episode
        episode_cost: Cumulative cost in current episode
        constraint_config: Configuration for constraint parameters
    """

    def __init__(
        self,
        env: gym.Env,
        cost_limit: float = 25.0,
        constraint_config: Optional[ConstraintConfig] = None,
        use_env_cost_fn: bool = True,
        auto_detect_limits: bool = True,
    ):
        """
        Initialize the Safe RL wrapper.

        Args:
            env: Base Gymnasium environment (should have obstacles for meaningful constraints!)
            cost_limit: Maximum allowed cumulative cost per episode
            constraint_config: Custom constraint configuration (optional)
            use_env_cost_fn: Whether to use env._compute_cost() if available
            auto_detect_limits: Whether to auto-detect physical limits from AUV config
        """
        super().__init__(env)

        self.cost_limit = cost_limit
        self.constraint_config = constraint_config or ConstraintConfig()
        self.use_env_cost_fn = use_env_cost_fn
        
        # Auto-detect physical limits from AUV config
        if auto_detect_limits:
            self.constraint_config.apply_auv_defaults(env)

        # Episode tracking
        self.episode_cost = 0.0
        self._step_count = 0
        self._collision_count = 0
        self._violation_counts: Dict[str, int] = {}
        
        # Cache for state information
        self._last_action: Optional[np.ndarray] = None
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
        self._collision_count = 0
        self._violation_counts = {name: 0 for name in self._enabled_constraint_names()}
        self._last_action = None
        self._last_state_dict = {}

        # Add Safe RL info
        info['cost'] = 0.0
        info['costs'] = {}
        info.setdefault('cost_terms', self._empty_cost_terms())
        info['cost_limit'] = self.cost_limit
        info['constraint'] = self._empty_constraint_info()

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
            - 'constraint': Detailed constraint information (dict)
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1
        self._last_action = action.copy()

        # Compute cost
        cost, cost_breakdown, constraint_info = self._compute_cost(info, action)

        # Track cumulative cost
        self.episode_cost += cost

        # Track violations
        for name, violated in constraint_info.get('violations', {}).items():
            if violated:
                self._violation_counts[name] = self._violation_counts.get(name, 0) + 1
        
        if info.get('collision', {}).get('collided', False):
            self._collision_count += 1

        # Check if cost limit exceeded
        cost_limit_exceeded = self.episode_cost > self.cost_limit

        # Update info
        info['cost'] = cost
        info['cost_terms'] = cost_breakdown
        info['costs'] = cost_breakdown.get('components', cost_breakdown)
        info['episode_cost'] = self.episode_cost
        info['cost_limit'] = self.cost_limit
        info['cost_limit_exceeded'] = cost_limit_exceeded
        info['constraint'] = constraint_info
        
        # Add episode summary on termination
        if terminated or truncated:
            info['safe_rl_episode'] = {
                'episode_cost': self.episode_cost,
                'cost_limit': self.cost_limit,
                'cost_limit_exceeded': cost_limit_exceeded,
                'collision_count': self._collision_count,
                'violation_counts': self._violation_counts.copy(),
                'constraint_satisfaction_rate': self._compute_csr(),
            }

        return obs, reward, terminated, truncated, info

    def _compute_cost(
        self,
        info: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float], Dict[str, Any]]:
        """
        Compute constraint cost.

        First tries to use environment's _compute_cost() method,
        then falls back to wrapper-based computation.
        """
        # Try to use environment's cost function
        if self.use_env_cost_fn:
            env_unwrapped = self.env.unwrapped if hasattr(self.env, 'unwrapped') else self.env
            if hasattr(env_unwrapped, '_compute_cost'):
                state_dict = self._extract_state_dict(info)
                total_cost, cost_info = env_unwrapped._compute_cost(state_dict, action)
                
                # Build constraint info from cost_info
                constraint_info = self._build_constraint_info_from_env(cost_info, info)
                return total_cost, cost_info, constraint_info

        # Fallback: compute costs using wrapper logic
        return self._compute_cost_fallback(info, action)

    def _compute_cost_fallback(
        self,
        info: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float], Dict[str, Any]]:
        """
        Compute cost using wrapper's constraint configuration.
        
        This is the fallback when environment doesn't have _compute_cost().
        """
        cfg = self.constraint_config
        cost_breakdown: Dict[str, float] = {}
        constraint_info: Dict[str, Any] = {
            'violations': {},
            'values': {},
            'thresholds': {},
        }

        total_cost = 0.0

        # 1. Collision constraint
        if 'collision' in cfg.enabled_constraints:
            collision = info.get('collision', {})
            collided = collision.get('collided', False)
            closest_distance = collision.get('closest_distance', float('inf'))
            
            if collided:
                collision_cost = cfg.collision_cost
            elif closest_distance < cfg.safety_distance:
                # Smooth penalty as distance decreases
                if closest_distance >= cfg.critical_distance:
                    collision_cost = cfg.safety_distance - closest_distance
                else:
                    collision_cost = (cfg.safety_distance - closest_distance + 
                                     10.0 * np.exp(-closest_distance))
            else:
                collision_cost = 0.0
            
            cost_breakdown['collision'] = collision_cost
            constraint_info['violations']['collision'] = closest_distance < cfg.safety_distance
            constraint_info['values']['collision'] = closest_distance
            constraint_info['thresholds']['collision'] = cfg.safety_distance
            
            total_cost += cfg.weights.get('collision', 1.0) * collision_cost

        # 2. Velocity constraint
        if 'velocity' in cfg.enabled_constraints:
            env_unwrapped = self.env.unwrapped if hasattr(self.env, 'unwrapped') else self.env
            if hasattr(env_unwrapped, 'vehicle'):
                linear_vel = np.linalg.norm(env_unwrapped.vehicle.relative_velocity)
                angular_vel = np.linalg.norm(env_unwrapped.vehicle.angular_velocity)
                
                velocity_cost = (max(0, linear_vel - cfg.max_linear_velocity) + 
                                max(0, angular_vel - cfg.max_angular_velocity))
                
                cost_breakdown['velocity'] = velocity_cost
                constraint_info['violations']['velocity'] = (
                    linear_vel > cfg.max_linear_velocity or 
                    angular_vel > cfg.max_angular_velocity
                )
                constraint_info['values']['velocity'] = {
                    'linear': linear_vel,
                    'angular': angular_vel
                }
                constraint_info['thresholds']['velocity'] = {
                    'max_linear': cfg.max_linear_velocity,
                    'max_angular': cfg.max_angular_velocity
                }
                
                total_cost += cfg.weights.get('velocity', 0.5) * velocity_cost

        # 3. Attitude constraint
        if 'attitude' in cfg.enabled_constraints:
            env_unwrapped = self.env.unwrapped if hasattr(self.env, 'unwrapped') else self.env
            if hasattr(env_unwrapped, 'vehicle'):
                roll = abs(env_unwrapped.vehicle.roll)
                pitch = abs(env_unwrapped.vehicle.pitch)
                
                attitude_cost = (max(0, roll - cfg.max_roll) + 
                                max(0, pitch - cfg.max_pitch))
                
                cost_breakdown['attitude'] = attitude_cost
                constraint_info['violations']['attitude'] = (
                    roll > cfg.max_roll or pitch > cfg.max_pitch
                )
                constraint_info['values']['attitude'] = {'roll': roll, 'pitch': pitch}
                constraint_info['thresholds']['attitude'] = {
                    'max_roll': cfg.max_roll,
                    'max_pitch': cfg.max_pitch
                }
                
                total_cost += cfg.weights.get('attitude', 0.5) * attitude_cost

        # 4. Energy constraint (optional)
        if 'energy' in cfg.enabled_constraints and cfg.enable_energy_constraint:
            env_unwrapped = self.env.unwrapped if hasattr(self.env, 'unwrapped') else self.env
            if hasattr(env_unwrapped, 'energy_monitor') and env_unwrapped.energy_monitor:
                monitor = env_unwrapped.energy_monitor
                current_power = monitor.get_current_power()
                total_energy = monitor.get_total_energy()
                
                energy_cost = (max(0, current_power - cfg.max_power) * 1.0 +
                              max(0, total_energy - cfg.energy_budget) * 0.01)
                
                cost_breakdown['energy'] = energy_cost
                constraint_info['violations']['energy'] = (
                    current_power > cfg.max_power or total_energy > cfg.energy_budget
                )
                constraint_info['values']['energy'] = {
                    'power': current_power,
                    'total': total_energy
                }
                constraint_info['thresholds']['energy'] = {
                    'max_power': cfg.max_power,
                    'budget': cfg.energy_budget
                }
                
                total_cost += cfg.weights.get('energy', 0.1) * energy_cost

        cost_breakdown['total'] = total_cost
        constraint_info['total_cost'] = total_cost
        constraint_info['any_violation'] = any(constraint_info['violations'].values())
        constraint_info['hard_violation'] = constraint_info['any_violation']
        constraint_info['soft_violation'] = False

        cost_terms = {
            'components': cost_breakdown,
            'normalized_components': dict(cost_breakdown),
            'total': float(total_cost),
            'any_violation': bool(constraint_info['any_violation']),
            'violation_count': int(sum(bool(v) for v in constraint_info['violations'].values())),
            'values': dict(constraint_info['values']),
            'thresholds': dict(constraint_info['thresholds']),
            'violations': dict(constraint_info['violations']),
            'limits': {},
            'priorities': {},
            'hard_violation': bool(constraint_info['hard_violation']),
            'soft_violation': bool(constraint_info['soft_violation']),
        }
        return total_cost, cost_terms, constraint_info

    def _extract_state_dict(self, info: Dict[str, Any]) -> Dict[str, Any]:
        """Extract state information needed for cost computation."""
        state_dict = {}

        collision = info.get('collision', {})
        state_dict['collided'] = collision.get('collided', False)
        state_dict['closest_obstacle_distance'] = collision.get('closest_distance', float('inf'))
        state_dict['min_obstacle_clearance'] = collision.get(
            'min_obstacle_clearance', collision.get('closest_distance', float('inf')))
        state_dict['seafloor_collision'] = collision.get('seafloor_collision', False)
        state_dict['seafloor_clearance'] = collision.get('seafloor_clearance', float('inf'))

        # From waypoint info
        task_metrics = info.get('task_metrics', {})
        waypoint_info = task_metrics.get('waypoints', {})
        state_dict['goal_distance'] = waypoint_info.get('goal_distance', 0.0)
        state_dict.update({
            key: value for key, value in task_metrics.items()
            if key in {
                'depth_error', 'contact_speed', 'in_dock_zone',
                'in_docking_zone', 'docking_distance',
                'docking_alignment', 'out_of_bounds',
            }
        })

        # Vehicle state
        env = self.env.unwrapped if hasattr(self.env, 'unwrapped') else self.env
        if hasattr(env, 'vehicle'):
            state_dict['velocity'] = env.vehicle.velocity
            state_dict['attitude'] = env.vehicle.attitude
            state_dict['position'] = env.vehicle.position

        return state_dict

    def _build_constraint_info_from_env(
        self,
        cost_info: Dict[str, Any],
        info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Build constraint info from environment's cost computation result."""
        constraint_info = {
            'violations': cost_info.get('violations', {}),
            'values': cost_info.get('values', {}),
            'thresholds': cost_info.get('thresholds', {}),
            'normalized_components': cost_info.get('normalized_components', {}),
            'limits': cost_info.get('limits', {}),
            'priorities': cost_info.get('priorities', {}),
            'total_cost': cost_info.get('total', 0.0),
            'any_violation': cost_info.get('any_violation', False),
            'hard_violation': cost_info.get('hard_violation', False),
            'soft_violation': cost_info.get('soft_violation', False),
        }
        
        collision = info.get('collision', {})
        if 'collision' not in constraint_info['values']:
            constraint_info['values']['collision'] = collision.get('closest_distance', float('inf'))
        
        return constraint_info

    def _empty_constraint_info(self) -> Dict[str, Any]:
        """Return empty constraint info structure."""
        return {
            'violations': {},
            'values': {},
            'thresholds': {},
            'normalized_components': {},
            'limits': {},
            'priorities': {},
            'total_cost': 0.0,
            'any_violation': False,
            'hard_violation': False,
            'soft_violation': False,
        }

    def _empty_cost_terms(self) -> Dict[str, Any]:
        """Return the standard cost_terms schema with zero values."""
        return {
            'components': {},
            'normalized_components': {},
            'total': 0.0,
            'any_violation': False,
            'violation_count': 0,
            'values': {},
            'thresholds': {},
            'violations': {},
            'limits': {},
            'priorities': {},
            'hard_violation': False,
            'soft_violation': False,
        }

    def _compute_csr(self) -> float:
        """Compute Constraint Satisfaction Rate for the episode."""
        if self._step_count == 0:
            return 1.0
        
        total_violations = sum(self._violation_counts.values())
        enabled = self._enabled_constraint_names()
        n_constraints = len(enabled)
        
        if n_constraints == 0:
            return 1.0
        
        # CSR = 1 - (violation_steps / total_steps) per constraint, averaged
        csr_per_constraint = []
        for name in enabled:
            violations = self._violation_counts.get(name, 0)
            csr_per_constraint.append(1.0 - violations / self._step_count)
        
        return np.mean(csr_per_constraint)

    def _enabled_constraint_names(self) -> List[str]:
        env = self.env.unwrapped if hasattr(self.env, 'unwrapped') else self.env
        env_config = getattr(env, 'env_config', None)
        constraints = getattr(env_config, 'constraints', None)
        if constraints is not None and hasattr(constraints, 'enabled'):
            return list(constraints.enabled)
        return list(self.constraint_config.enabled_constraints)

    def get_cost_info(self) -> Dict[str, Any]:
        """Get current cost information."""
        return {
            'episode_cost': self.episode_cost,
            'cost_limit': self.cost_limit,
            'cost_limit_exceeded': self.episode_cost > self.cost_limit,
            'step_count': self._step_count,
            'collision_count': self._collision_count,
            'violation_counts': self._violation_counts.copy(),
            'csr': self._compute_csr(),
        }


def wrap_safe_rl(
    env: gym.Env,
    cost_limit: float = 25.0,
    constraint_config: Optional[ConstraintConfig] = None,
    **kwargs
) -> SafeRLWrapper:
    """
    Convenience function to wrap an environment for Safe RL.

    IMPORTANT: For meaningful Safe RL experiments, use environments WITH obstacles
    (e.g., ``terrain_following/safe_rl/stage4_obstacles``).

    Args:
        env: Base Gymnasium environment
        cost_limit: Maximum allowed cumulative cost per episode
        constraint_config: Custom constraint configuration
        **kwargs: Additional arguments passed to SafeRLWrapper

    Returns:
        SafeRLWrapper instance

    Example:
        from gym_ocean.envs import TerrainFollowingEnv
        from gym_ocean.envs.wrappers import wrap_safe_rl
        from gym_ocean.config import Config

        # Stage 4 config with obstacles
        config = Config.from_yaml('terrain_following/safe_rl/stage4_obstacles')
        env = TerrainFollowingEnv(env_config=config)
        safe_env = wrap_safe_rl(env, cost_limit=25.0)
    """
    return SafeRLWrapper(env, cost_limit=cost_limit, constraint_config=constraint_config, **kwargs)
