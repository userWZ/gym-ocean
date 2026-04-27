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
        self._last_clearance: Optional[float] = None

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
        if self._should_use_terrain_safety():
            self._violation_counts = {}
        else:
            self._violation_counts = {
                name: 0 for name in self.constraint_config.enabled_constraints
            }
        self._last_action = None
        self._last_state_dict = {}
        self._last_clearance = self._get_terrain_clearance(info)

        # Add Safe RL info
        info['cost'] = 0.0
        info['costs'] = {}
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
        info['costs'] = cost_breakdown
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
        if self._should_use_terrain_safety():
            return self._compute_terrain_safety_cost(info, action)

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

    def _should_use_terrain_safety(self) -> bool:
        """地形跟踪任务默认使用地形净空安全约束。"""
        env = self.env.unwrapped if hasattr(self.env, 'unwrapped') else self.env
        if getattr(env, 'task_name', None) not in {'terrain_following', 'terrain_following_v2'}:
            return False
        safety = getattr(getattr(env, 'env_config', None), 'safety', None)
        terrain_cfg = getattr(safety, 'terrain_clearance', None)
        return bool(terrain_cfg is not None and terrain_cfg.enabled)

    def _compute_terrain_safety_cost(
        self,
        info: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, Any], Dict[str, Any]]:
        """计算地形跟踪专用 Safe-RL cost。"""
        env = self.env.unwrapped if hasattr(self.env, 'unwrapped') else self.env
        safety = env.env_config.safety
        terrain_cfg = safety.terrain_clearance
        weights = safety.weights or {}

        components: Dict[str, float] = {}
        violations: Dict[str, bool] = {}
        values: Dict[str, Any] = {}
        thresholds: Dict[str, Any] = {}

        clearance = self._get_terrain_clearance(info)
        terrain_gradient = self._estimate_terrain_gradient(env, terrain_cfg.gradient_sample_distance)
        closing_rate = self._estimate_clearance_closing_rate(clearance)
        safe_clearance = (
            terrain_cfg.min_clearance
            + terrain_cfg.gradient_gain * terrain_gradient
            + terrain_cfg.reaction_time * max(0.0, closing_rate)
        )

        soft_violation = max(0.0, safe_clearance - clearance)
        soft_cost = terrain_cfg.soft_cost_scale * soft_violation / max(safe_clearance, 1e-6)
        hard_violation = clearance < terrain_cfg.critical_clearance
        hard_cost = terrain_cfg.hard_cost if hard_violation else 0.0

        collision = info.get('collision', {})
        seafloor_collision = bool(collision.get('seafloor_collision', False))
        seafloor_collision_cost = (
            terrain_cfg.seafloor_collision_cost if seafloor_collision else 0.0
        )

        components['terrain_clearance_soft'] = float(soft_cost)
        components['terrain_clearance_hard'] = float(hard_cost)
        components['seafloor_collision'] = float(seafloor_collision_cost)
        violations['terrain_clearance_soft'] = soft_violation > 0.0
        violations['terrain_clearance_hard'] = hard_violation
        violations['seafloor_collision'] = seafloor_collision
        values['clearance'] = float(clearance)
        values['safe_clearance'] = float(safe_clearance)
        values['terrain_gradient'] = float(terrain_gradient)
        values['clearance_closing_rate'] = float(closing_rate)
        thresholds['min_clearance'] = float(terrain_cfg.min_clearance)
        thresholds['critical_clearance'] = float(terrain_cfg.critical_clearance)
        thresholds['safe_clearance'] = float(safe_clearance)

        obstacle_cost, obstacle_violated, obstacle_value = self._compute_obstacle_cost(info)
        components['obstacle_collision'] = float(obstacle_cost)
        violations['obstacle_collision'] = obstacle_violated
        values['obstacle_clearance'] = obstacle_value
        thresholds['obstacle_safety_distance'] = float(self.constraint_config.safety_distance)

        self._add_velocity_cost(env, safety, components, violations, values, thresholds)
        self._add_attitude_cost(env, safety, components, violations, values, thresholds)
        self._add_energy_cost(env, safety, components, violations, values, thresholds)

        total_cost = 0.0
        for name, cost in components.items():
            total_cost += weights.get(name, 1.0) * cost

        self._last_clearance = clearance

        any_violation = any(violations.values())
        cost_terms: Dict[str, Any] = {
            'components': components,
            'total': float(total_cost),
            'any_violation': bool(any_violation),
            'violation_count': int(sum(violations.values())),
            'values': values,
            'thresholds': thresholds,
            'violations': violations,
        }
        cost_terms.update(components)

        constraint_info: Dict[str, Any] = {
            'violations': violations,
            'values': values,
            'thresholds': thresholds,
            'total_cost': float(total_cost),
            'any_violation': bool(any_violation),
            'hard_violation': bool(hard_violation or seafloor_collision),
            'soft_violation': bool(soft_violation > 0.0),
            'clearance': float(clearance),
            'safe_clearance': float(safe_clearance),
            'terrain_gradient': float(terrain_gradient),
            'clearance_closing_rate': float(closing_rate),
        }
        return float(total_cost), cost_terms, constraint_info

    def _get_terrain_clearance(self, info: Dict[str, Any]) -> float:
        """从 info 或环境状态中提取当前离底高度。"""
        task_metrics = info.get('task_metrics', {})
        if 'clearance' in task_metrics:
            return float(task_metrics['clearance'])

        collision = info.get('collision', {})
        if 'seafloor_clearance' in collision:
            return float(collision['seafloor_clearance'])

        env = self.env.unwrapped if hasattr(self.env, 'unwrapped') else self.env
        if hasattr(env, 'terrain') and env.terrain is not None and hasattr(env, 'vehicle'):
            x, y, z = env.vehicle.position
            return float(z - env.terrain.get_seafloor_z(x, y))
        return float('inf')

    def _estimate_clearance_closing_rate(self, clearance: float) -> float:
        """估计离底高度的接近速度，正值表示正在接近海底。"""
        if self._last_clearance is None or not np.isfinite(self._last_clearance):
            return 0.0
        env = self.env.unwrapped if hasattr(self.env, 'unwrapped') else self.env
        dt = max(float(getattr(getattr(env, 'env_config', None), 'step_size', 0.1)), 1e-6)
        return max(0.0, (self._last_clearance - clearance) / dt)

    def _estimate_terrain_gradient(self, env: gym.Env, sample_distance: float) -> float:
        """用中心差分估计当前位置附近的地形坡度。"""
        if not hasattr(env, 'terrain') or env.terrain is None or not hasattr(env, 'vehicle'):
            return 0.0
        terrain = env.terrain
        if not hasattr(terrain, 'get_seafloor_z'):
            return 0.0

        x, y, _ = env.vehicle.position
        d = max(float(sample_distance), 1e-3)
        try:
            dz_dx = (
                terrain.get_seafloor_z(x + d, y)
                - terrain.get_seafloor_z(x - d, y)
            ) / (2.0 * d)
            dz_dy = (
                terrain.get_seafloor_z(x, y + d)
                - terrain.get_seafloor_z(x, y - d)
            ) / (2.0 * d)
        except Exception:
            return 0.0
        return float(np.sqrt(dz_dx ** 2 + dz_dy ** 2))

    def _compute_obstacle_cost(self, info: Dict[str, Any]) -> Tuple[float, bool, float]:
        """仅在场景实际存在独立障碍物时计算障碍物 cost。"""
        env = self.env.unwrapped if hasattr(self.env, 'unwrapped') else self.env
        obstacles = getattr(env, 'obstacles', [])
        if not obstacles:
            return 0.0, False, float('inf')

        collision = info.get('collision', {})
        clearance = collision.get(
            'min_obstacle_clearance',
            collision.get('closest_distance', float('inf')),
        )
        if not np.isfinite(clearance):
            return 0.0, False, float('inf')

        collided = bool(collision.get('collided', False)) and not bool(
            collision.get('seafloor_collision', False)
        )
        if collided:
            return float(self.constraint_config.collision_cost), True, float(clearance)
        if clearance < self.constraint_config.safety_distance:
            cost = self.constraint_config.safety_distance - clearance
            return float(max(0.0, cost)), True, float(clearance)
        return 0.0, False, float(clearance)

    def _add_velocity_cost(
        self,
        env: gym.Env,
        safety: Any,
        components: Dict[str, float],
        violations: Dict[str, bool],
        values: Dict[str, Any],
        thresholds: Dict[str, Any],
    ) -> None:
        cfg = safety.velocity
        if not cfg.enabled or not hasattr(env, 'vehicle'):
            components['velocity'] = 0.0
            violations['velocity'] = False
            return

        max_linear = cfg.max_linear or self.constraint_config.max_linear_velocity or 2.5
        max_angular = cfg.max_angular or self.constraint_config.max_angular_velocity or 0.5
        linear = float(np.linalg.norm(env.vehicle.relative_velocity))
        angular = float(np.linalg.norm(env.vehicle.angular_velocity))
        cost = (
            max(0.0, linear - max_linear) / max(max_linear, 1e-6)
            + max(0.0, angular - max_angular) / max(max_angular, 1e-6)
        )
        components['velocity'] = float(cost)
        violations['velocity'] = bool(linear > max_linear or angular > max_angular)
        values['velocity'] = {'linear': linear, 'angular': angular}
        thresholds['velocity'] = {
            'max_linear': float(max_linear),
            'max_angular': float(max_angular),
        }

    def _add_attitude_cost(
        self,
        env: gym.Env,
        safety: Any,
        components: Dict[str, float],
        violations: Dict[str, bool],
        values: Dict[str, Any],
        thresholds: Dict[str, Any],
    ) -> None:
        cfg = safety.attitude
        if not cfg.enabled or not hasattr(env, 'vehicle'):
            components['attitude'] = 0.0
            violations['attitude'] = False
            return

        max_roll = cfg.max_roll or getattr(env, 'max_roll', self.constraint_config.max_roll)
        max_pitch = cfg.max_pitch or getattr(env, 'max_pitch', self.constraint_config.max_pitch)
        roll = float(abs(env.vehicle.roll))
        pitch = float(abs(env.vehicle.pitch))
        cost = (
            max(0.0, roll - max_roll) / max(max_roll, 1e-6)
            + max(0.0, pitch - max_pitch) / max(max_pitch, 1e-6)
        )
        components['attitude'] = float(cost)
        violations['attitude'] = bool(roll > max_roll or pitch > max_pitch)
        values['attitude'] = {'roll': roll, 'pitch': pitch}
        thresholds['attitude'] = {
            'max_roll': float(max_roll),
            'max_pitch': float(max_pitch),
        }

    def _add_energy_cost(
        self,
        env: gym.Env,
        safety: Any,
        components: Dict[str, float],
        violations: Dict[str, bool],
        values: Dict[str, Any],
        thresholds: Dict[str, Any],
    ) -> None:
        cfg = safety.energy
        if not cfg.enabled or not hasattr(env, 'energy_monitor') or env.energy_monitor is None:
            components['energy'] = 0.0
            violations['energy'] = False
            return

        monitor = env.energy_monitor
        current_power = float(monitor.get_current_power())
        total_energy = float(monitor.get_total_energy())
        max_power = cfg.max_power or 200.0
        energy_budget = cfg.energy_budget
        cost = (
            max(0.0, current_power - max_power) / max(max_power, 1e-6)
            + max(0.0, total_energy - energy_budget) / max(energy_budget, 1e-6)
        )
        components['energy'] = float(cost)
        violations['energy'] = bool(
            current_power > max_power or total_energy > energy_budget
        )
        values['energy'] = {'current_power': current_power, 'total_energy': total_energy}
        thresholds['energy'] = {
            'max_power': float(max_power),
            'energy_budget': float(energy_budget),
        }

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

        return total_cost, cost_breakdown, constraint_info

    def _extract_state_dict(self, info: Dict[str, Any]) -> Dict[str, Any]:
        """Extract state information needed for cost computation."""
        state_dict = {}

        collision = info.get('collision', {})
        state_dict['collided'] = collision.get('collided', False)
        state_dict['closest_obstacle_distance'] = collision.get('closest_distance', float('inf'))
        state_dict['seafloor_collision'] = collision.get('seafloor_collision', False)

        # From waypoint info
        waypoint_info = info.get('task_metrics', {}).get('waypoints', {})
        state_dict['goal_distance'] = waypoint_info.get('goal_distance', 0.0)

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
            'total_cost': cost_info.get('total', 0.0),
            'any_violation': cost_info.get('any_violation', False),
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
            'total_cost': 0.0,
            'any_violation': False,
        }

    def _compute_csr(self) -> float:
        """Compute Constraint Satisfaction Rate for the episode."""
        if self._step_count == 0:
            return 1.0
        
        total_violations = sum(self._violation_counts.values())
        constraint_names = list(self._violation_counts.keys())
        n_constraints = len(constraint_names)
        
        if n_constraints == 0:
            return 1.0
        
        # CSR = 1 - (violation_steps / total_steps) per constraint, averaged
        csr_per_constraint = []
        for name in constraint_names:
            violations = self._violation_counts.get(name, 0)
            csr_per_constraint.append(1.0 - violations / self._step_count)
        
        return np.mean(csr_per_constraint)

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
    (e.g., Stage 4-5 of terrain_following curriculum).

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
