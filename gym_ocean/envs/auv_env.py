"""
AUV Environment - Main Gymnasium environment class.

This environment provides:
- Flexible task specification via PrimaryTask
- Composable reward functions via RewardComposer
- Clean world specification via WorldConfig

For Safe RL support, wrap with SafeRLWrapper:
    from gym_ocean.envs.wrappers import SafeRLWrapper
    env = SafeRLWrapper(AUVEnv(...), costs=['collision', 'velocity'])
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import gymnasium as gym
import numpy as np

from ..core.base_env import BaseOceanEnv
from ..tasks import PrimaryTask, get_primary_task, PRIMARY_TASKS
from ..core.reward_component import RewardComposer
from ..core.world_config import WorldConfig, get_world_preset

from ..simulation import AnalyticalPhysicsEngine, EpisodeManager
from ..vehicles import Remus100, Remus100Config
from ..navigation import PathFollower, WaypointManager, TrajectoryTracker

from .components import (
    ObservationManager,
    SensorSystem,
    EnergyMonitor,
    ConstraintEvaluator,
)


# Default reward configurations for each task type
DEFAULT_REWARDS = {
    'path_following': ['tracking', 'obstacle_avoidance', 'energy'],
    'hover': ['position_tracking', 'obstacle_avoidance', 'smoothness'],
    'trajectory_tracking': ['trajectory_tracking', 'obstacle_avoidance', 'energy'],
    'docking': ['position_tracking', 'obstacle_avoidance', 'smoothness'],
}

DEFAULT_REWARD_WEIGHTS = {
    'tracking': 1.0,
    'position_tracking': 1.0,
    'trajectory_tracking': 1.0,
    'obstacle_avoidance': 0.5,
    'energy': 0.1,
    'smoothness': 0.1,
    'safety': 0.2,
}


class AUVEnv(BaseOceanEnv):
    """
    Ocean navigation environment for autonomous underwater vehicles.

    This environment supports multiple task types with composable rewards.

    Example:
        # Simple usage
        env = AUVEnv(task='path_following')

        # Custom rewards
        env = AUVEnv(
            task='path_following',
            rewards=['tracking', 'obstacle_avoidance', 'energy'],
            reward_weights={'tracking': 1.0, 'obstacle_avoidance': 2.0},
            world=WorldConfig.create(ocean='moderate', obstacles='sparse')
        )

        # From preset
        env = AUVEnv.from_preset('intermediate')

        # Using gym.make
        import gymnasium as gym
        env = gym.make('Ocean-PathFollowing-v0')

        # For Safe RL, use the wrapper:
        from gym_ocean.envs.wrappers import SafeRLWrapper
        safe_env = SafeRLWrapper(env, costs=['collision', 'velocity'])
    """

    metadata = {
        'render_modes': ['human', 'rgb_array'],
        'render_fps': 10,
    }

    def __init__(
        self,
        # Task specification
        task: Union[str, PrimaryTask] = 'path_following',
        task_config: Optional[Dict[str, Any]] = None,

        # Reward specification
        rewards: Optional[List[str]] = None,
        reward_weights: Optional[Dict[str, float]] = None,
        reward_configs: Optional[Dict[str, Dict]] = None,

        # World specification
        world: Optional[WorldConfig] = None,
        world_preset: Optional[str] = None,

        # Base configuration
        config: Optional[Dict[str, Any]] = None,
        render_mode: Optional[str] = None,
    ):
        """
        Initialize the environment.

        Args:
            task: Task name ('path_following', 'hover', 'trajectory_tracking', 'docking')
                  or PrimaryTask instance
            task_config: Configuration for the task
            rewards: List of reward component names. Available:
                     ['tracking', 'position_tracking', 'trajectory_tracking',
                      'obstacle_avoidance', 'seafloor_avoidance', 'energy',
                      'energy_efficiency', 'smoothness', 'action_penalty',
                      'angular_velocity', 'safety']
            reward_weights: Weights for each reward component
            reward_configs: Configurations for each reward component
            world: WorldConfig instance specifying environment
            world_preset: Name of world preset (alternative to world)
            config: Base environment configuration
            render_mode: Rendering mode ('human' or 'rgb_array')

        For Safe RL with cost constraints, wrap the environment:
            from gym_ocean.envs.wrappers import SafeRLWrapper
            safe_env = SafeRLWrapper(env, costs=['collision', 'velocity'])
        """
        # Use default config if not provided
        if config is None:
            from gym_ocean.config import get_default_config
            config = get_default_config()

        super().__init__(config, render_mode)

        # Store specifications
        self._task_spec = task
        self._task_config = task_config or {}
        self._rewards_spec = rewards
        self._reward_weights = reward_weights or {}
        self._reward_configs = reward_configs or {}

        # Determine world config
        if world is not None:
            self._world_config = world
        elif world_preset is not None:
            self._world_config = get_world_preset(world_preset)
        else:
            self._world_config = WorldConfig()  # Default

        # Initialize components
        self._initialize_task()
        self._initialize_rewards()
        self._initialize_vehicle()
        self._initialize_physics()
        self._initialize_navigation()
        self._initialize_observation_system()

        # Setup spaces
        self._setup_spaces()

        # World state (set on reset)
        self._world = None  # GeneratedWorld, set on reset
        self.path = None
        self.obstacles = []
        self.current = None
        self.terrain = None
        self.current_time = 0.0

    def _initialize_task(self) -> None:
        """Initialize the primary task."""
        if isinstance(self._task_spec, PrimaryTask):
            self.primary_task = self._task_spec
            self.task_name = self.primary_task.name
        else:
            self.task_name = self._task_spec
            task_config = {**self.config, **self._task_config}
            self.primary_task = get_primary_task(self.task_name, task_config)

    def _initialize_rewards(self) -> None:
        """Initialize the reward composer."""
        from ..rewards import create_reward_composer

        # Determine which rewards to use
        if self._rewards_spec is not None:
            reward_names = self._rewards_spec
        else:
            # Use default rewards for task type
            reward_names = DEFAULT_REWARDS.get(self.task_name, ['tracking'])

        # Merge weights with defaults
        weights = {**DEFAULT_REWARD_WEIGHTS, **self._reward_weights}

        # Create composer
        self.reward_composer = create_reward_composer(
            components=reward_names,
            weights=weights,
            configs=self._reward_configs
        )

    def _initialize_vehicle(self) -> None:
        """Initialize vehicle (Remus100 AUV)."""
        # Prepare configuration dict
        vehicle_config = {
            'step_size': self.config.get('step_size', 0.1),
        }
        
        # Handle angle parameters (map to Remus100 names)
        if 'max_rudder_angle' in self.config:
            vehicle_config['max_rudder'] = self.config['max_rudder_angle']
        if 'max_elevator_angle' in self.config:
            vehicle_config['max_stern_plane'] = self.config['max_elevator_angle']
            
        # Create Remus100 vehicle
        remus_config = Remus100Config.from_dict(vehicle_config)
        self.vehicle = Remus100(remus_config)

    def _initialize_physics(self) -> None:
        """Initialize physics engine."""
        self.physics_engine = AnalyticalPhysicsEngine(self.config)
        self.episode_manager = EpisodeManager(self.config)

    def _initialize_navigation(self) -> None:
        """Initialize navigation components."""
        self.path_follower = PathFollower(
            lookahead_distance=self.config.get('la_dist', 10.0),
            cruise_speed=self.config.get('cruise_speed', 1.5),
            enable_speed_control=True
        )
        self.trajectory_tracker = TrajectoryTracker(
            K_p=self.config.get('trajectory_K_p', 1.0),
            K_d=self.config.get('trajectory_K_d', 2.0),
        )
        self.waypoint_manager = None
        self.trajectory = None

    def _initialize_observation_system(self) -> None:
        """Initialize observation and sensor systems."""
        self.observation_manager = ObservationManager(self.config)
        self.sensor_system = SensorSystem(self.config)

        if self.config.get('enable_energy_constraint', True):
            self.energy_monitor = EnergyMonitor(self.config)
        else:
            self.energy_monitor = None

        self.constraint_evaluator = ConstraintEvaluator(self.config)

    def _setup_spaces(self) -> None:
        """Setup action and observation spaces."""
        self.action_space = gym.spaces.Box(
            low=np.array([0.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        n_obs = self.observation_manager.get_observation_space_size()
        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(n_obs,),
            dtype=np.float32
        )

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset environment to initial state.

        Args:
            seed: Random seed for reproducibility
            options: Additional reset options

        Returns:
            observation: Initial observation
            info: Additional information
        """
        if seed is not None:
            np.random.seed(seed)
            self.action_space.seed(seed)
            self.observation_space.seed(seed)

        # Update world config seed if provided
        if seed is not None:
            self._world_config.seed = seed

        # Generate world using simplified interface
        self._world = self._world_config.generate(self.config)

        # Apply generated world
        self.path = self._world.path
        self.obstacles = self._world.obstacles
        self.current = self._world.current
        self.terrain = self._world.terrain

        # Reset vehicle
        self.vehicle.reset(self._world.initial_state)

        # Reset physics and episode manager
        self.physics_engine.reset()
        self.episode_manager.reset()

        # Reset navigation
        self.current_time = 0.0
        self.path_follower.reset()
        self.trajectory_tracker.reset()

        if self.path is not None:
            waypoints = self.path.waypoints
            self.waypoint_manager = WaypointManager(
                waypoints,
                acceptance_radius=self.config.get('accept_rad', 5.0)
            )

        # Reset task
        task_kwargs = self._get_task_reset_kwargs()
        task_info = self.primary_task.reset(**task_kwargs)

        # Reset reward composer
        self.reward_composer.reset()

        # Reset other components
        if self.energy_monitor:
            self.energy_monitor.reset()
        self.observation_manager.reset()

        # Get initial observation
        current_velocity = np.zeros(6)
        observation = self._get_observation(current_velocity)

        if self.renderer is not None:
            self.renderer.reset()

        info = {
            'task': task_info,
            'world': self._world.metadata,
        }

        return observation, info

    def _get_task_reset_kwargs(self) -> Dict[str, Any]:
        """Get task-specific reset kwargs."""
        kwargs = {}

        if self.task_name == 'path_following':
            kwargs['path_length'] = self.path.length if self.path else 0.0

        elif self.task_name == 'hover':
            hover_pos = self._world_config.path.hover_position
            if hover_pos is None and self.path is not None:
                hover_pos = self.path(0.0)
            kwargs['target_position'] = hover_pos

        elif self.task_name == 'trajectory_tracking':
            if self.trajectory is not None:
                kwargs['trajectory_duration'] = self.trajectory.duration

        return kwargs

    def step(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one timestep.

        Args:
            action: Control action [thrust, rudder, elevator]
                    thrust: [0, 1], rudder: [-1, 1], elevator: [-1, 1]

        Returns:
            observation: Next observation
            reward: Reward value
            terminated: Whether episode terminated successfully
            truncated: Whether episode was truncated
            info: Additional information including:
                  - task: Task status info
                  - rewards: Reward component breakdown
                  - cost: Total cost (Safe RL)
                  - costs: Cost component breakdown
                  - waypoints: Waypoint info
                  - collision: Collision info
        """
        action = self.vehicle.validate_action(action)

        # Update moving obstacles
        self._update_moving_obstacles()

        # Simulate ocean current
        current_velocity = self._simulate_current()

        # Step vehicle dynamics
        dt = self.config.get('step_size', 0.1)
        self.vehicle.step(action, dt, current_velocity)
        self.current_time += dt

        # Check numerical stability
        if not np.isfinite(self.vehicle.state).all():
            observation = self._get_observation(current_velocity)
            return observation, -100.0, False, True, {
                'truncated_reason': 'numerical_instability'
            }

        # Update navigation
        progress = self._update_navigation()

        # Update waypoint manager
        waypoint_info = self._update_waypoints()

        # Update sensors
        self._update_sensors()

        # Check collisions
        collision_info = self.physics_engine.check_collisions(
            self.vehicle.state,
            self.obstacles,
            self.terrain
        )

        # Build state dict for task and rewards
        state_dict = self._build_state_dict(progress, waypoint_info, collision_info)

        # Evaluate task (termination)
        task_status = self.primary_task.step(state_dict)

        # Compute reward
        reward, reward_info = self.reward_composer.compute({}, action, state_dict)

        # Get observation
        observation = self._get_observation(current_velocity)

        # Update episode manager
        self.episode_manager.step(
            self.vehicle.state,
            action,
            reward,
            observation
        )

        # Check truncation
        truncated = task_status.truncated or self.episode_manager.check_truncation()
        terminated = task_status.terminated

        # Compile info
        info = {
            'task': task_status.info,
            'rewards': reward_info,
            'waypoints': waypoint_info,
            'collision': collision_info,
            'progress': progress,
        }

        if terminated or truncated:
            success = terminated and not collision_info['collided']
            episode_summary = self.episode_manager.finalize_episode(success)
            info['episode'] = episode_summary

        return observation, reward, terminated, truncated, info

    def _update_moving_obstacles(self) -> None:
        """Update positions of moving obstacles."""
        dt = self.config.get('step_size', 0.1)
        for obstacle in self.obstacles:
            if hasattr(obstacle, 'update'):
                obstacle.update(dt)

    def _simulate_current(self) -> np.ndarray:
        """Simulate ocean current."""
        if self.current is not None:
            if hasattr(self.current, 'simulate_step'):
                self.current.simulate_step()
            elif hasattr(self.current, 'sim'):
                self.current.sim()
            return self.current(self.vehicle.state)
        return np.zeros(6)

    def _update_navigation(self) -> float:
        """Update navigation and return progress."""
        if self.task_name == 'trajectory_tracking' and self.trajectory:
            return self._update_trajectory_tracking()
        elif self.task_name == 'hover':
            return self.current_time
        elif self.path is not None:
            return self._update_path_tracking()
        return 0.0

    def _update_path_tracking(self) -> float:
        """Update path tracking."""
        if self.path is None:
            return 0.0

        current_waypoint = self.waypoint_manager.current_waypoint_index if self.waypoint_manager else 0
        progress = self.path.get_closest_u(self.vehicle.position, current_waypoint)

        self.path_follower.update(
            self.vehicle.position,
            self.vehicle.relative_velocity,
            self.vehicle.attitude,
            self.path,
            progress
        )

        return progress

    def _update_trajectory_tracking(self) -> float:
        """Update trajectory tracking."""
        if self.trajectory is None:
            return 0.0

        from ..utils import geomutils
        R = geomutils.Rzyx(*self.vehicle.attitude)
        velocity_world = R @ self.vehicle.relative_velocity[:3]

        self.trajectory_tracker.update(
            t=self.current_time,
            vehicle_position=self.vehicle.position,
            vehicle_velocity=velocity_world,
            vehicle_attitude=self.vehicle.attitude,
            trajectory=self.trajectory
        )

        return self.current_time

    def _update_waypoints(self) -> Dict[str, Any]:
        """Update waypoint manager."""
        if self.waypoint_manager is not None:
            return self.waypoint_manager.update(self.vehicle.position)
        return {
            'current_waypoint': 0,
            'total_waypoints': 0,
            'all_reached': False,
            'goal_distance': 0.0,
        }

    def _update_sensors(self) -> None:
        """Update sensor readings."""
        update_freq = self.sensor_system.update_sensor_step
        if self.episode_manager.step_count % update_freq == 0:
            self.sensor_system.update_nearby_obstacles(self.vehicle, self.obstacles)
            self.sensor_system.update_sensor_readings(self.vehicle)

    def _build_state_dict(
        self,
        progress: float,
        waypoint_info: dict,
        collision_info: dict
    ) -> Dict[str, Any]:
        """Build state dictionary for task and reward evaluation."""
        state_dict = {
            'position': self.vehicle.position,
            'velocity': self.vehicle.velocity,
            'attitude': self.vehicle.attitude,
            'collided': collision_info['collided'],
            'closest_obstacle_distance': collision_info['closest_distance'],
            'goal_distance': waypoint_info.get('goal_distance', 0.0),
            'seafloor_collision': collision_info.get('seafloor_collision', False),
            'seafloor_clearance': collision_info.get('seafloor_clearance', float('inf')),
            'time_progress': self.current_time,
        }

        # Task-specific fields
        if self.task_name in ['path_following', 'obstacle_avoidance', 'energy_efficiency']:
            tracking = self.path_follower.get_normalized_errors()
            state_dict.update({
                'progress': progress,
                'cross_track_error': self.path_follower.cross_track_error,
                'heading_error': tracking['heading_error_norm'] * np.pi,
                'pitch_error': tracking['pitch_error_norm'] * np.pi,
                'reached_goal': waypoint_info.get('all_reached', False),
            })

        elif self.task_name == 'hover':
            hover_pos = self._world_config.path.hover_position
            if hover_pos is not None:
                state_dict['target_position'] = np.array(hover_pos)

        elif self.task_name == 'trajectory_tracking':
            state_dict.update({
                'position_error': self.trajectory_tracker.position_error,
                'velocity_error': self.trajectory_tracker.velocity_error,
                'trajectory_complete': self.trajectory.is_complete(self.current_time) if self.trajectory else False,
            })

        # Energy info
        if self.energy_monitor is not None:
            power = self.energy_monitor.get_current_power()
            state_dict['energy_step'] = power * self.config.get('step_size', 0.1)

        return state_dict

    def _get_observation(self, current_velocity: np.ndarray) -> np.ndarray:
        """Get current observation."""
        chi_error = self.path_follower.heading_error
        upsilon_error = self.path_follower.pitch_error
        sensor_readings = self.sensor_system.get_sensor_readings()

        return self.observation_manager.observe(
            self.vehicle,
            current_velocity,
            chi_error,
            upsilon_error,
            sensor_readings,
            self.episode_manager.step_count,
            self.energy_monitor,
            self.terrain
        )

    @classmethod
    def from_preset(
        cls,
        preset_name: str,
        task: Optional[str] = None,
        **kwargs
    ) -> 'AUVEnv':
        """
        Create environment from a preset configuration.

        Args:
            preset_name: Name of world preset ('beginner', 'intermediate', etc.)
                        or full preset path ('curriculum/level_3', 'safe_rl/constrained_navigation')
            task: Task name (optional, inferred from preset if not specified)
            **kwargs: Additional arguments to override preset

        Returns:
            AUVEnv instance

        Example:
            env = AUVEnv.from_preset('intermediate')
            env = AUVEnv.from_preset('curriculum/level_3')
            env = AUVEnv.from_preset('safe_rl/constrained_navigation')
        """
        # Try loading from presets module first
        try:
            from ..presets import load_preset
            preset_config = load_preset(preset_name)

            # Override with provided kwargs
            preset_config.update(kwargs)

            # Convert world dict to WorldConfig if needed
            if 'world' in preset_config and isinstance(preset_config['world'], dict):
                world_dict = preset_config.pop('world')
                preset_config['world'] = WorldConfig.create(**world_dict)

            if task is not None:
                preset_config['task'] = task

            return cls(**preset_config)

        except (ImportError, FileNotFoundError):
            # Fall back to world preset
            world = get_world_preset(preset_name)

            # Infer task from preset name if not specified
            if task is None:
                if 'hover' in preset_name:
                    task = 'hover'
                else:
                    task = 'path_following'

            return cls(task=task, world=world, **kwargs)

    def get_reward_components(self) -> Dict[str, float]:
        """Get current weights for all reward components."""
        return self.reward_composer.get_weights()

    def set_reward_weights(self, weights: Dict[str, float]) -> None:
        """
        Update reward weights dynamically.

        Args:
            weights: Dictionary of component name to weight
        """
        for name, weight in weights.items():
            self.reward_composer.set_weight(name, weight)

    def close(self) -> None:
        """Clean up environment resources."""
        if hasattr(self, 'renderer') and self.renderer is not None:
            self.renderer.close()
        super().close()
