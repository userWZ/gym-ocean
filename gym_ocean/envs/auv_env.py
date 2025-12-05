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

from ..tasks import PrimaryTask, get_primary_task, PRIMARY_TASKS
from .rewards import RewardComposer
from .world import WorldConfig, get_world_preset

from ..vehicles import create_vehicle, get_vehicle_info
from ..tasks.path_following.navigation import PathFollower, WaypointManager
from ..tasks.trajectory_tracking.navigation import TrajectoryTracker
from .components.collision_detector import CollisionDetector

from .components import (
    ObservationManager,
    SensorSystem,
    EnergyMonitor,
    ConstraintEvaluator,
    AutoThrustController,
    ThrustControlMode,
)


class AUVEnv(gym.Env):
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

        # Thrust control mode (gym_auv compatibility)
        thrust_mode: str = 'manual',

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
                      'angular_velocity', 'roll_stability', 'control_usage', 'safety']
            reward_weights: Weights for each reward component
            reward_configs: Configurations for each reward component
            world: WorldConfig instance specifying environment
            world_preset: Name of world preset (alternative to world)
            thrust_mode: Thrust control mode:
                        - 'manual': PPO controls thrust (3D action space: [thrust, rudder, elevator])
                        - 'auto': PI controller controls thrust (2D action space: [rudder, elevator])
                        'auto' mode is recommended for gym_auv compatibility.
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

        # Initialize gymnasium.Env
        super().__init__()
        self.config = config
        self.render_mode = render_mode

        # Initialize renderer if render_mode is specified
        self.renderer = None
        if render_mode is not None:
            from ..utils.visualization.visualizer import AUVVisualizer
            self.renderer = AUVVisualizer(
                render_mode=render_mode,
                render_fps=self.metadata.get('render_fps', 10)
            )

        # Validate and store thrust mode
        if not ThrustControlMode.is_valid(thrust_mode):
            raise ValueError(
                f"Invalid thrust_mode: {thrust_mode}. "
                f"Must be '{ThrustControlMode.MANUAL}' or '{ThrustControlMode.AUTO}'"
            )
        self.thrust_mode = thrust_mode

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
        self._initialize_thrust_controller()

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
        from .rewards import create_reward_composer
        from ..config import load_task_config, get_default_config

        # Determine which rewards to use
        if self._rewards_spec is not None:
            reward_names = self._rewards_spec
        else:
            # Load task-specific defaults from config
            task_config = load_task_config(self.task_name)
            reward_names = task_config.get('rewards', ['tracking'])

        # Merge weights: defaults.yaml -> task config -> user override
        default_config = get_default_config()
        default_weights = default_config.get('reward_weights', {})
        task_weights = load_task_config(self.task_name).get('reward_weights', {})
        weights = {**default_weights, **task_weights, **self._reward_weights}

        # Create composer
        self.reward_composer = create_reward_composer(
            components=reward_names,
            weights=weights,
            configs=self._reward_configs
        )

    def _initialize_vehicle(self) -> None:
        """Initialize vehicle (NTNU or Remus100 AUV).

        Vehicle type is specified in config['vehicle']['type'].
        Defaults to 'ntnu' for faster training.

        Vehicle parameters are defined in vehicle-specific configs,
        not in the global config, to avoid unit/naming conflicts.
        """
        # Get vehicle type from config
        vehicle_type = self.config.get('vehicle', {}).get('type', 'ntnu')
        
        # Only pass simulation step_size; all physical parameters come from vehicle config
        vehicle_config = {
            'step_size': self.config.get('step_size', 0.1),
        }

        # Create vehicle using factory function
        self.vehicle = create_vehicle(
            vehicle_type=vehicle_type,
            config=vehicle_config
        )
        
        # Log vehicle info
        info = get_vehicle_info(vehicle_type)
        if hasattr(self, '_verbose') and self._verbose:
            print(f"Initialized {info['name']} (mass={info['mass']}kg, length={info['length']}m)")

    def _initialize_physics(self) -> None:
        """Initialize episode tracking and collision detector."""
        # Episode tracking (simplified from EpisodeManager)
        self._max_steps = self.config.get('max_t_steps', 2000)
        self._min_reward = self.config.get('min_reward', -50.0)
        self._step_count = 0
        self._cumulative_reward = 0.0
        self._last_action = None
        self._episode_count = 0
        self._success_count = 0

        self.collision_detector = CollisionDetector(
            vehicle_radius=self.vehicle.config.safety_radius
        )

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

    def _initialize_thrust_controller(self) -> None:
        """Initialize auto thrust controller if in auto mode."""
        if self.thrust_mode == ThrustControlMode.AUTO:
            thrust_config = {
                'cruise_speed': self.config.get('cruise_speed', 1.5),
                'Kp': self.config.get('thrust_controller_Kp', 2.0),
                'Ki': self.config.get('thrust_controller_Ki', 1.5),
                'step_size': self.config.get('step_size', 0.1),
            }
            self.thrust_controller = AutoThrustController(thrust_config)
        else:
            self.thrust_controller = None

    def _setup_spaces(self) -> None:
        """Setup action and observation spaces."""
        if self.thrust_mode == ThrustControlMode.AUTO:
            # 2D action space: [rudder, elevator] (gym_auv compatible)
            self.action_space = gym.spaces.Box(
                low=np.array([-1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0], dtype=np.float32),
                dtype=np.float32
            )
        else:
            # 3D action space: [thrust, rudder, elevator]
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

        # Reset episode tracking
        self._step_count = 0
        self._cumulative_reward = 0.0
        self._last_action = None
        self._episode_count += 1

        # Reset navigation
        self.current_time = 0.0
        self.path_follower.reset()
        self.trajectory_tracker.reset()

        # Reset thrust controller if in auto mode
        if self.thrust_controller is not None:
            self.thrust_controller.reset()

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
            action: Control action
                    If thrust_mode='manual': [thrust, rudder, elevator]
                        thrust: [0, 1], rudder: [-1, 1], elevator: [-1, 1]
                    If thrust_mode='auto': [rudder, elevator]
                        rudder: [-1, 1], elevator: [-1, 1]
                        (thrust is computed by PI controller automatically)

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
                  - thrust: Auto-computed thrust (if thrust_mode='auto')
        """
        # Handle action based on thrust mode
        if self.thrust_mode == ThrustControlMode.AUTO:
            # Convert 2D action to 3D using PI thrust controller
            full_action = self.thrust_controller.augment_action(action, self.vehicle)
            action_for_reward = action  # Keep 2D action for reward calculation
        else:
            full_action = action
            action_for_reward = action

        full_action = self.vehicle.validate_action(full_action)

        # Update moving obstacles
        self._update_moving_obstacles()

        # Simulate ocean current
        current_velocity = self._simulate_current()

        # Step vehicle dynamics
        dt = self.config.get('step_size', 0.1)
        self.vehicle.step(full_action, dt, current_velocity)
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
        collision_info = self.collision_detector.check_collisions(
            self.vehicle.state,
            self.obstacles,
            self.terrain
        )

        # Build state dict for task and rewards
        state_dict = self._build_state_dict(progress, waypoint_info, collision_info)

        # Evaluate task (termination)
        task_status = self.primary_task.step(state_dict)

        # Compute reward (use action_for_reward which may be 2D or 3D)
        reward, reward_info = self.reward_composer.compute({}, action_for_reward, state_dict)

        # Get observation
        observation = self._get_observation(current_velocity)

        # Update episode tracking
        self._step_count += 1
        self._cumulative_reward += reward
        self._last_action = full_action.copy()

        # Check truncation
        truncated = task_status.truncated or self._check_truncation()
        terminated = task_status.terminated

        # Compile info
        info = {
            'task': task_status.info,
            'rewards': reward_info,
            'waypoints': waypoint_info,
            'collision': collision_info,
            'progress': progress,
        }

        # Add thrust controller info if in auto mode
        if self.thrust_mode == ThrustControlMode.AUTO:
            info['thrust_controller'] = self.thrust_controller.get_info()

        if terminated or truncated:
            success = terminated and not collision_info['collided']
            if success:
                self._success_count += 1
            info['episode'] = {
                'episode': self._episode_count,
                'steps': self._step_count,
                'reward': self._cumulative_reward,
                'success': success,
                'success_rate': self._success_count / max(1, self._episode_count),
            }

        return observation, reward, terminated, truncated, info

    def _check_truncation(self) -> bool:
        """Check if episode should be truncated."""
        if self._step_count >= self._max_steps:
            return True
        if self._cumulative_reward < self._min_reward:
            return True
        return False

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
        if self._step_count % update_freq == 0:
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

        # Add roll and roll_rate for RollStabilityReward
        state_dict['roll'] = self.vehicle.roll
        state_dict['roll_rate'] = self.vehicle.angular_velocity[0]  # p component

        # Add sensor readings for sensor-based obstacle avoidance
        sensor_readings = self.sensor_system.get_sensor_readings()
        if sensor_readings is not None:
            state_dict['sensor_readings'] = sensor_readings

        # Task-specific fields
        if self.task_name in ['path_following', 'obstacle_avoidance', 'energy_efficiency']:
            tracking = self.path_follower.get_normalized_errors()
            state_dict.update({
                'progress': progress,
                'path_length': self.path.length if self.path else 1.0,
                'cross_track_error': self.path_follower.cross_track_error,
                'heading_error': tracking['heading_error_norm'] * np.pi,
                'pitch_error': tracking['pitch_error_norm'] * np.pi,
                # Normalized errors for gym_auv style (already in [-1, 1])
                'chi_error': tracking['heading_error_norm'],
                'upsilon_error': tracking['pitch_error_norm'],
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

        # Energy info (for EnergyReward - gym_auv compatible)
        dt = self.config.get('step_size', 0.1)
        state_dict['dt'] = dt

        if self.energy_monitor is not None:
            power = self.energy_monitor.get_current_power()
            efficiency = self.energy_monitor.get_energy_efficiency()
            state_dict['power'] = power  # Current power consumption (W)
            state_dict['energy_step'] = power * dt  # Energy consumed this step (J)
            state_dict['energy_efficiency'] = efficiency
        else:
            # Estimate power from vehicle if no energy monitor
            state_dict['power'] = getattr(self.vehicle, 'power_consumption', 0.0)
            state_dict['energy_step'] = state_dict['power'] * dt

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
            self._step_count,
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
        # Try loading from config module
        try:
            from ..config import load_config
            preset_config = load_config(preset_name)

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

    def render(self) -> Optional[np.ndarray]:
        """
        Render the environment.

        Returns:
            rgb_array if render_mode is 'rgb_array', None otherwise
        """
        if self.renderer is None:
            return None

        self.renderer.update(self, self._last_action)
        return self.renderer.render(self)

    def close(self) -> None:
        """Clean up environment resources."""
        if hasattr(self, 'renderer') and self.renderer is not None:
            self.renderer.close()
        super().close()
