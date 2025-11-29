"""
AUV Environment - Main Gymnasium environment class.

This is the unified AUV simulation environment that supports multiple task types
including path following, trajectory tracking, obstacle avoidance, and energy efficiency.
"""

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from ..core.base_env import BaseOceanEnv
from ..core.task import Task
from ..simulation import AnalyticalPhysicsEngine, EpisodeManager
from ..vehicles import AUV, AUVConfig
from ..navigation import PathFollower, WaypointManager, TrajectoryTracker, Trajectory

# Import existing components (to be integrated)
from .components import (
    ObservationManager,
    SensorSystem,
    EnergyMonitor,
    RewardCalculator,
    ConstraintEvaluator
)


class AUVEnv(BaseOceanEnv):
    """
    Ocean navigation environment for underwater vehicles.
    
    This is the main environment class that coordinates all subsystems:
    - Vehicle dynamics (AUV)
    - Physics simulation
    - Task objectives
    - Sensors and observations
    - Episode management
    - Path tracking
    
    This class provides a clean Gymnasium interface while delegating
    specific responsibilities to specialized components.
    """
    
    metadata = {
        'render_modes': ['human', 'rgb_array'],
        'render_fps': 10,
    }
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        task: Optional[Task] = None,
        task_type: Optional[str] = None,
        scenario: str = "beginner",
        render_mode: Optional[str] = None
    ):
        """
        Initialize ocean navigation environment.
        
        Args:
            config: Environment configuration dictionary
            task: Task object (if provided, overrides task_type)
            task_type: Task type string ('path_following', 'obstacle_avoidance',
                      'energy_efficiency', 'trajectory_tracking')
            scenario: Scenario name for environment generation
            render_mode: Rendering mode ('human' or 'rgb_array')
        """
        # Use default config if not provided
        if config is None:
            from gym_ocean.config import get_default_config
            config = get_default_config()
        
        super().__init__(config, render_mode)
        
        self.scenario = scenario
        self.task_type = task_type or 'path_following'  # Default task type
        
        # Initialize core components
        self._initialize_vehicle()
        self._initialize_physics()
        self._initialize_episode_manager()
        self._initialize_navigation()
        self._initialize_observation_system()
        self._initialize_task(task, self.task_type)
        
        # Define action and observation spaces
        self._setup_spaces()
        
        # Environment state
        self.path = None
        self.obstacles = []
        self.current = None
        self.terrain = None
        
    def _initialize_vehicle(self) -> None:
        """Initialize vehicle (AUV)."""
        # Create AUV configuration from environment config
        auv_config = AUVConfig(
            step_size=self.config.get('step_size', 0.1),
            max_thrust=self.config.get('max_thrust', 100.0),
            max_rudder=self.config.get('max_rudder_angle', np.pi/6),
            max_elevator=self.config.get('max_elevator_angle', np.pi/12),
        )
        
        self.vehicle = AUV(auv_config)
    
    def _initialize_physics(self) -> None:
        """Initialize physics engine."""
        self.physics_engine = AnalyticalPhysicsEngine(self.config)
    
    def _initialize_episode_manager(self) -> None:
        """Initialize episode manager."""
        self.episode_manager = EpisodeManager(self.config)
    
    def _initialize_navigation(self) -> None:
        """Initialize navigation components."""
        # Path following navigation
        self.path_follower = PathFollower(
            lookahead_distance=self.config.get('la_dist', 10.0),
            cruise_speed=self.config.get('cruise_speed', 1.5),
            enable_speed_control=True
        )

        # Trajectory tracking navigation
        self.trajectory_tracker = TrajectoryTracker(
            K_p=self.config.get('trajectory_K_p', 1.0),
            K_d=self.config.get('trajectory_K_d', 2.0),
            use_feedforward=self.config.get('trajectory_use_feedforward', True)
        )

        # Waypoint manager and trajectory will be initialized in reset()
        self.waypoint_manager = None
        self.trajectory = None
        self.current_time = 0.0
    
    def _initialize_observation_system(self) -> None:
        """Initialize observation and sensor systems."""
        self.observation_manager = ObservationManager(self.config)
        self.sensor_system = SensorSystem(self.config)
        
        # Optional energy monitoring
        if self.config.get('enable_energy_constraint', True):
            self.energy_monitor = EnergyMonitor(self.config)
        else:
            self.energy_monitor = None
        
        # Constraint evaluator
        self.constraint_evaluator = ConstraintEvaluator(self.config)
    
    def _initialize_task(self, task: Optional[Task], task_type: str) -> None:
        """
        Initialize task.
        
        Args:
            task: Task object (if provided, overrides task_type)
            task_type: Task type string to create task if task is None
        """
        if task is not None:
            # Use provided task object
            self.task = task
        else:
            # Create task based on task_type
            from gym_ocean.envs.tasks import (
                PathFollowingTask,
                ObstacleAvoidanceTask,
                EnergyEfficiencyTask,
                TrajectoryTrackingTask
            )

            task_map = {
                'path_following': PathFollowingTask,
                'obstacle_avoidance': ObstacleAvoidanceTask,
                'energy_efficiency': EnergyEfficiencyTask,
                'trajectory_tracking': TrajectoryTrackingTask,
            }

            task_class = task_map.get(task_type, PathFollowingTask)
            self.task = task_class(self.config)
    
    def _setup_spaces(self) -> None:
        """Setup action and observation spaces."""
        # Action space: [thrust, rudder, elevator]
        # All normalized to [-1, 1] or [0, 1]
        self.action_space = gym.spaces.Box(
            low=np.array([0.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )
        
        # Observation space dimension from observation manager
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
            options: Additional reset options (e.g., specific scenario)
            
        Returns:
            observation: Initial observation
            info: Additional information dictionary
        """
        # Set random seed
        if seed is not None:
            np.random.seed(seed)
            self.action_space.seed(seed)
            self.observation_space.seed(seed)
        
        # Reset episode manager
        episode_info = self.episode_manager.reset()
        
        # Reset physics engine
        self.physics_engine.reset()
        
        # Generate environment (path, obstacles, current)
        self._generate_environment()
        
        # Reset vehicle to start of path
        initial_state = self._get_initial_vehicle_state()
        self.vehicle.reset(initial_state)
        
        # Reset navigation
        self.current_time = 0.0
        self.path_follower.reset()
        self.trajectory_tracker.reset()

        if self.path is not None:
            waypoints = self.path.waypoints

            # Initialize waypoint manager for all tasks
            self.waypoint_manager = WaypointManager(
                waypoints,
                acceptance_radius=self.config.get('accept_rad', 5.0)
            )

            # For trajectory tracking, create trajectory from path
            if self.task_type == 'trajectory_tracking':
                # Create time-parameterized trajectory
                velocity = self.config.get('trajectory_velocity', 1.5)
                from gym_ocean.navigation.trajectory_tracker import create_constant_velocity_trajectory
                self.trajectory = create_constant_velocity_trajectory(
                    waypoints, velocity, start_time=0.0
                )

        # Reset task with appropriate parameters
        task_reset_kwargs = {}
        if self.task_type == 'trajectory_tracking' and self.trajectory is not None:
            task_reset_kwargs['trajectory_duration'] = self.trajectory.duration
            task_reset_kwargs['start_time'] = self.trajectory.start_time
        else:
            task_reset_kwargs['path_length'] = self.path.length if self.path else 0.0

        task_info = self.task.reset(**task_reset_kwargs)
        
        # Reset energy monitoring
        if self.energy_monitor is not None:
            self.energy_monitor.reset()

        # Reset observation manager (for sonar feature extractor state)
        self.observation_manager.reset()

        # Get initial observation
        current_velocity = np.zeros(6)  # No current initially
        observation = self._get_observation(current_velocity)
        
        # Reset renderer if present
        if self.renderer is not None:
            self.renderer.reset()
        
        # Compile info
        info = {
            'episode': episode_info,
            'task': task_info,
        }
        
        return observation, info
    
    def step(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one timestep.
        
        Args:
            action: Control action [thrust, rudder, elevator]
            
        Returns:
            observation: Next observation
            reward: Reward value
            terminated: Whether episode terminated successfully
            truncated: Whether episode was truncated
            info: Additional information
        """
        # Validate action
        action = self.vehicle.validate_action(action)
        
        # Update moving obstacles
        self._update_moving_obstacles()
        
        # Simulate ocean current
        current_velocity = self._simulate_current()
        
        # Step vehicle dynamics
        dt = self.config.get('step_size', 0.1)
        self.vehicle.step(action, dt, current_velocity)
        self.current_time += dt

        # Numerical stability check: if vehicle state is invalid, truncate episode
        if not np.isfinite(self.vehicle.state).all():
            observation = self._get_observation(current_velocity)
            info = {
                'truncated_reason': 'numerical_instability',
                'message': 'Episode truncated due to numerical instability in dynamics'
            }
            return observation, -100.0, False, True, info

        # Update navigation (path tracking or trajectory tracking)
        if self.task_type == 'trajectory_tracking':
            progress = self._update_trajectory_tracking()
        else:
            progress = self._update_path_tracking()
        
        # Update waypoint manager
        if self.waypoint_manager is not None:
            waypoint_info = self.waypoint_manager.update(self.vehicle.position)
        else:
            waypoint_info = {
                'current_waypoint': 0,
                'total_waypoints': 0,
                'all_reached': False,
                'goal_distance': 0.0,
            }
        
        # Update sensors
        self._update_sensors()
        
        # Check collisions (including seafloor)
        collision_info = self.physics_engine.check_collisions(
            self.vehicle.state,
            self.obstacles,
            self.terrain
        )
        
        # Build state dictionary for task evaluation
        state_dict = self._build_state_dict(
            progress, waypoint_info, collision_info
        )
        
        # Evaluate task (compute reward and check termination)
        task_result = self.task.step({}, action, state_dict)
        
        # Update episode manager
        observation = self._get_observation(current_velocity)
        self.episode_manager.step(
            self.vehicle.state,
            action,
            task_result.reward,
            observation
        )
        
        # Check truncation
        truncated = task_result.truncated or self.episode_manager.check_truncation()
        terminated = task_result.terminated

        # Evaluate safety constraints (for Safe RL)
        nearby_obstacles = self.sensor_system.get_nearby_obstacles()
        constraint_info = self.constraint_evaluator.evaluate_all_constraints(
            self.vehicle,
            nearby_obstacles,
            action,
            self.energy_monitor
        )

        # Compile info
        info = {
            'task': task_result.info,
            'waypoints': waypoint_info,
            'collision': collision_info,
            'progress': progress,
            # Safe RL fields
            'cost': constraint_info['total_cost'],
            'constraints': constraint_info,
        }
        
        if terminated or truncated:
            success = terminated and not collision_info['collided']
            episode_summary = self.episode_manager.finalize_episode(success)
            info['episode'] = episode_summary
        
        return observation, task_result.reward, terminated, truncated, info
    
    def _generate_environment(self) -> None:
        """
        Generate environment elements (path, obstacles, current, terrain).

        Uses the scenario system to create appropriate configuration.
        """
        # Import scenario generator
        from gym_ocean.envs.scenarios import ScenarioGenerator

        # Generate scenario
        scenario_generator = ScenarioGenerator(self.config)
        scenario_config = scenario_generator.generate_scenario(self.scenario)

        # Apply scenario configuration
        self.path = scenario_config.path
        self.obstacles = scenario_config.obstacles
        self.current = scenario_config.current
        self.terrain = scenario_config.terrain
    
    def _get_initial_vehicle_state(self) -> np.ndarray:
        """
        Get initial vehicle state (at start of path).
        
        Returns:
            Initial state vector
        """
        if self.path is not None:
            # Start at beginning of path
            start_position = self.path(0.0)
            start_heading, start_pitch = self.path.get_direction_angles(0.0)
            
            # Initial state: position + attitude + zero velocities
            initial_state = np.array([
                start_position[0], start_position[1], start_position[2],
                0.0, start_pitch, start_heading,  # roll, pitch, yaw
                0.0, 0.0, 0.0,  # u, v, w
                0.0, 0.0, 0.0,  # p, q, r
            ])
        else:
            # Default initial state
            initial_state = self.vehicle.get_default_state()
        
        return initial_state
    
    def _update_moving_obstacles(self) -> None:
        """Update positions of moving obstacles."""
        dt = self.config.get('step_size', 0.1)
        for obstacle in self.obstacles:
            if hasattr(obstacle, 'update'):
                obstacle.update(dt)
    
    def _simulate_current(self) -> np.ndarray:
        """
        Simulate ocean current.

        Returns:
            6D current velocity vector
        """
        if self.current is not None:
            # Update current state - support both old and new API
            if hasattr(self.current, 'simulate_step'):
                self.current.simulate_step()
            elif hasattr(self.current, 'sim'):
                self.current.sim()

            # Get current velocity in body frame
            current_velocity = self.current(self.vehicle.state)
            return current_velocity
        return np.zeros(6)
    
    def _update_path_tracking(self) -> float:
        """
        Update path tracking.

        Returns:
            Current progress along path
        """
        if self.path is not None:
            # Get closest point on path
            current_waypoint = self.waypoint_manager.current_waypoint_index
            progress = self.path.get_closest_u(
                self.vehicle.position,
                current_waypoint
            )

            # Update path tracker
            self.path_follower.update(
                self.vehicle.position,
                self.vehicle.relative_velocity,
                self.vehicle.attitude,
                self.path,
                progress
            )

            return progress
        return 0.0

    def _update_trajectory_tracking(self) -> float:
        """
        Update trajectory tracking.

        Returns:
            Current time progress
        """
        if self.trajectory is not None:
            # Get vehicle velocity in world frame
            # Convert from body frame to world frame
            from ..utils import geomutils
            R = geomutils.Rzyx(
                self.vehicle.attitude[0],
                self.vehicle.attitude[1],
                self.vehicle.attitude[2]
            )
            velocity_world = R @ self.vehicle.relative_velocity[:3]

            # Update trajectory tracker
            self.trajectory_tracker.update(
                t=self.current_time,
                vehicle_position=self.vehicle.position,
                vehicle_velocity=velocity_world,
                vehicle_attitude=self.vehicle.attitude,
                trajectory=self.trajectory
            )

            return self.current_time
        return 0.0
    
    def _update_sensors(self) -> None:
        """Update sensor readings."""
        # Update sensor system
        update_freq = self.sensor_system.update_sensor_step
        if self.episode_manager.step_count % update_freq == 0:
            self.sensor_system.update_nearby_obstacles(
                self.vehicle,
                self.obstacles
            )
            self.sensor_system.update_sensor_readings(self.vehicle)
    
    def _build_state_dict(
        self,
        progress: float,
        waypoint_info: dict,
        collision_info: dict
    ) -> dict:
        """
        Build state dictionary for task evaluation.

        Args:
            progress: Path progress (arc length or time)
            waypoint_info: Waypoint information
            collision_info: Collision information

        Returns:
            State dictionary
        """
        # Common state information
        state_dict = {
            'position': self.vehicle.position,
            'velocity': self.vehicle.velocity,
            'attitude': self.vehicle.attitude,
            'collided': collision_info['collided'],
            'closest_obstacle_distance': collision_info['closest_distance'],
            'goal_distance': waypoint_info.get('goal_distance', 0.0) if self.waypoint_manager else 0.0,
            'seafloor_collision': collision_info.get('seafloor_collision', False),
            'seafloor_clearance': collision_info.get('seafloor_clearance', float('inf')),
        }

        # Task-specific state information
        if self.task_type == 'trajectory_tracking':
            # Trajectory tracking state
            state_dict.update({
                'time_progress': self.current_time,
                'position_error': self.trajectory_tracker.position_error,
                'velocity_error': self.trajectory_tracker.velocity_error,
                'attitude_error': self.trajectory_tracker.attitude_error,
                'trajectory_complete': self.trajectory.is_complete(self.current_time) if self.trajectory else False,
                'reached_goal': waypoint_info['all_reached'],
            })
        else:
            # Path following state
            tracking = self.path_follower.get_normalized_errors()
            state_dict.update({
                'progress': progress,
                'cross_track_error': self.path_follower.cross_track_error,
                'heading_error': tracking['heading_error_norm'] * np.pi,
                'pitch_error': tracking['pitch_error_norm'] * np.pi,
                'reached_goal': waypoint_info['all_reached'],
            })

            # Add speed error if available
            if 'speed_error_norm' in tracking:
                state_dict['speed_error'] = tracking['speed_error_norm']

        # Add energy information if available
        if self.energy_monitor is not None:
            power = self.energy_monitor.get_current_power()
            state_dict['energy_step'] = power * self.config.get('step_size', 0.1)

        return state_dict
    
    def _get_observation(self, current_velocity: np.ndarray) -> np.ndarray:
        """
        Get current observation.
        
        Args:
            current_velocity: Current velocity vector
            
        Returns:
            Observation vector
        """
        # Get tracking errors
        chi_error = self.path_follower.heading_error
        upsilon_error = self.path_follower.pitch_error

        # Get sensor readings
        sensor_readings = self.sensor_system.get_sensor_readings()

        # Use observation manager to build observation
        observation = self.observation_manager.observe(
            self.vehicle,
            current_velocity,
            chi_error,
            upsilon_error,
            sensor_readings,
            self.episode_manager.step_count,
            self.energy_monitor,
            self.terrain
        )

        return observation

