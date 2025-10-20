"""
Ocean Navigation Environment - Main environment class.

This is the refactored version of PathColav3d with clean architecture.
"""

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from core.base_env import BaseOceanEnv
from core.task import Task
from simulation import AnalyticalPhysicsEngine, EpisodeManager
from vehicles import AUV, AUVConfig
from navigation import PathTracker, WaypointManager

# Import existing components (to be integrated)
from envs.components import (
    ObservationManager,
    SensorSystem,
    EnergyMonitor,
    RewardCalculator,
    ConstraintEvaluator
)


class OceanNavigationEnv(BaseOceanEnv):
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
        scenario: str = "beginner",
        render_mode: Optional[str] = None
    ):
        """
        Initialize ocean navigation environment.
        
        Args:
            config: Environment configuration dictionary
            task: Task object (if None, uses path following task)
            scenario: Scenario name for environment generation
            render_mode: Rendering mode ('human' or 'rgb_array')
        """
        # Use default config if not provided
        if config is None:
            from gym_ocean.config import get_default_config
            config = get_default_config()
        
        super().__init__(config, render_mode)
        
        self.scenario = scenario
        
        # Initialize core components
        self._initialize_vehicle()
        self._initialize_physics()
        self._initialize_episode_manager()
        self._initialize_navigation()
        self._initialize_observation_system()
        self._initialize_task(task)
        
        # Define action and observation spaces
        self._setup_spaces()
        
        # Environment state
        self.path = None
        self.obstacles = []
        self.current = None
        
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
        self.path_tracker = PathTracker(
            lookahead_distance=self.config.get('la_dist', 10.0)
        )
        
        # Waypoint manager will be initialized in reset()
        self.waypoint_manager = None
    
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
    
    def _initialize_task(self, task: Optional[Task]) -> None:
        """
        Initialize task.
        
        Args:
            task: Task object or None (uses path following if None)
        """
        if task is None:
            # Default to path following task
            from gym_ocean.envs.tasks import PathFollowingTask
            self.task = PathFollowingTask(self.config)
        else:
            self.task = task
    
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
        self.path_tracker.reset()
        if self.path is not None:
            waypoints = self.path.waypoints
            self.waypoint_manager = WaypointManager(
                waypoints,
                acceptance_radius=self.config.get('accept_rad', 5.0)
            )
        
        # Reset task
        task_info = self.task.reset(
            path_length=self.path.length if self.path else 0.0
        )
        
        # Reset energy monitoring
        if self.energy_monitor is not None:
            self.energy_monitor.reset()
        
        # Get initial observation
        current_velocity = np.zeros(6)  # No current initially
        observation = self._get_observation(current_velocity)
        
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
        
        # Update path tracking
        progress = self._update_path_tracking()
        
        # Update waypoint manager
        waypoint_info = self.waypoint_manager.update(self.vehicle.position)
        
        # Update sensors
        self._update_sensors()
        
        # Check collisions
        collision_info = self.physics_engine.check_collisions(
            self.vehicle.state,
            self.obstacles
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
        
        # Compile info
        info = {
            'task': task_result.info,
            'waypoints': waypoint_info,
            'collision': collision_info,
            'progress': progress,
        }
        
        if terminated or truncated:
            success = terminated and not collision_info['collided']
            episode_summary = self.episode_manager.finalize_episode(success)
            info['episode'] = episode_summary
        
        return observation, task_result.reward, terminated, truncated, info
    
    def _generate_environment(self) -> None:
        """
        Generate environment elements (path, obstacles, current).
        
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
            self.current.sim()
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
            self.path_tracker.update(
                self.vehicle.position,
                self.vehicle.attitude,
                self.path,
                progress
            )
            
            return progress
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
            progress: Path progress
            waypoint_info: Waypoint information
            collision_info: Collision information
            
        Returns:
            State dictionary
        """
        # Get tracking errors
        tracking = self.path_tracker.get_normalized_errors()
        
        state_dict = {
            'position': self.vehicle.position,
            'velocity': self.vehicle.velocity,
            'attitude': self.vehicle.attitude,
            'progress': progress,
            'cross_track_error': self.path_tracker.cross_track_error,
            'heading_error': tracking['heading_error_norm'] * np.pi,
            'pitch_error': tracking['pitch_error_norm'] * np.pi,
            'reached_goal': waypoint_info['all_reached'],
            'collided': collision_info['collided'],
            'closest_obstacle_distance': collision_info['closest_distance'],
            'goal_distance': waypoint_info.get('goal_distance', 0.0) if self.waypoint_manager else 0.0,
        }
        
        # Add energy information if available
        if self.energy_monitor is not None:
            energy_info = self.energy_monitor.get_energy_info()
            state_dict['energy_step'] = energy_info.get('power', 0.0) * self.config.get('step_size', 0.1)
        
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
        chi_error = self.path_tracker.heading_error
        upsilon_error = self.path_tracker.pitch_error
        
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
            self.energy_monitor
        )
        
        return observation
    
    def render(self) -> Optional[np.ndarray]:
        """Render the environment (to be implemented)."""
        # TODO: Implement rendering using visualization tools
        return None
    
    def close(self) -> None:
        """Close environment and cleanup."""
        pass

