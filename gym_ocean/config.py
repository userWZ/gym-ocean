"""
Default configuration for gym-ocean environments.

This module provides low-level environment parameters.
For high-level task/world configuration, use the presets module.
"""

from typing import Any, Dict


def get_default_config() -> Dict[str, Any]:
    """
    Returns the default configuration dictionary for AUV environment.

    These are low-level simulation parameters. For task-level configuration,
    use presets or WorldConfig.

    Returns:
        Dictionary with default environment parameters
    """
    return {
        # Simulation parameters
        'step_size': 0.1,           # Simulation timestep (seconds)
        'max_t_steps': 2000,        # Maximum episode steps
        'min_reward': -50.0,        # Minimum reward threshold

        # Observation space configuration
        'n_obs_states': 9,          # Number of state observations
        'n_obs_errors': 2,          # Number of error observations
        'n_obs_inputs': 3,          # Number of input observations
        'n_actuators': 3,           # Number of actuators (thrust, rudder, elevator)

        # Sensor configuration
        'sensor_suite': [15, 15],   # [horizontal_beams, vertical_beams]
        'sensor_span': [120, 40],   # [horizontal_angle, vertical_angle] in degrees
        'sensor_frequency': 10.0,   # Hz
        'sonar_range': 15.0,        # meters
        'sensor_input_size': [15, 15],

        # Observation options
        'observe_current': True,    # Include current velocity in observation
        'sonar_mode': 'raw',        # 'raw' (15x15=225dim) or 'features' (20dim)

        # Energy configuration
        'enable_energy_constraint': True,
        'energy_penalty_coeff': 0.1,
        'efficiency_reward_coeff': 0.2,

        # Navigation parameters
        'la_dist': 10.0,            # Look-ahead distance
        'cruise_speed': 1.5,        # Cruise speed (m/s)
        'accept_rad': 5.0,          # Waypoint acceptance radius

        # AUV physical parameters
        'max_thrust': 100.0,        # N
        'max_rudder_angle': 30.0,   # degrees
        'max_elevator_angle': 15.0, # degrees
        'max_speed': 2.0,           # m/s

        # Initial conditions (defaults, can be overridden by WorldConfig)
        'init_position': [0.0, 0.0, -5.0],
        'init_velocity': [0.0, 0.0, 0.0],
        'init_attitude': [0.0, 0.0, 0.0],
        'init_angular_velocity': [0.0, 0.0, 0.0],
    }


# Backwards compatibility alias
def get_scenario_config(scenario: str = 'beginner') -> Dict[str, Any]:
    """
    Deprecated: Use presets instead.

    Example:
        from gym_ocean import create_env_from_preset
        env = create_env_from_preset('curriculum/level_1')
    """
    import warnings
    warnings.warn(
        "get_scenario_config is deprecated. Use presets instead:\n"
        "  from gym_ocean import create_env_from_preset\n"
        "  env = create_env_from_preset('curriculum/level_1')",
        DeprecationWarning,
        stacklevel=2
    )
    return get_default_config()
