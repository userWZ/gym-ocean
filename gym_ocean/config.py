"""
Default configuration for gym-ocean environments.
"""

def get_default_config():
    """
    Returns the default configuration dictionary for PathColav3d environment.
    """
    return {
        # Environment parameters
        'step_size': 0.1,
        'max_t_steps': 2000,
        'min_reward': -50.0,

        # Observation space configuration
        'n_obs_states': 9,
        'n_obs_errors': 2,
        'n_obs_inputs': 3,
        'n_actuators': 3,  # Number of actuators (thrust, rudder, elevator)

        # Sensor configuration
        'sensor_suite': [15, 15],  # [horizontal_beams, vertical_beams]
        'sensor_span': [120, 40],  # [horizontal_angle, vertical_angle] in degrees
        'sensor_frequency': 10.0,   # Hz
        'sonar_range': 15.0,        # meters
        'sensor_input_size': [15, 15],

        # Current observation (set False for sim-to-real transfer)
        'observe_current': True,

        # Sonar observation mode: 'raw' (15x15=225dim) or 'features' (20dim)
        'sonar_mode': 'raw',

        # Reward weights
        'lambda_reward': 0.8,       # Balance between path following and collision avoidance
        'reward_heading_error': -2.0,
        'reward_pitch_error': -2.0,
        'reward_roll': -0.1,
        'reward_rollrate': -0.01,
        'reward_use_thrust': -0.1,
        'reward_use_rudder': -0.1,
        'reward_use_elevator': -0.1,

        # Energy configuration
        'enable_energy_constraint': True,
        'energy_penalty_coeff': 0.1,
        'efficiency_reward_coeff': 0.2,

        # Obstacle configuration
        'n_int_obstacles': 3,
        'n_pro_obstacles': 5,
        'n_adv_obstacles': 8,

        # Path configuration
        'n_waypoints': 5,
        'la_dist': 10.0,  # Look-ahead distance
        'cruise_speed': 1.0,  # Cruise speed
        'accept_rad': 5.0,  # Acceptance radius

        # AUV physical parameters
        'max_thrust': 100.0,        # N
        'max_rudder_angle': 30.0,   # degrees
        'max_elevator_angle': 15.0, # degrees
        'max_speed': 2.0,            # m/s

        # Initial conditions
        'init_position': [0.0, 0.0, 0.0],
        'init_velocity': [0.0, 0.0, 0.0],
        'init_attitude': [0.0, 0.0, 0.0],
        'init_angular_velocity': [0.0, 0.0, 0.0],
    }

def get_scenario_config(scenario='beginner'):
    """
    Returns scenario-specific configuration overrides.
    """
    scenarios = {
        'beginner': {
            'n_int_obstacles': 0,
            'current_strength': 0.0,
        },
        'intermediate': {
            'n_int_obstacles': 2,
            'current_strength': 0.1,
        },
        'proficient': {
            'n_pro_obstacles': 4,
            'current_strength': 0.2,
        },
        'advanced': {
            'n_adv_obstacles': 6,
            'current_strength': 0.3,
        },
        'expert': {
            'n_adv_obstacles': 10,
            'current_strength': 0.4,
        },
    }

    config = get_default_config()
    if scenario in scenarios:
        config.update(scenarios[scenario])

    return config