"""
Configuration for Taiwan Northeast AUV simulation with GEBCO data.

This configuration uses real bathymetry data from GEBCO for the
Taiwan northeast region (24.7-25.3°N, 121.9-122.5°E).

Usage:
    from configs.gebco_taiwan_config import get_taiwan_config

    config = get_taiwan_config()
    env = AUVEnv(config=config)
"""

from typing import Dict, Any
import numpy as np


def get_taiwan_config() -> Dict[str, Any]:
    """
    Get configuration for Taiwan northeast AUV simulation.

    Returns:
        Dictionary with full environment configuration
    """
    return {
        # Simulation parameters
        "max_steps": 30000,  # 3000 seconds at dt=0.1
        "time_step": 0.1,
        "integrator": "rk45",

        # AUV configuration (suitable for REMUS 100 class)
        "auv": {
            "mass": 30.0,
            "max_thrust": 100.0,
            "max_depth": 200.0,  # Maximum operating depth
            "min_altitude": 5.0,  # Minimum altitude above seafloor
            "max_velocity": 2.0,  # m/s
            "max_angular_rate": 1.0  # rad/s
        },

        # Terrain configuration (GEBCO data)
        "terrain": {
            "type": "from_gebco",
            "filepath": "./data/GEBCO_2024_Taiwan_NE.nc",
            "lon_bounds": (121.9, 122.5),
            "lat_bounds": (24.7, 25.3),
            "resolution": 150,
            "safety_margin": 15.0,  # Minimum clearance above seafloor
            "surface_margin": 3.0   # Minimum depth below surface
        },

        # Ocean current (moderate)
        "ocean": {
            "type": "jonswap",
            "preset": "moderate",
            "current_strength": 0.5,  # m/s
            "wave_height": 1.5,      # m
            "wave_period": 8.0,      # s
            "eddy_strength": 0.2     # m/s
        },

        # Task configuration (path following)
        "task": {
            "type": "path_following",
            "path": {
                "type": "random_3d",
                "n_waypoints": 5,
                "depth_range": (-150, -30),  # Keep within AUV limits
                "spread": 10000,  # 10km spread
                "complexity": "medium"
            },
            "reward": {
                "cross_track_weight": 10.0,
                "progress_weight": 5.0,
                "smoothness_weight": 2.0,
                "collision_penalty": -1000.0,
                "seafloor_margin": 15.0,
                "surface_margin": 3.0
            }
        },

        # Obstacles (sparse to avoid crowding)
        "obstacles": {
            "preset": "sparse",
            "count": 5,
            "radius_min": 3.0,
            "radius_max": 8.0,
            "placement": "on_path",
            "avoid_terrain": True  # Don't place on seafloor
        },

        # Sensors
        "sensors": {
            "sonar": {
                "range": 50.0,
                "resolution": 1.0
            },
            "dvl": {
                "range": 100.0,
                "max_velocity": 5.0
            },
            "depth": {
                "accuracy": 0.1,
                "range": 200.0
            }
        },

        # Observation space
        "observation": {
            "include_sonar": True,
            "include_depth": True,
            "include_velocity": True,
            "include_waypoint_error": True,
            "normalize": True
        },

        # Termination conditions
        "termination": {
            "max_steps": True,
            "collision": True,
            "goal_reached": False,
            "surface_breach": True,
            "timeout": 3000.0  # seconds
        }
    }


def get_training_config() -> Dict[str, Any]:
    """
    Get training configuration with curriculum learning.

    Returns:
        Dictionary with training configuration
    """
    config = get_taiwan_config()

    # Training-specific modifications
    config.update({
        "max_steps": 10000,  # Shorter episodes for training
        "randomize_initial": True,
        "randomize_current": True,
        "noise_level": 0.1  # Add sensor noise
    })

    # Easier initial conditions
    config["task"]["path"]["depth_range"] = (-100, -20)
    config["task"]["reward"]["collision_penalty"] = -500.0

    # More obstacles for learning
    config["obstacles"]["count"] = 8

    return config


def get_evaluation_config() -> Dict[str, Any]:
    """
    Get evaluation configuration (deterministic).

    Returns:
        Dictionary with evaluation configuration
    """
    config = get_taiwan_config()

    # Evaluation-specific modifications
    config.update({
        "max_steps": 30000,  # Full episode
        "randomize_initial": False,
        "randomize_current": False,
        "noise_level": 0.0,  # No noise for evaluation
        "seed": 42  # Deterministic
    })

    # Fixed challenging path
    config["task"]["path"] = {
        "type": "waypoints",
        "waypoints": [
            [2000, 2000, -50],
            [8000, 8000, -120],
            [15000, 12000, -80],
            [18000, 18000, -60]
        ]
    }

    return config


# Predefined scenarios for specific tasks
SCENARIOS = {
    "shallow_water": {
        "depth_range": (-60, -20),
        "min_altitude": 3.0,
        "safety_margin": 8.0
    },
    "deep_water": {
        "depth_range": (-200, -100),
        "min_altitude": 10.0,
        "safety_margin": 20.0
    },
    "steep_slope": {
        "lon_bounds": (122.15, 122.35),
        "lat_bounds": (24.9, 25.1),
        "depth_range": (-500, -50),
        "safety_margin": 25.0
    },
    "coastal_approach": {
        "lon_bounds": (121.9, 122.1),
        "lat_bounds": (24.9, 25.1),
        "depth_range": (-80, -30),
        "safety_margin": 5.0,
        "add_land_hazard": True
    }
}


def get_scenario_config(scenario_name: str) -> Dict[str, Any]:
    """
    Get configuration for a specific scenario.

    Args:
        scenario_name: Name of scenario from SCENARIOS

    Returns:
        Configuration with scenario-specific parameters
    """
    if scenario_name not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario_name}")

    config = get_taiwan_config()
    scenario_params = SCENARIOS[scenario_name]

    # Update terrain bounds if specified
    if "lon_bounds" in scenario_params:
        config["terrain"]["lon_bounds"] = scenario_params["lon_bounds"]
    if "lat_bounds" in scenario_params:
        config["terrain"]["lat_bounds"] = scenario_params["lat_bounds"]

    # Update safety margins
    if "safety_margin" in scenario_params:
        config["terrain"]["safety_margin"] = scenario_params["safety_margin"]
        config["task"]["reward"]["seafloor_margin"] = scenario_params["safety_margin"]

    # Update depth range
    if "depth_range" in scenario_params:
        config["task"]["path"]["depth_range"] = scenario_params["depth_range"]
        config["auv"]["max_depth"] = -scenario_params["depth_range"][0]

    # Update minimum altitude
    if "min_altitude" in scenario_params:
        config["auv"]["min_altitude"] = scenario_params["min_altitude"]

    # Add land hazard if specified
    if scenario_params.get("add_land_hazard", False):
        config["task"]["reward"]["land_collision_penalty"] = -1000.0

    return config