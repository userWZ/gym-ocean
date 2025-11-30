"""
Pytest configuration and shared fixtures for gym-ocean tests.
"""

import sys
import os
from pathlib import Path

import pytest
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


# ============================================================================
# Configuration Fixtures
# ============================================================================

@pytest.fixture
def basic_config():
    """Basic configuration dictionary for testing."""
    return {
        'step_size': 0.1,
        'max_t_steps': 1000,
        'min_reward': -50.0,
        'sensor_suite': [15, 15],
        'sensor_span': [120, 40],
        'sonar_range': 15.0,
        'n_waypoints': 5,
        'la_dist': 10.0,
        'cruise_speed': 1.0,
        'accept_rad': 5.0,
    }


@pytest.fixture
def auv_config():
    """AUV configuration for testing."""
    from gym_ocean.vehicles.auv import AUVConfig
    return AUVConfig(
        step_size=0.1,
        mass=30.5,
        max_thrust=100.0,
    )


# ============================================================================
# Component Fixtures
# ============================================================================

@pytest.fixture
def auv_instance(auv_config):
    """Create AUV instance for testing."""
    from gym_ocean.vehicles.auv import AUV
    auv = AUV(auv_config)
    auv.reset()
    return auv


@pytest.fixture
def path_follower():
    """Create PathFollower instance for testing."""
    from gym_ocean.navigation import PathFollower
    tracker = PathFollower(lookahead_distance=10.0)
    tracker.reset()
    return tracker


@pytest.fixture
def waypoint_manager():
    """Create WaypointManager with default waypoints."""
    from gym_ocean.navigation import WaypointManager
    waypoints = np.array([
        [0, 0, -10],
        [50, 0, -10],
        [100, 0, -10],
        [150, 50, -15],
        [200, 50, -20],
    ])
    return WaypointManager(waypoints, acceptance_radius=5.0)


@pytest.fixture
def episode_manager(basic_config):
    """Create EpisodeManager for testing."""
    from gym_ocean.simulation import EpisodeManager
    manager = EpisodeManager(basic_config)
    manager.reset()
    return manager


@pytest.fixture
def physics_engine(basic_config):
    """Create PhysicsEngine for testing."""
    from gym_ocean.simulation import AnalyticalPhysicsEngine
    engine = AnalyticalPhysicsEngine(basic_config)
    engine.reset()
    return engine


# ============================================================================
# Primary Task Fixtures (New Architecture)
# ============================================================================

@pytest.fixture
def task_config():
    """Configuration for task testing."""
    return {
        'max_steps': 1000,
        'max_cross_track_error': 20.0,
        'energy_budget': 1000.0,
        'progress_weight': 5.0,
        'accuracy_weight': 2.0,
    }


@pytest.fixture
def path_following_primary_task(task_config):
    """Create PathFollowingPrimaryTask for testing."""
    from gym_ocean.tasks import PathFollowingPrimaryTask
    task = PathFollowingPrimaryTask(task_config)
    task.reset(path_length=100.0)
    return task


@pytest.fixture
def hover_primary_task(task_config):
    """Create HoverPrimaryTask for testing."""
    from gym_ocean.tasks import HoverPrimaryTask
    task = HoverPrimaryTask(task_config)
    task.reset(target_position=np.array([0, 0, -10]))
    return task


# ============================================================================
# Reward/Cost Component Fixtures
# ============================================================================

@pytest.fixture
def reward_composer():
    """Create RewardComposer for testing."""
    from gym_ocean.rewards import create_reward_composer
    return create_reward_composer(
        components=['tracking', 'energy'],
        weights={'tracking': 1.0, 'energy': 0.1}
    )


@pytest.fixture
def cost_composer():
    """Create CostComposer for testing."""
    from gym_ocean.rewards import create_cost_composer
    return create_cost_composer(
        components=['collision', 'velocity']
    )


# ============================================================================
# Test Data Fixtures
# ============================================================================

@pytest.fixture
def sample_state():
    """Sample vehicle state for testing."""
    return np.array([
        0, 0, -10,  # position
        0, 0, 0,    # attitude
        1, 0, 0,    # velocity
        0, 0, 0,    # angular velocity
    ])


@pytest.fixture
def sample_action():
    """Sample action for testing."""
    return np.array([0.5, 0.1, -0.05])


@pytest.fixture
def sample_waypoints():
    """Sample waypoints for path testing."""
    return np.array([
        [0, 0, -10],
        [50, 0, -10],
        [100, 50, -15],
    ])


# ============================================================================
# Random Seed Fixture
# ============================================================================

@pytest.fixture(autouse=True)
def reset_random_seed():
    """Reset random seed before each test for reproducibility."""
    np.random.seed(42)
    yield
    # Cleanup after test if needed


# ============================================================================
# Pytest Configuration
# ============================================================================

def pytest_configure(config):
    """Configure pytest."""
    # Add custom markers
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests"
    )
