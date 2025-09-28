"""
gym-ocean: A Gymnasium environment for underwater vehicle navigation and control.
"""

from gymnasium.envs.registration import register
from gym_ocean.config import get_default_config, get_scenario_config

# Version info
__version__ = "0.1.0"

# Get default configuration
default_config = get_default_config()

# Register the main environment
register(
    id='OceanPathColav-v0',
    entry_point='gym_ocean.envs:PathColav3d',
    kwargs={'env_config': default_config},
    max_episode_steps=2000,
)

# Register scenario variations
scenarios = ['beginner', 'intermediate', 'proficient', 'advanced', 'expert']
for scenario in scenarios:
    scenario_config = get_scenario_config(scenario)
    register(
        id=f'OceanPathColav-{scenario}-v0',
        entry_point='gym_ocean.envs:PathColav3d',
        kwargs={'env_config': scenario_config, 'scenario': scenario},
        max_episode_steps=2000,
    )

# Make environment classes available at package level
from gym_ocean.envs import PathColav3d

__all__ = ['PathColav3d', 'get_default_config', 'get_scenario_config']


