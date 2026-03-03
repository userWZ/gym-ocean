
import gymnasium as gym
import numpy as np
from gym_ocean.config import (
    Config, EnvironsConfig, PathConfig,
    HoverTaskConfig, PathFollowingTaskConfig,
)
from gym_ocean.envs.hover.env import HoverEnv
from gym_ocean.envs.path_following.env import PathFollowingEnv
from gym_ocean.envs.components.path_generator import PathGenerator

def test_imports():
    print("Testing imports...")
    try:
        pg = PathGenerator()
        print("PASS: PathGenerator imported successfully from components.")
    except ImportError as e:
        print(f"FAIL: Import error: {e}")

def test_hover_no_path():
    print("Testing HoverEnv...")
    config = Config(
        task='hover',
        task_config=HoverTaskConfig(),
    )
    
    env = HoverEnv(env_config=config)
    obs, info = env.reset()
    
    pos = env.vehicle.position
    print(f"Hover Init Pos: {pos}")
    if np.allclose(pos, [0, 0, -10], atol=1.0):
        print("PASS: HoverEnv initialized correctly.")
    else:
        print("FAIL: HoverEnv initialization unexpected.")
    env.close()

def test_path_following_normal():
    print("\nTesting PathFollowingEnv with normal path and obstacles...")
    config = Config(
        task='path_following',
        task_config=PathFollowingTaskConfig(
            path=PathConfig(type='random_3d', n_waypoints=5),
        ),
    )
    
    env = PathFollowingEnv(env_config=config)
    obs, info = env.reset()
    
    if env.path is not None:
        print(f"PASS: Path generated with {len(env.waypoints)} waypoints.")
    else:
        print("FAIL: Path is None.")
        
    print(f"Obstacles count: {len(env.obstacles)}")

    print(f"Bounds: {env.bounds}")
    if env.bounds.x_min is not None:
        print("PASS: Bounds are set.")
    else:
        print("FAIL: Bounds are None.")

    env.close()

if __name__ == "__main__":
    test_imports()
    test_hover_no_path()
    test_path_following_normal()
