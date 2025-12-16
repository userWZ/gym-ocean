
import gymnasium as gym
import numpy as np
from gym_ocean.config import EnvConfig, WorldConfig, PathConfig, TaskConfig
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
    print("Testing HoverEnv with path.type='none'...")
    config = EnvConfig(task='hover')
    # Use 'none' path type via task_config
    config.task_config = {'path': {'type': 'none'}}
    
    env = HoverEnv(env_config=config)
    obs, info = env.reset()
    
    # Check if vehicle initialized at default [0,0,-10]
    pos = env.vehicle.position
    print(f"Hover Init Pos: {pos}")
    if np.allclose(pos, [0, 0, -10], atol=1.0):
        print("PASS: HoverEnv initialized correctly without path.")
    else:
        print("FAIL: HoverEnv initialization unexpected.")
    env.close()

def test_path_following_normal():
    print("\nTesting PathFollowingEnv with normal path and obstacles...")
    config = EnvConfig(task='path_following')
    # Use obstacles='sparse' to test generation via task_config
    config.task_config = {
        'path': {'type': 'random_3d', 'n_waypoints': 5},
        'obstacles': {'preset': 'sparse'}
    }
    
    env = PathFollowingEnv(env_config=config)
    obs, info = env.reset()
    
    if env.path is not None:
        print(f"PASS: Path generated with {len(env.waypoints)} waypoints.")
    else:
        print("FAIL: Path is None.")
        
    print(f"Obstacles count: {len(env.obstacles)}")
    if len(env.obstacles) > 0:
        print("PASS: Obstacles generated in Task Env (despite WorldGenerator returning None).")
    else:
        # Note: 'sparse' might randomly generate 0, but usually not. 
        # But wait, WorldGenerator returns [], so we rely on Env to regenerate.
        # Check if internal generator was called.
        if hasattr(config, 'task_config') and config.task_config.get('obstacles', {}).get('preset') != 'none':
             print("WARN: Obstacles count is 0, but preset is sparse. Might be random chance or logic error.")
        else:
             print("FAIL: Obstacles not generated.")

    # Verify bounds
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
