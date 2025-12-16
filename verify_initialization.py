
import numpy as np
from gym_ocean.envs import PathFollowingEnv
from gym_ocean.config import load_env_config, EnvironsConfig

def verify_safety():
    print("Verifying AUV-Obstacle Safety Distance...")
    
    # Configure environment with obstacles
    config = load_env_config()
    config.env = EnvironsConfig.create(
        ocean='calm',
        terrain='flat',
    )
    # Configure task with obstacles
    config.task_config = {
        'path': {'type': 'straight'},
        'obstacles': {
            'count': 10, 
            'radius_min': 2.0, 
            'radius_max': 5.0, 
            'placement': 'random',
            'moving': True,
            'moving_ratio': 1.0,
        }
    }
    
    env = PathFollowingEnv(env_config=config, render_mode=None)
    
    n_trials = 20
    collisions = 0
    min_safety_margin = 0.0
    
    print(f"Running {n_trials} trials...")
    
    for i in range(n_trials):
        obs, info = env.reset(seed=42+i)
        
        vehicle_pos = env.vehicle.position
        vehicle_radius = env.vehicle.radius if hasattr(env.vehicle, 'radius') else 1.0
        
        min_dist = float('inf')
        closest_obs = None
        
        for obs in env.obstacles:
            dist = np.linalg.norm(vehicle_pos - obs.position)
            surface_dist = dist - obs.radius - vehicle_radius
            
            if surface_dist < min_dist:
                min_dist = surface_dist
                closest_obs = obs
        
        print(f"Trial {i}: Min Surface Distance = {min_dist:.2f}m")
        
        if min_dist < 0:
            print(f"  FAILED! Collision detected with obstacle at {closest_obs.position}")
            collisions += 1
        elif min_dist < 5.0:
            print(f"  WARNING: Close proximity (< 5m)")
            
    if collisions == 0:
        print("\nSUCCESS: No collisions detected on initialization.")
    else:
        print(f"\nFAILURE: {collisions} collisions detected!")

    env.close()

if __name__ == "__main__":
    verify_safety()
