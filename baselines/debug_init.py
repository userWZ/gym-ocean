#!/usr/bin/env python3
"""Debug script to check initial state and path generation."""

import sys
from pathlib import Path
import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from gym_ocean.config import create_env_from_config

# Create environment
scenario = "path_following/terrain_following/stage1_basic"
env = create_env_from_config(scenario)

# Reset and check
obs, info = env.reset(seed=42)

print("=" * 60)
print("ENVIRONMENT DEBUG INFO")
print("=" * 60)

print("\n1. INITIAL STATE")
print(f"   Vehicle Position: {env.vehicle.position}")
print(f"   Vehicle Attitude: {np.rad2deg(env.vehicle.attitude)} deg")
print(f"   Vehicle Velocity: {env.vehicle.velocity}")

print("\n2. PATH INFO")
if env.path is not None:
    waypoints = env.path.waypoints
    print(f"   Number of waypoints: {len(waypoints)}")
    print(f"   First waypoint: {waypoints[0]}")
    print(f"   Last waypoint: {waypoints[-1]}")
    print(f"   Path length: {env.path.length:.2f}m")
    
print("\n3. TERRAIN INFO")
if env.terrain is not None:
    print(f"   Terrain bounds: {env.terrain.bounds}")
    print(f"   Min seafloor z: {env.terrain.min_seafloor_z}")
    print(f"   Seafloor at (0,0): {env.terrain.get_seafloor_z(0, 0)}")

print("\n4. BOUNDS INFO")
if env.bounds is not None:
    print(f"   X bounds: ({env.bounds.x_min}, {env.bounds.x_max})")
    print(f"   Y bounds: ({env.bounds.y_min}, {env.bounds.y_max})")

print("\n5. WORLD METADATA")
print(f"   {info.get('world', {})}")

print("\n6. DISTANCE CHECK")
start_pos = env.vehicle.position
first_wp = env.path.waypoints[0] if env.path else np.zeros(3)
dist = np.linalg.norm(start_pos - first_wp)
print(f"   Distance from vehicle to first waypoint: {dist:.2f}m")

# Run a few steps to see speed
print("\n7. SPEED TEST (10 steps)")
for i in range(10):
    action = np.array([0.8, 0.0, 0.0])  # Forward thrust
    obs, reward, term, trunc, info = env.step(action)
    if i == 0 or i == 9:
        speed = np.linalg.norm(env.vehicle.velocity[:3])
        print(f"   Step {i+1}: speed={speed:.3f} m/s, pos={env.vehicle.position}")

env.close()
