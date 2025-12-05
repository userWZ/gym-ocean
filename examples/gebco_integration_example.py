"""
Example: Integrating GEBCO data with gym-ocean environment

This example shows how to:
1. Load GEBCO bathymetry data
2. Create an ocean environment with real terrain
3. Check AUV collisions with terrain
4. Generate terrain-aware paths
"""

import numpy as np
import matplotlib.pyplot as plt
from gym_ocean.environment.terrain.gebco_manager import GEBCOManager
from gym_ocean.environment.terrain import Terrain, TerrainPresets
from gym_ocean.core.world_config import WorldConfig, TerrainConfig
from gym_ocean.navigation.path_following import generate_waypoints
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def load_gebco_example():
    """Example 1: Loading GEBCO data directly"""
    print("=" * 60)
    print("Example 1: Loading GEBCO Data")
    print("=" * 60)

    # Path to GEBCO data
    gebco_path = './data/GEBCO_2024_Taiwan_NE.nc'

    if os.path.exists(gebco_path):
        # Load GEBCO data
        gebco = GEBCOManager(
            filepath=gebco_path,
            lon_bounds=(121.9, 122.5),  # 您选择的区域
            lat_bounds=(24.7, 25.3),
            resolution=200
        )

        # Get statistics
        stats = gebco.get_statistics()
        print(f"Area: {stats['area_km2']:.1f} km²")
        print(f"Ocean ratio: {stats['ocean_ratio']*100:.1f}%")
        print(f"Depth range: {stats['depth_stats']['min_m']:.0f} - {stats['depth_stats']['max_m']:.0f}m")

        # Check some positions
        positions = [
            (5000, 5000, -50),    # Center
            (0, 0, -20),          # Corner
            (10000, 15000, -100)  # Another position
        ]

        print("\nPosition checks:")
        for x, y, z in positions:
            collision = gebco.check_collision(x, y, z, seafloor_margin=10)
            depth = gebco.get_depth_at_latlon(25.0, 122.0)
            print(f"  ({x:>5}, {y:>5}, {z:>3}): {collision['type']} (clearance: {collision['clearance']:.1f}m)")

        # Visualize
        visualize_gebco(gebco)

        return gebco
    else:
        print(f"GEBCO file not found at {gebco_path}")
        print("Please download GEBCO data from: https://download.gebco.net/")
        return None


def terrain_integration_example():
    """Example 2: Using Terrain with GEBCO data"""
    print("\n" + "=" * 60)
    print("Example 2: Terrain Integration")
    print("=" * 60)

    # Method 1: Direct GEBCO loading (if file exists)
    gebco_path = './data/GEBCO_2024_Taiwan_NE.nc'

    if os.path.exists(gebco_path):
        terrain = Terrain.from_gebco(
            filepath=gebco_path,
            lon_bounds=(121.9, 122.5),
            lat_bounds=(24.7, 25.3),
            resolution=200
        )
        print("Loaded real GEBCO terrain")
    else:
        # Method 2: Use preset terrain (fallback)
        print("Using preset terrain (no GEBCO file found)")
        terrain = TerrainPresets.continental_slope(
            x_bounds=(0, 20000),
            y_bounds=(0, 20000),
            shallow_z=-50,
            deep_z=-1500
        )

    # Check terrain properties
    print(f"\nTerrain properties:")
    print(f"  Bounds: X=[{terrain.x_min:.0f}, {terrain.x_max:.0f}]m")
    print(f"          Y=[{terrain.y_min:.0f}, {terrain.y_max:.0f}]m")
    print(f"  Grid size: {terrain.terrain_data.shape}")
    print(f"  Depth range: {-terrain.terrain_data.max():.0f} to {-terrain.terrain_data.min():.0f}m")

    # Test path validation
    print("\nPath validation:")
    waypoints = np.array([
        [2000, 2000, -50],
        [10000, 10000, -200],
        [18000, 18000, -100]
    ])

    is_valid, violations = terrain.is_path_valid(
        waypoints,
        seafloor_margin=10,
        surface_margin=5
    )

    print(f"Path valid: {is_valid}")
    if not is_valid:
        print(f"Violations: {violations}")

        # Constrain path
        safe_waypoints = terrain.constrain_waypoints(
            waypoints,
            seafloor_margin=10,
            surface_margin=5
        )
        print("Path constrained to safe depths")

    return terrain


def world_config_example():
    """Example 3: Using WorldConfig with GEBCO terrain"""
    print("\n" + "=" * 60)
    print("Example 3: WorldConfig Integration")
    print("=" * 60)

    # Create world with real terrain (if available)
    gebco_path = './data/GEBCO_2024_Taiwan_NE.nc'

    if os.path.exists(gebco_path):
        world_config = WorldConfig.create(
            path={
                'type': 'random_3d',
                'n_waypoints': 6,
                'depth_range': (-100, -30),
                'spread': 15000  # 15km spread
            },
            ocean='moderate',
            obstacles='sparse',
            terrain={
                'preset': 'custom',
                'data_source': gebco_path,
                'lon_bounds': (121.9, 122.5),
                'lat_bounds': (24.7, 25.3),
                'resolution': 150
            }
        )
    else:
        # Fallback with generated terrain
        world_config = WorldConfig.create(
            path='random_3d',
            ocean='moderate',
            obstacles='sparse',
            terrain='continental_slope'
        )

    # Generate world
    world = world_config.generate()

    print(f"Generated world with:")
    print(f"  Path points: {len(world.path.waypoints) if hasattr(world.path, 'waypoints') else 'N/A'}")
    print(f"  Obstacles: {len(world.obstacles)}")
    print(f"  Terrain bounds: {world.terrain.x_max:.0f}×{world.terrain.y_max:.0f}m")

    # Check initial state safety
    initial_pos = world.initial_state[0:3]
    is_safe = world.terrain.is_above_seafloor(
        initial_pos[0], initial_pos[1], initial_pos[2], margin=10
    )
    print(f"  Initial position safe: {is_safe}")

    return world


def environment_integration_example():
    """Example 4: Full environment setup with terrain checking"""
    print("\n" + "=" * 60)
    print("Example 4: Environment Integration")
    print("=" * 60)

    # Import environment
    try:
        from gym_ocean import AUVEnv, get_default_config

        # Get default config
        config = get_default_config()

        # Create terrain
        gebco_path = './data/GEBCO_2024_Taiwan_NE.nc'
        if os.path.exists(gebco_path):
            config['terrain'] = {
                'type': 'from_gebco',
                'filepath': gebco_path,
                'lon_bounds': (121.9, 122.5),
                'lat_bounds': (24.7, 25.3)
            }
        else:
            # Use generated terrain
            config['terrain'] = {
                'type': 'preset',
                'preset': 'continental_slope'
            }

        # Create environment
        env = AUVEnv(config=config)

        print("Environment created successfully")

        # Test a few steps
        print("\nTesting environment steps:")
        obs, info = env.reset()
        print(f"  Initial observation shape: {obs.shape}")

        # Check safe action space
        safe_actions = []
        for _ in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)

            # Check if AUV hit terrain
            auv_pos = env.auv.state[0:3]
            terrain_clearance = env.terrain.get_clearance(*auv_pos)

            if terrain_clearance < 0:
                print(f"  WARNING: Terrain collision at step {env.t}")
            else:
                safe_actions.append(action)

            if terminated or truncated:
                break

        print(f"  Safe actions: {len(safe_actions)}/10")

        env.close()

    except ImportError as e:
        print(f"Environment import failed: {e}")
        print("Make sure gymnasium is installed: pip install gymnasium")


def visualize_gebco(gebco: GEBCOManager):
    """Visualize GEBCO data"""
    plt.figure(figsize=(15, 5))

    # Plot 1: Original terrain
    plt.subplot(1, 3, 1)
    plt.imshow(gebco.terrain_data.T, cmap='terrain', origin='lower')
    plt.title('Original Terrain (m)')
    plt.colorbar(label='Z (m)')

    # Plot 2: Ocean only
    plt.subplot(1, 3, 2)
    ocean_data = np.where(gebco.ocean_mask, gebco.terrain_data, np.nan)
    plt.imshow(ocean_data.T, cmap='ocean', origin='lower')
    plt.title('Ocean Only')
    plt.colorbar(label='Depth (m)')

    # Plot 3: Depth profile
    plt.subplot(1, 3, 3)
    x_center = gebco.x_coords[len(gebco.x_coords)//2]
    profile = gebco.terrain_data[:, len(gebco.x_coords)//2]
    plt.plot(gebco.y_coords, -profile)
    plt.xlabel('Y (m)')
    plt.ylabel('Depth (m)')
    plt.title('Depth Profile (Center Line)')
    plt.grid(True)

    plt.tight_layout()
    plt.show()


def main():
    """Main function to run all examples"""
    print("GEBCO Integration Example for gym-ocean")
    print("=" * 60)

    # Create data directory if it doesn't exist
    os.makedirs('./data', exist_ok=True)

    # Run examples
    gebco = load_gebco_example()
    terrain = terrain_integration_example()
    world = world_config_example()
    environment_integration_example()

    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)

    # Recommendations
    print("\nRecommendations:")
    print("1. Download GEBCO data from: https://download.gebco.net/")
    print("2. Save as: ./data/GEBCO_2024_Taiwan_NE.nc")
    print("3. Use lon_bounds=(121.9, 122.5), lat_bounds=(24.7, 25.3)")
    print("4. Set appropriate safety margins (10-20m for seafloor)")
    print("5. Consider AUV depth limits when setting paths")


if __name__ == "__main__":
    main()