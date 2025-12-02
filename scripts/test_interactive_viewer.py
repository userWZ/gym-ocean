#!/usr/bin/env python3
"""
Test interactive 3D ocean viewer.

Usage:
    python scripts/test_interactive_viewer.py

Controls:
    - Left mouse button: Rotate view
    - Scroll wheel: Zoom in/out
    - Right mouse button: Pan view
    - R key: Reset camera
    - Q key: Quit
"""

import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gym_ocean import AUVEnv
from gym_ocean.utils.visualization import show_ocean_interactive, Ocean3DConfig, Ocean3DViewer


def main():
    print("=" * 60)
    print("Interactive 3D Ocean Viewer Test")
    print("=" * 60)
    print()
    print("Controls:")
    print("  - Left mouse button drag: Rotate view")
    print("  - Scroll wheel: Zoom in/out")
    print("  - Right mouse button drag: Pan view")
    print("  - R key: Reset camera position")
    print("  - Q key: Quit viewer")
    print()

    # Create environment
    print("Creating environment...")
    env = AUVEnv(task='path_following')
    env.reset()

    # Run a few steps to create a trajectory
    print("Running simulation steps...")
    for _ in range(50):
        action = env.action_space.sample() * 0.3
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

    print()
    print("Opening interactive 3D viewer...")
    print("(Close the window or press Q to exit)")
    print()

    # Option 1: Simple usage
    # show_ocean_interactive(env)

    # Option 2: Custom configuration
    config = Ocean3DConfig(
        show_water_surface=True,
        water_opacity=0.35,
        wave_amplitude=1.5,
        show_underwater_volume=True,
        underwater_opacity=0.06,
        show_current=True,
        current_density=4,
        path_line_width=5.0,
        obstacle_opacity=0.7,
    )

    viewer = Ocean3DViewer(config)
    viewer.plot_environment(env, show=True, interactive=True)

    print("Viewer closed.")


if __name__ == '__main__':
    main()
