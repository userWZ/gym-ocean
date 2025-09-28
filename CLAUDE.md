# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is **gym_Ocean**, a Gymnasium-based reinforcement learning environment for training Autonomous Underwater Vehicles (AUVs) in 3D path following and obstacle avoidance tasks. The environment provides realistic ocean simulation with currents, obstacles, and energy constraints.

## Development Commands

### Running Tests and Examples
```bash
# Run a training episode with visualization
python utils/interactive_visualization.py

# Analyze energy consumption
python utils/energy_analysis.py

# Test ocean visualization
python utils/ocean_visualization.py
```

### Common Python Imports
```python
import gymnasium as gym
import gym_auv  # Main package import
from gym_auv.envs import PathColav3d
from gym_auv.objects.auv3d import AUV3D
from gym_auv.utils.visualization import EnvironmentVisualizer
```

## Architecture

### Core Components

1. **Environment System (`envs/`)**
   - `PathColav3d`: Main RL environment implementing Gymnasium interface with 3D path tracking, obstacle avoidance, reward functions, and sensor simulation
   - `scenarios.py`: Contains 5 difficulty levels (beginner → expert) with different obstacle counts, current strengths, and path complexities
   - `safety_gym_adapter.py`: Adapter for Safety Gym compatibility

2. **Object Models (`objects/`)**
   - `auv3d.py`: 6-DOF AUV dynamics model with hydrodynamics, control surfaces, and propulsion
   - `path3d.py`: 3D path representation and tracking algorithms
   - `obstacle3d.py`: Static and dynamic obstacle models with collision detection
   - `current3d.py`: Ocean current field modeling
   - `QPMI.py`: Quasi-Polynomial Monotone Interpolation for smooth path generation

3. **Utilities (`utils/`)**
   - `visualization.py`, `ocean_visualization.py`: Real-time 3D visualization using matplotlib
   - `controllers.py`: PI/PID controllers for low-level control
   - `energy_analysis.py`: Power consumption modeling and efficiency metrics
   - `seafloor_terrain.py`: Procedural seafloor generation
   - `state_space_3d.py`: State space representations and transformations

### Key Design Patterns

- **Configuration System**: Uses dictionary-based configs passed to `PathColav3d.__init__()`. The `enable_energy_constraint` flag controls energy-related features.
- **Observation Space**: 252-dimensional vector containing AUV states, path errors, sonar readings, and optional energy metrics
- **Action Space**: 3D continuous actions [thrust, rudder, elevator] normalized to [0,1] and [-1,1]
- **Reward Structure**: Multi-objective with configurable weights for path following, collision avoidance, stability, control effort, and energy efficiency

### Sensor System
- 15×15 sonar array providing 225 distance measurements
- Configurable scanning angles (default: ±60° horizontal, ±20° vertical)
- Returns normalized distances (0=obstacle at sensor, 1=no obstacle detected)

## Important Implementation Details

- The environment uses Gymnasium (not legacy Gym) API with `terminated` and `truncated` flags
- Energy constraints can be disabled via `enable_energy_constraint=False` in config
- Scenarios progressively increase difficulty through obstacle count, current strength, and path complexity
- Visualization runs in separate matplotlib windows for real-time rendering
- The QPMI interpolation ensures C2 continuity for smooth path generation