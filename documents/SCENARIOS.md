# Gym-Ocean Scenarios Documentation

## Overview

Gym-Ocean provides a variety of underwater vehicle navigation scenarios for reinforcement learning research. Each scenario is designed with specific challenges and learning objectives. Scenarios are organized into four categories: Training, Moving Obstacles, Missions, and Test.

## Environment Naming Convention

Environments are created using the following pattern:
- **Format**: `gym.make('Ocean-{scenario_name}-v0')`

## Scenario Categories

### 1. Training Scenarios (Progressive Difficulty)

These scenarios provide a graduated learning curriculum, progressively introducing complexity.

#### **Beginner** (`Ocean-beginner-v0`)
- **Difficulty**: ⭐
- **Description**: Basic path following without obstacles
- **Features**:
  - Simple waypoint navigation
  - No obstacles
  - No ocean currents
  - Ideal for initial policy training
- **Use Case**: Learning basic navigation and control

#### **Intermediate** (`Ocean-intermediate-v0`)
- **Difficulty**: ⭐⭐
- **Description**: Path following with static obstacles
- **Features**:
  - Waypoint navigation
  - Static obstacles placed along the path
  - One obstacle at path midpoint
  - Additional 5 obstacles in path segments
  - No ocean currents
- **Use Case**: Learning obstacle avoidance while maintaining path following

#### **Proficient** (`Ocean-proficient-v0`)
- **Difficulty**: ⭐⭐⭐
- **Description**: Path following with more strategic obstacle placement
- **Features**:
  - Waypoint navigation
  - 10 strategically placed obstacles
  - Obstacles concentrated in critical path segments (1/3 to 2/3 of path)
  - Overlap prevention algorithm ensures realistic obstacle distribution
  - No ocean currents
- **Use Case**: Advanced obstacle avoidance with constrained maneuvering space

#### **Advanced** (`Ocean-advanced-v0`)
- **Difficulty**: ⭐⭐⭐⭐
- **Description**: Path following with many randomly distributed obstacles
- **Features**:
  - Waypoint navigation
  - 15 total obstacles
  - Mix of path-aligned and randomly distributed obstacles
  - Complex navigation challenges
  - No ocean currents
- **Use Case**: Mastering complex navigation in cluttered environments

#### **Expert** (`Ocean-expert-v0`)
- **Difficulty**: ⭐⭐⭐⭐⭐
- **Description**: Maximum difficulty with obstacles and ocean currents
- **Features**:
  - All features from Advanced scenario
  - Dynamic ocean currents with random initialization
  - Current velocity: 0.5-1.0 m/s
  - Random current direction (horizontal and vertical components)
  - Control penalty enabled (encourages energy efficiency)
- **Use Case**: Real-world simulation with environmental disturbances

### 2. Moving Obstacles Scenarios

Scenarios with dynamic obstacles that move during simulation.

#### **Moving Linear** (`Ocean-moving_linear-v0`)
- **Difficulty**: ⭐⭐⭐
- **Description**: Obstacles moving in straight lines
- **Features**:
  - 5 moving obstacles
  - Linear velocity patterns
  - Random initial positions and velocities
  - Constant depth movement (no vertical motion)
- **Use Case**: Learning to predict and avoid moving hazards

### 3. Mission Scenarios

Specialized scenarios with specific mission objectives and constraints.

#### **Energy Efficient** (`Ocean-energy_efficient-v0`)
- **Difficulty**: ⭐⭐⭐
- **Description**: Mission emphasizing energy efficiency
- **Features**:
  - Extended path with 10 waypoints
  - High control penalty (5.0x normal)
  - 3 obstacles for moderate challenge
  - Success metric: total energy consumption
- **Use Case**: Learning energy-optimal navigation strategies

### 4. Test Scenarios

Scenarios designed for testing specific capabilities.

#### **Horizontal** (`Ocean-horizontal-v0`)
- **Difficulty**: ⭐
- **Description**: Test horizontal movement capabilities
- **Features**:
  - Fixed depth navigation (z = -25m)
  - 5 waypoints in horizontal plane
  - No obstacles
  - No currents
- **Use Case**: Testing 2D navigation algorithms or horizontal control systems

## Technical Specifications

### Common Parameters
- **Observation Space**: 242-dimensional continuous vector (252 with energy constraints)
- **Action Space**: 3-dimensional continuous vector [thrust, rudder, elevator]
- **Episode Length**: Maximum 2000 steps
- **Coordinate System**: NED (North-East-Down)

### Obstacle Properties
- **Radius Range**: 4-10 meters
- **Minimum Separation**: 5 meters (between obstacles and from target)
- **Detection**: 15x15 sonar sensor array with 120° horizontal and 40° vertical FOV

### Ocean Current Properties (Expert scenario only)
- **Velocity Range**: 0.5-1.0 m/s
- **Direction**: Random 3D orientation
- **Damping Factor (μ)**: 0.2
- **Update Frequency**: Every simulation step

## Usage Examples

### Python Code

```python
import gymnasium as gym
import gym_ocean

# Create a beginner environment
env = gym.make('Ocean-beginner-v0')

# Reset environment
obs, info = env.reset()

# Run simulation loop
for _ in range(1000):
    action = env.action_space.sample()  # Random action
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

### Custom Configuration

```python
from gym_ocean import PathColav3d
from gym_ocean.config import get_default_config

# Get default configuration
config = get_default_config()

# Modify parameters
config['enable_energy_constraint'] = False
config['max_t_steps'] = 500
config['n_waypoints'] = 7

# Create environment with custom config
env = PathColav3d(env_config=config, scenario='intermediate')
```

## Scenario Selection Guidelines

### For Reinforcement Learning Training
1. **Start with**: `beginner` - Learn basic control
2. **Progress to**: `intermediate` - Add obstacle avoidance
3. **Then**: `proficient` → `advanced` - Increase complexity
4. **Finally**: `expert` - Add environmental disturbances

### For Specific Research Areas
- **Path Planning**: Use `horizontal` for 2D algorithms
- **Energy Optimization**: Use `energy_efficient`
- **Dynamic Environments**: Use `moving_linear`
- **Robustness Testing**: Use `expert` with maximum disturbances

### For Curriculum Learning
Implement automated curriculum progression:
```python
scenarios = ['beginner', 'intermediate', 'proficient', 'advanced', 'expert']
for scenario in scenarios:
    env = gym.make(f'Ocean-{scenario}-v0')
    # Train until performance threshold reached
    # Then move to next scenario
```

## Performance Metrics

### Standard Metrics
- **Path Following Error**: Cross-track and along-track errors
- **Completion Rate**: Percentage of waypoints reached
- **Collision Rate**: Frequency of obstacle collisions
- **Time to Complete**: Steps required to reach all waypoints

### Scenario-Specific Metrics
- **Energy Efficiency** (energy_efficient): Total control effort used
- **Current Compensation** (expert): Ability to maintain path in currents
- **Horizontal Accuracy** (horizontal): 2D navigation precision

## Adding Custom Scenarios

To add a new scenario:

1. Create a new file in the appropriate category folder:
```python
# envs/scenarios/training/custom.py
from ..base import BaseScenario, ScenarioConfig

class CustomScenario(BaseScenario):
    name = "custom"
    category = "training"
    description = "Custom training scenario"
    difficulty = 3

    def generate(self) -> ScenarioConfig:
        config = self.create_basic_scenario()
        # Add custom modifications
        return config
```

2. The scenario will be automatically discovered and registered as `Ocean-custom-v0`

## Future Scenarios (Planned)

- **Moving Circular**: Obstacles with circular motion patterns
- **Moving Random**: Obstacles with random walk patterns
- **Search and Rescue**: Time-critical waypoint visitation
- **Inspection Task**: Precise positioning at multiple locations
- **Emergency Surface**: Rapid ascent scenarios
- **Vertical Test**: Deep diving and surfacing tests

## References

For more information about the underlying dynamics and control systems, refer to:
- AUV dynamics model: Based on 6-DOF rigid body dynamics
- Path planning: Quadratic Programming with Multiple Inputs (QPMI)
- Sensor model: Simulated multibeam sonar with configurable FOV
- Ocean current model: Stochastic process with bounded velocities