# Gym-Ocean Project Structure

> **Updated**: 2025-12-07
> **Version**: 2.0 (Post-separation)
> **Status**: Environment package only

## Overview

Gym-Ocean is a **Gymnasium environment package** for underwater vehicle (AUV) navigation and control. As of 2025-12-07, all training algorithms and research code have been moved to the separate [safe-curriculum-learning](../safe-curriculum-learning) project.

## Project Scope

**Included** (Environment-related):
- ✅ AUV dynamics and kinematics
- ✅ Ocean environment models (currents, waves, eddies)
- ✅ Task definitions (path following, hover, etc.)
- ✅ Vehicle models (NTNU, Remus100)
- ✅ Gymnasium environment interfaces
- ✅ Configuration system
- ✅ Visualization utilities
- ✅ Environment demos

**Excluded** (Moved to safe-curriculum-learning):
- ❌ Training algorithms (SCL, Safe RL)
- ❌ Baseline implementations
- ❌ Experiment scripts
- ❌ Paper planning documents

## Directory Structure

```
gym-ocean/
├── gym_ocean/                      # Main package
│   ├── __init__.py                # Package initialization & env registration
│   │
│   ├── environment/               # Ocean environment models
│   │   ├── ocean/                # Ocean currents, waves, eddies
│   │   │   ├── simple_ocean.py   # Simple uniform current
│   │   │   ├── jonswap_ocean.py  # JONSWAP wave spectrum
│   │   │   └── components/       # Wave spectrum, eddy models
│   │   ├── terrain/              # Seafloor terrain
│   │   │   └── gebco/            # GEBCO integration
│   │   └── obstacles/            # Obstacle definitions
│   │
│   ├── envs/                      # Gymnasium environments
│   │   ├── auv_env.py            # Main AUVEnv class
│   │   ├── components/           # Auto-thrust controller, etc.
│   │   ├── rewards/              # Reward components
│   │   ├── world/                # World configuration
│   │   └── wrappers/             # SafeRL wrapper, etc.
│   │
│   ├── tasks/                     # Task definitions
│   │   ├── base.py               # Base task interface
│   │   ├── registry.py           # Task factory
│   │   ├── path_following/       # Path following task
│   │   ├── hover/                # Station-keeping task
│   │   ├── trajectory_tracking/  # Trajectory tracking task
│   │   ├── docking/              # Docking task
│   │   └── area_coverage/        # Area coverage task
│   │
│   ├── vehicles/                  # Vehicle models
│   │   ├── vehicle.py            # Base vehicle class
│   │   ├── integrators.py        # Numerical integrators
│   │   ├── ntnu/                 # NTNU AUV model
│   │   │   ├── ntnu.py
│   │   │   ├── dynamics.py
│   │   │   └── actuators.py
│   │   └── remus100/             # Remus100 model
│   │       ├── remus100.py
│   │       ├── dynamics.py
│   │       └── actuators.py
│   │
│   ├── utils/                     # Utilities
│   │   ├── visualization/        # Rendering and visualization
│   │   ├── coordinates.py        # Coordinate transformations
│   │   └── math_utils.py         # Math utilities
│   │
│   ├── config/                    # YAML configurations
│   │   ├── defaults.yaml         # Global defaults
│   │   ├── path_following/       # Path following configs
│   │   │   ├── default.yaml
│   │   │   ├── curriculum/       # Training progression
│   │   │   ├── benchmarks/       # Performance benchmarks
│   │   │   ├── safe_rl/          # Safe RL scenarios
│   │   │   └── tests/            # Test scenarios
│   │   ├── hover/                # Hover configs
│   │   ├── trajectory_tracking/  # Trajectory tracking configs
│   │   ├── docking/              # Docking configs
│   │   └── area_coverage/        # Area coverage configs
│   │
│   └── resources/                 # Static resources
│       ├── models/               # 3D models for rendering
│       └── gebco/                # GEBCO terrain data
│
├── examples/                      # Environment usage examples
│   ├── basic_usage.py            # Basic environment usage
│   ├── navigation_tasks_demo.py  # Navigation tasks demo
│   ├── control_methods_demo.py   # Control methods demo
│   ├── ocean_gaussian_eddy_demo.py
│   ├── render_demo.py
│   ├── visualize_environment.py
│   ├── task_visualization_demo.py
│   ├── test_visualization.py
│   ├── visiual.py
│   ├── gebco_integration_example.py
│   └── advanced_trajectory_tracking_demo.py
│
├── tests/                         # Tests
│   ├── unit/                     # Unit tests
│   └── integration/              # Integration tests
│
├── documents/                     # Documentation
│   ├── architecture/             # Architecture documents
│   │   ├── 2025-11-29_architecture_overview.md
│   │   ├── 2025-11-30_architecture.md
│   │   └── 2025-11-30_architecture_refactoring.md
│   ├── guides/                   # User guides
│   │   ├── 2025-11-30_gymnasium_environment_registration_guide.md
│   │   └── ...
│   ├── changelog/                # Development changelogs
│   ├── navigation/               # Navigation system docs
│   ├── refactoring/              # Refactoring notes
│   ├── misc/                     # Miscellaneous docs
│   └── analysis/                 # Analysis documents
│
├── setup.py                       # Package installation
├── requirements.txt               # Dependencies
├── README.md                      # Project README
├── CLAUDE.md                      # Claude Code instructions
└── .gitignore                     # Git ignore

```

## Core Components

### 1. Environment Models (`environment/`)

**Ocean Models**:
- `SimpleOcean`: Uniform constant current
- `JONSWAPOcean`: Wave spectrum based ocean model
- Components: Wave spectrum, Gaussian eddies, turbulence

**Terrain**:
- GEBCO bathymetric data integration
- Procedural terrain generation

**Obstacles**:
- Static and dynamic obstacles
- Collision detection

### 2. Gymnasium Environments (`envs/`)

**Main Class**: `AUVEnv`
- Standard Gymnasium interface
- Configurable tasks, vehicles, rewards, costs
- Multiple rendering modes

**Components**:
- `AutoThrustController`: Automatic thrust control
- `RewardComponent`: Modular reward composition
- `CostComponent`: Safety cost computation
- `SafeRLWrapper`: Cost constraint wrapper

### 3. Tasks (`tasks/`)

**Available Tasks**:
- `PathFollowing`: Follow a geometric path (cross-track error)
- `Hover`: Station-keeping at a target position
- `TrajectoryTracking`: Time-parameterized trajectory following
- `Docking`: Approach and dock with target
- `AreaCoverage`: Cover a designated area

**Task Registry**: Factory pattern for task creation

### 4. Vehicles (`vehicles/`)

**Available Vehicles**:
- **NTNU AUV**: Lightweight 3D model (recommended for RL)
- **Remus100**: High-fidelity model

**Features**:
- 6-DOF dynamics
- Multiple integrators (Euler, RK4, RK45)
- Actuator models

### 5. Configuration System (`config/`)

**Hierarchy**:
```
defaults.yaml → {task}/default.yaml → preset.yaml → runtime overrides
```

**Config Categories**:
- Curriculum: `beginner` → `expert` progression
- Benchmarks: Performance evaluation scenarios
- Safe RL: Constrained RL scenarios
- Tests: Testing scenarios

### 6. Utilities (`utils/`)

**Visualization**:
- Matplotlib-based rendering
- Real-time trajectory plotting
- Environment state visualization

**Coordinate Systems**:
- NED (North-East-Down) inertial frame
- Body-fixed frame transformations

## Registered Environments

### Task-based Registration

```python
import gymnasium as gym

# Task environments (default world)
env = gym.make('Ocean-PathFollowing-v0')
env = gym.make('Ocean-Hover-v0')
env = gym.make('Ocean-TrajectoryTracking-v0')
env = gym.make('Ocean-Docking-v0')
env = gym.make('Ocean-AreaCoverage-v0')
```

### World Preset Registration

```python
# World presets (with PathFollowing task)
env = gym.make('Ocean-beginner-v0')      # Easy
env = gym.make('Ocean-intermediate-v0')  # Medium
env = gym.make('Ocean-advanced-v0')      # Hard
env = gym.make('Ocean-expert-v0')        # Expert
```

### Main Environment

```python
env = gym.make('AUV-v0')  # Default: PathFollowing + default world
```

## State Representation

**AUV State** (12-dimensional):
```
[x, y, z, φ, θ, ψ, u, v, w, p, q, r]
```
- Position: `x, y, z` (NED inertial frame)
- Orientation: `roll (φ), pitch (θ), yaw (ψ)`
- Linear velocity: `u, v, w` (body frame)
- Angular velocity: `p, q, r` (body frame)

## Action Space

**Manual Thrust** (3D):
```
[thrust, rudder, elevator]
```

**Auto Thrust** (2D, recommended):
```
[rudder, elevator]  # Thrust controlled by PI controller
```

## Key Design Patterns

1. **Strategy Pattern**: Tasks implement `PrimaryTask` interface
2. **Factory Pattern**: Task registry, vehicle factory, config loader
3. **Composition**: Vehicles compose Dynamics + Actuators
4. **Wrapper Pattern**: SafeRLWrapper for constrained RL
5. **Modular Rewards**: Composable reward components

## Dependencies

```
numpy>=1.20.0
gymnasium>=0.29.0
matplotlib>=3.5.0
pyyaml>=6.0
scipy>=1.9.0
```

## Related Projects

### safe-curriculum-learning

**Location**: `/Users/wangzihao/Projects/safe-curriculum-learning/`

**Contains**:
- Safe Curriculum Learning (SCL) implementation
- Baseline algorithms (FOCOPS, PPO-Lagrangian)
- Training and evaluation scripts
- Experiment management
- Paper planning documents

**Relationship**: Uses gym-ocean as environment dependency

## Installation

```bash
# Install gym-ocean
cd /Users/wangzihao/Projects/gym_ocean
pip install -e .

# For research (also install safe-curriculum-learning)
cd /Users/wangzihao/Projects/safe-curriculum-learning
pip install -r requirements.txt
```

## Usage Examples

### Basic Usage

```python
from gym_ocean import AUVEnv

env = AUVEnv(task='path_following', vehicle='ntnu')
obs, info = env.reset()

for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
```

### With Configuration

```python
from gym_ocean import create_env_from_config

env = create_env_from_config('path_following/curriculum/beginner')
```

### Safe RL

```python
from gym_ocean import AUVEnv, wrap_safe_rl

env = AUVEnv(
    task='path_following',
    costs=['collision', 'velocity', 'attitude']
)
safe_env = wrap_safe_rl(env)

# Training loop
obs, info = safe_env.reset()
obs, reward, term, trunc, info = safe_env.step(action)
cost = info['cost']  # For Safe RL algorithms
```

## Testing

```bash
# Run all tests
pytest tests/

# Run unit tests only
pytest tests/unit/

# Run specific test
pytest tests/unit/test_auv.py::TestAUVConfig::test_default_config
```

## Documentation

All documentation in `documents/`:
- **architecture/**: System design, component relationships
- **guides/**: User guides, integration tutorials
- **navigation/**: Path following, trajectory tracking details
- **changelog/**: Development history
- **analysis/**: Design analysis and comparisons

## Changes from v1.0

**Removed** (as of 2025-12-07):
- ❌ `gym_ocean/algorithms/` - Moved to safe-curriculum-learning
- ❌ `documents/papers/` - Moved to safe-curriculum-learning
- ❌ `experiments/safe_rl/` - Moved to safe-curriculum-learning

**Purpose**: Clean separation between environment (gym-ocean) and algorithms (safe-curriculum-learning)

## License

MIT License
