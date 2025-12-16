# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Gym-Ocean is a Gymnasium environment for underwater vehicle (AUV) navigation and control. It provides a modular, extensible framework for reinforcement learning research in underwater robotics, featuring 6-DOF AUV dynamics, realistic ocean currents (including JONSWAP wave spectrum), Safe RL support, and multiple task types.

## Build and Development Commands

```bash
# Install in development mode
pip install -e .

# Install with dev dependencies
pip install -e ".[dev]"

# Install with training dependencies (stable-baselines3, torch)
pip install -e ".[training]"

# Run all tests
pytest tests/

# Run unit tests only
pytest tests/unit/

# Run integration tests only
pytest tests/integration/

# Run a specific test file
pytest tests/unit/test_auv.py

# Run a specific test class
pytest tests/unit/test_auv.py::TestAUVConfig

# Run a specific test
pytest tests/unit/test_auv.py::TestAUVConfig::test_default_config

# Run tests with coverage
pytest tests/ --cov=. --cov-report=term-missing

# Run tests by marker
pytest -m unit          # only unit tests
pytest -m integration   # only integration tests
pytest -m "not slow"    # skip slow tests

# Format code
black .

# Lint
flake8 gym_ocean/

# Type checking
mypy gym_ocean/
```

## Architecture Overview

The codebase follows SOLID principles with clear separation of concerns:

```
gym_ocean/
├── config/                      # YAML-based configuration system (Hydra-like)
│   ├── defaults.yaml            # Global simulation parameters
│   ├── path_following/          # Path following task configs
│   │   ├── default.yaml         # Task defaults
│   │   ├── curriculum/          # Training progression (beginner → expert)
│   │   ├── benchmarks/          # Performance benchmarks
│   │   ├── safe_rl/             # Constrained RL configs
│   │   └── tests/               # Test scenarios
│   ├── hover/                   # Hover task configs
│   ├── trajectory_tracking/     # Trajectory tracking configs
│   └── docking/                 # Docking task configs
├── environment/                 # Environmental models
│   ├── ocean/                   # Ocean currents (Simple, JONSWAP)
│   │   ├── components/          # Wave spectrum, current models
│   │   └── configs/             # Ocean presets
│   ├── terrain/                 # Seafloor terrain (GEBCO support)
│   └── obstacles/               # Obstacle definitions
├── envs/                        # Gymnasium environments
│   ├── auv_env.py               # Main environment (AUVEnv class)
│   ├── components/              # AutoThrustController, ThrustControlMode
│   ├── rewards/                 # RewardComponent, CostComponent composers
│   ├── world/                   # EnvironsConfig, PathConfig, OceanConfig
│   └── wrappers/                # SafeRLWrapper for constrained RL
├── tasks/                       # Primary task definitions
│   ├── base.py                  # PrimaryTask, TaskStatus abstractions
│   ├── registry.py              # Task factory and registry
│   ├── path_following/          # Path following task
│   │   ├── task.py              # PathFollowingPrimaryTask
│   │   ├── navigation/          # PathFollower, WaypointManager
│   │   └── rewards/             # Task-specific rewards
│   ├── hover/                   # Station-keeping task
│   ├── trajectory_tracking/     # Time-parameterized trajectory task
│   │   └── navigation/          # TrajectoryTracker, Trajectory
│   └── docking/                 # Docking task
├── vehicles/                    # Vehicle models and integrators
│   ├── vehicle.py               # Base Vehicle class
│   ├── integrators.py           # Euler, RK4, RK45 integrators
│   ├── ntnu/                    # NTNU AUV (recommended for RL)
│   │   ├── ntnu.py              # NTNU vehicle class
│   │   ├── dynamics.py          # NTNUDynamics
│   │   └── actuators.py         # NTNUActuators
│   └── remus100/                # Remus100 (high-fidelity)
│       ├── remus100.py          # Remus100 vehicle class
│       ├── dynamics.py          # Remus100Dynamics
│       └── actuators.py         # Remus100Actuators
├── resources/                   # Static resources
│   ├── models/                  # 3D models for rendering
│   └── gebco/                   # GEBCO terrain data
└── utils/                       # Utilities
    └── visualization/           # Rendering and visualization
```

### Key Design Patterns

- **Strategy Pattern**: Tasks (PathFollowingPrimaryTask, HoverPrimaryTask, etc.) implement the abstract `PrimaryTask` interface
- **Composition over Inheritance**: Vehicles compose Dynamics, Kinematics, Actuators
- **Factory Pattern**: Tasks via `get_primary_task()`, vehicles via `create_vehicle()`, configs via `create_env_from_config()`
- **Composable Rewards**: RewardComponent and CostComponent for flexible reward shaping

### Data Flow

1. Action → Vehicle Actuators (force/moment computation)
2. → Vehicle Dynamics (6-DOF acceleration: M⁻¹(τ - Cv - Dv - g))
3. → Integrator (RK45/RK4/Euler → velocities, positions)
4. → PrimaryTask (success/failure check, reward, termination)
5. → RewardComposer (aggregate reward components)
6. → Observation → Agent

### State Vector

AUV state is 12-dimensional: `[x, y, z, φ, θ, ψ, u, v, w, p, q, r]`

- Position: x, y, z (NED inertial frame)
- Orientation: roll (φ), pitch (θ), yaw (ψ)
- Linear velocity: u, v, w (body frame)
- Angular velocity: p, q, r (body frame)

## Usage Patterns

### Creating Environments

```python
import gymnasium as gym

# Task-based environments (recommended)
env = gym.make('Ocean-PathFollowing-v0')      # Path following task
env = gym.make('Ocean-Hover-v0')              # Station-keeping task
env = gym.make('Ocean-TrajectoryTracking-v0') # Time-parameterized trajectory
env = gym.make('Ocean-Docking-v0')            # Docking task

# World preset environments (uses PathFollowing task)
env = gym.make('Ocean-beginner-v0')           # Easy scenario
env = gym.make('Ocean-intermediate-v0')       # Medium difficulty
env = gym.make('Ocean-advanced-v0')           # Hard scenario
env = gym.make('Ocean-expert-v0')             # Expert level

# Main environment with default settings
env = gym.make('AUV-v0')

# Direct instantiation with custom configuration
from gym_ocean import AUVEnv
env = AUVEnv(task='path_following')

# With custom rewards
env = AUVEnv(
    task='path_following',
    rewards=['tracking', 'obstacle_avoidance', 'energy'],
    reward_weights={'tracking': 1.0, 'obstacle_avoidance': 2.0}
)

# Safe RL with cost constraints
env = AUVEnv(
    task='hover',
    costs=['collision', 'velocity', 'attitude']
)

# From YAML config preset
from gym_ocean import create_env_from_config
env = create_env_from_config('path_following/curriculum/beginner')
env = create_env_from_config('hover/benchmarks/hover_stability')
```

### Thrust Control Modes

```python
# Manual thrust control (3D action space: [thrust, rudder, elevator])
env = AUVEnv(task='path_following', thrust_mode='manual')

# Auto thrust control (2D action space: [rudder, elevator])
# Recommended for RL training - thrust maintained by PI controller
env = AUVEnv(task='path_following', thrust_mode='auto')
```

### Using Vehicles Directly

```python
from gym_ocean.vehicles import create_vehicle, NTNU, NTNUConfig, Remus100, Remus100Config

# Factory function (recommended)
vehicle = create_vehicle('ntnu')  # NTNU model (fast, good for RL)
vehicle = create_vehicle('remus100')  # High-fidelity model

# With custom config
vehicle = create_vehicle('ntnu', step_size=0.05)

# Direct instantiation
config = NTNUConfig(step_size=0.1)
vehicle = NTNU(config)

# Remus100 for high-fidelity simulation
config = Remus100Config(max_thrust=3.0)
vehicle = Remus100(config)

# Step simulation
vehicle.reset()
state = vehicle.step(action=np.array([0.5, 0.1, -0.05]), dt=0.1)
```

### Navigation Components

```python
# Path following (geometric path, no time)
from gym_ocean.tasks.path_following.navigation import PathFollower, WaypointManager

tracker = PathFollower(lookahead_distance=10.0)
wp_manager = WaypointManager(waypoints, acceptance_radius=5.0)

# Trajectory tracking (time-parameterized path)
from gym_ocean.tasks.trajectory_tracking.navigation import TrajectoryTracker, Trajectory

traj = Trajectory(waypoints, total_time=100.0)
traj_tracker = TrajectoryTracker(trajectory=traj)
```

### Safe RL Wrapper

```python
from gym_ocean import AUVEnv, wrap_safe_rl

# Create base environment with costs
env = AUVEnv(
    task='path_following',
    costs=['collision', 'velocity']
)

# Wrap for Safe RL (adds cost to info dict)
safe_env = wrap_safe_rl(env)

# Step returns cost in info
obs, reward, terminated, truncated, info = safe_env.step(action)
cost = info['cost']  # Aggregated cost for Safe RL algorithms
```

## Available Tasks

- **PathFollowing**: Follow a geometric path (cross-track error minimization)
- **Hover**: Station-keeping at a target position
- **TrajectoryTracking**: Follow time-parameterized trajectory (position + timing)
- **Docking**: Approach and dock with target

## Available Vehicles

| Vehicle | Description | Recommended For |
|---------|-------------|-----------------|
| **NTNU** | Lightweight 3D AUV from gym_auv | RL training, fast prototyping |
| **Remus100** | High-fidelity Remus 100 model | Advanced simulation, testing |

## Configuration System

Hydra-like YAML configuration with composition:

```
defaults.yaml → {task}/default.yaml → preset.yaml → runtime overrides
```

### Loading Configs

```python
from gym_ocean.config import load_config, compose_config, list_configs, create_env_from_config

# List available presets
presets = list_configs()
# ['path_following/curriculum/beginner', 'path_following/benchmarks/energy_efficiency', ...]

# Load and compose config
config = compose_config('path_following/curriculum/beginner')

# Create environment from config
env = create_env_from_config('path_following/curriculum/beginner', render_mode='human')
```

### Available Config Presets

**Curriculum** (training progression):
- `path_following/curriculum/beginner`
- `path_following/curriculum/intermediate`
- `path_following/curriculum/advanced`
- `path_following/curriculum/proficient`
- `path_following/curriculum/expert`

**Benchmarks**:
- `path_following/benchmarks/path_accuracy`
- `path_following/benchmarks/energy_efficiency`
- `path_following/benchmarks/obstacle_avoidance`
- `hover/benchmarks/hover_stability`

**Safe RL**:
- `path_following/safe_rl/constrained_navigation`
- `path_following/safe_rl/energy_constrained`
- `hover/safe_rl/hover_with_constraints`

## Testing

Key test files in `tests/`:

**Unit Tests** (`tests/unit/`):
- `test_auv.py` - AUV configuration and state
- `test_ntnu_vehicle.py` - NTNU vehicle model
- `test_remus100.py` - Remus100 vehicle model
- `test_vehicle_factory.py` - Vehicle factory function
- `test_tasks.py` - Task definitions
- `test_navigation.py` - Navigation components
- `test_trajectory_tracker.py` - Trajectory tracking
- `test_ocean.py` - Ocean current models
- `test_simulation.py` - Simulation components

**Integration Tests** (`tests/integration/`):
- `test_auv_integration.py` - Full environment integration
- `test_complete_simulation.py` - End-to-end simulation
- `test_remus100_env.py` - Remus100 environment
- `test_rendering.py` - Visualization

## Environment Registration

Environments are registered using a Task × WorldPreset matrix:

- `Ocean-{TaskName}-v0` - Task with default world (PathFollowing, Hover, TrajectoryTracking, Docking)
- `Ocean-{preset}-v0` - World preset with PathFollowing task (beginner, intermediate, advanced, expert)
- `AUV-v0` - Main environment (PathFollowing + default world)

## Notes

- When running examples, use `python examples/basic_usage.py` from the project root
- The project uses `gymnasium` (not `gym`) for the environment API
- Use `thrust_mode='auto'` for RL training (2D action space, automatic thrust control)
- NTNU vehicle is recommended for RL training due to faster simulation

## Documentation Guidelines

When generating documents, save them to the appropriate category folder under `documents/`:

| Category | Path | Purpose | Example |
|----------|------|---------|---------|
| **architecture** | `documents/architecture/` | System design, component relationships, structural decisions | `2025-12-02_auv_architecture.md` |
| **guides** | `documents/guides/` | User-facing tutorials, integration guides, quick references | `2025-12-02_jonswap_guide.md` |
| **navigation** | `documents/navigation/` | Path following, trajectory tracking, waypoint management | `2025-12-02_path_following.md` |
| **refactoring** | `documents/refactoring/` | Code migration, cleanup, structural changes | `2025-12-02_config_refactor.md` |
| **experiments** | `documents/experiments/` | Training plans, RL experiments, test analysis | `2025-12-02_ppo_experiment.md` |
| **changelog** | `documents/changelog/` | Daily development logs, session summaries, bug fixes | `2025-12-02_session_summary.md` |
| **misc** | `documents/misc/` | Other documentation that doesn't fit above categories | `2025-12-02_misc_notes.md` |

### Category Selection Rules

1. **architecture/**: Use for documents describing system structure, design patterns, or component relationships
2. **guides/**: Use for how-to documents intended to help users accomplish specific tasks
3. **navigation/**: Use specifically for path/trajectory/waypoint related technical documentation
4. **refactoring/**: Use when documenting code changes, migrations, or cleanup efforts
5. **experiments/**: Use for training configurations, experiment plans, and result analysis
6. **changelog/**: Use for daily progress logs, session summaries, and incremental updates
7. **misc/**: Use only when the document doesn't clearly fit any other category

### Naming Rules

- **ALL files MUST have a timestamp prefix**: `YYYY-MM-DD_{topic}.md`
- Use `snake_case` for the topic portion (e.g., `2025-12-02_control_methods_guide.md`)
- The timestamp tracks when the document was created for progress tracking
