# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Gym-Ocean is a Gymnasium environment for underwater vehicle (AUV) navigation and control. It provides a modular, extensible framework for reinforcement learning research in underwater robotics, featuring 6-DOF AUV dynamics, realistic ocean currents (including JONSWAP wave spectrum), and multiple task types.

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
├── core/                    # Abstract interfaces (Task, Vehicle, PhysicsEngine)
├── simulation/              # Physics engine, integrators (Euler, RK4, RK45), episode manager
├── vehicles/auv/            # Modular AUV: dynamics, kinematics, actuators, config
├── navigation/              # PathFollower, TrajectoryTracker, WaypointManager
├── environment/             # Ocean currents (Simple, JONSWAP), terrain, obstacles
├── envs/                    # Gymnasium environments
│   ├── auv_env.py           # Main environment (AUVEnv class)
│   ├── tasks/               # Strategy pattern: PathFollowing, ObstacleAvoidance, EnergyEfficiency, TrajectoryTracking
│   ├── scenarios/           # Training (beginner, intermediate, expert), test, missions, moving
│   └── components/          # ObservationManager, SensorSystem, RewardCalculator, ConstraintEvaluator
└── utils/                   # Visualization, geometry, controllers
```

### Key Design Patterns

- **Strategy Pattern**: Tasks (PathFollowingTask, ObstacleAvoidanceTask, etc.) implement the abstract `Task` interface
- **Composition over Inheritance**: AUV composes AUVDynamics, AUVKinematics, AUVActuators
- **Factory Pattern**: Scenarios created via registry in `envs/scenarios/registry.py`

### Data Flow

1. Action → AUVActuators (force/moment computation)
2. → AUVDynamics (6-DOF acceleration: M⁻¹(τ - Cv - Dv - g))
3. → Integrator (RK45/RK4/Euler → velocities, positions)
4. → AUVKinematics (coordinate transforms)
5. → Task (reward, termination)
6. → ObservationManager → Agent

### State Vector

AUV state is 12-dimensional: `[x, y, z, φ, θ, ψ, u, v, w, p, q, r]`

- Position: x, y, z (inertial frame)
- Orientation: roll (φ), pitch (θ), yaw (ψ)
- Linear velocity: u, v, w (body frame)
- Angular velocity: p, q, r (body frame)

## Usage Patterns

### Creating Environments

```python
import gymnasium as gym

# Environment naming convention: Ocean-{TaskName}-{scenario}-v0
# Task-based environments (recommended)
env = gym.make('gym_ocean/Ocean-PathFollowing-v0')           # Default scenario (beginner)
env = gym.make('gym_ocean/Ocean-PathFollowing-beginner-v0')  # Explicit scenario
env = gym.make('gym_ocean/Ocean-ObstacleAvoidance-v0')
env = gym.make('gym_ocean/Ocean-EnergyEfficiency-v0')
env = gym.make('gym_ocean/Ocean-TrajectoryTracking-v0')

# Backward-compatible scenario-only environments (uses PathFollowing task)
env = gym.make('gym_ocean/Ocean-beginner-v0')
env = gym.make('gym_ocean/Ocean-expert-v0')

# Main environment with default settings
env = gym.make('gym_ocean/AUV-v0')

# Direct instantiation (recommended for custom configuration)
from gym_ocean import AUVEnv, get_default_config
config = get_default_config()
env = AUVEnv(config=config, task_type='path_following', scenario='beginner')
```

### Using AUV Directly

```python
from gym_ocean.vehicles import AUV, AUVConfig

config = AUVConfig(mass=30.5, max_thrust=100.0, step_size=0.1)
auv = AUV(config)
auv.reset()
state = auv.step(action=np.array([0.5, 0.1, -0.05]), dt=0.1)
```

### Navigation Components

```python
from gym_ocean.navigation import PathFollower, WaypointManager, TrajectoryTracker

# Path following (geometric path, no time)
tracker = PathFollower(lookahead_distance=10.0)

# Waypoint management
wp_manager = WaypointManager(waypoints, acceptance_radius=5.0)

# Trajectory tracking (time-parameterized path)
from gym_ocean.navigation import Trajectory
traj = Trajectory(waypoints, total_time=100.0)
traj_tracker = TrajectoryTracker(trajectory=traj)
```

## Available Scenarios

Training progression: `beginner` → `intermediate` → `expert`

Test scenarios: `horizontal` (simple straight-line)

Mission scenarios: `energy_efficient`, `moving_linear`, `moving_obstacles`

## Task Types

- **PathFollowing**: Follow a geometric path (cross-track error minimization)
- **ObstacleAvoidance**: Navigate while avoiding obstacles
- **EnergyEfficiency**: Complete path with minimal energy consumption
- **TrajectoryTracking**: Follow time-parameterized trajectory (position + timing)

## Configuration

Default config via `gym_ocean.get_default_config()`. Key parameters:

- `max_steps`: Episode length
- `time_step`: Simulation timestep (default 0.1s)
- Integrator: `'euler'` (fast), `'rk4'` (balanced), `'rk45'` (accurate)
- Current model: `'simple'` (uniform flow) or `'jonswap'` (realistic waves)

## Testing Fixtures

Key fixtures in `tests/conftest.py`:

- `auv_instance`, `auv_config` - AUV setup
- `path_follower`, `waypoint_manager` - Navigation
- `episode_manager`, `physics_engine` - Simulation
- `path_following_task`, `obstacle_avoidance_task`, `energy_efficiency_task` - Tasks
- `sample_state`, `sample_action`, `sample_waypoints` - Test data

## Environment Registration

Environments are registered using a Task × Scenario matrix pattern:

- `Ocean-{TaskName}-v0` - Task with default scenario (beginner)
- `Ocean-{TaskName}-{scenario}-v0` - Task with specific scenario
- `Ocean-{scenario}-v0` - Backward-compatible (PathFollowing task)
- `AUV-v0` - Main environment (PathFollowing + beginner)

## Notes

- When running examples, use `python examples/basic_usage.py` from the project root
- The project uses `gymnasium` (not `gym`) for the environment API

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


