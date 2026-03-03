# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Gym-Ocean is a Gymnasium environment for underwater vehicle (AUV) navigation and control. It provides a modular, extensible framework for reinforcement learning research in underwater robotics, featuring 6-DOF AUV dynamics, realistic ocean currents (including JONSWAP wave spectrum), Safe RL support, and multiple task types.

> **Important Notice:** The core development of `gym-ocean` native features is currently paused. The active research focus is on developing PINN (Physics-Informed Neural Networks) and other specialized method-based algorithms, integrating them with the existing environment.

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
│   ├── base_env.py              # BaseAUVEnv base class
│   ├── path_following/          # PathFollowingEnv
│   ├── hover/                   # HoverEnv
│   ├── trajectory_tracking/     # TrajectoryTrackingEnv
│   ├── docking/                 # DockingEnv
│   ├── data_collection/         # DataCollectionEnv
│   ├── terrain_following/       # TerrainFollowingEnv
│   ├── components/              # AutoThrustController, ThrustControlMode
│   ├── rewards/                 # RewardComponent, CostComponent composers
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
- **Factory Pattern**: Vehicles via `create_vehicle()`, configs via `Config.from_yaml()`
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
env = gym.make('Ocean-DataCollection-v0')     # Data collection task
env = gym.make('Ocean-TerrainFollowing-v0')   # Terrain following task

# Direct instantiation (recommended for quick testing)
from gym_ocean import PathFollowingEnv, HoverEnv
env = PathFollowingEnv()
env = HoverEnv()

# With custom config
from gym_ocean.config import Config, EnvironsConfig

config = Config(
    env=EnvironsConfig.create(ocean='moderate', terrain='complex'),
    max_steps=2000,
    thrust_mode='manual'
)
env = PathFollowingEnv(env_config=config)

# From YAML config preset (recommended for reproducibility)
config = Config.from_yaml('path_following/curriculum/beginner')
env = PathFollowingEnv(env_config=config)

config = Config.from_yaml('hover/benchmarks/hover_stability')
env = HoverEnv(env_config=config)
```

### Thrust Control Modes

```python
from gym_ocean import PathFollowingEnv
from gym_ocean.config import Config

# Manual thrust control (3D action space: [thrust, rudder, elevator])
config = Config(thrust_mode='manual')
env = PathFollowingEnv(env_config=config)

# Auto thrust control (2D action space: [rudder, elevator])
# Recommended for RL training - thrust maintained by PI controller
config = Config(thrust_mode='auto')
env = PathFollowingEnv(env_config=config)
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
from gym_ocean import PathFollowingEnv, wrap_safe_rl

# Create base environment
env = PathFollowingEnv()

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
from gym_ocean.config import Config, compose_config, list_configs
from gym_ocean import PathFollowingEnv

# List available presets
presets = list_configs()
# ['path_following/curriculum/beginner', 'path_following/benchmarks/energy_efficiency', ...]

# Load config from YAML preset
config = Config.from_yaml('path_following/curriculum/beginner')

# Create environment from config
env = PathFollowingEnv(env_config=config, render_mode='human')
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

Environments are registered as `Ocean-{TaskName}-v0`:

- `Ocean-PathFollowing-v0` - Path following task
- `Ocean-Hover-v0` - Station-keeping task
- `Ocean-TrajectoryTracking-v0` - Time-parameterized trajectory
- `Ocean-Docking-v0` - Docking task
- `Ocean-DataCollection-v0` - Data collection task
- `Ocean-TerrainFollowing-v0` - Terrain following task

## Notes

- When running examples, use `python examples/basic_usage.py` from the project root
- The project uses `gymnasium` (not `gym`) for the environment API
- Use `thrust_mode='auto'` for RL training (2D action space, automatic thrust control)
- NTNU vehicle is recommended for RL training due to faster simulation

## Documentation Guidelines

When generating documents, save them to the appropriate category folder under `documents/`.

> **Method-Specific Documentation Rule:** Documents related to specific research methods (e.g., PINN, DRL variants) **MUST** be placed in their respective method subdirectories (e.g., `documents/pinn/`). The core `gym-ocean` development is paused, so all new experimental, architectural, and procedural documents should be organized by the method they relate to.

| Category | Path | Purpose | Example |
|----------|------|---------|---------| 
| **architecture** | `documents/architecture/` | 系统设计、模块架构、组件关系 | `overview.md`, `config.md` |
| **guides** | `documents/guides/` | 使用教程、集成指南、快速参考 | `quickstart.md`, `training_guide.md` |
| **navigation** | `documents/navigation/` | 路径跟踪、轨迹跟踪、导航算法 | `los_guidance.md`, `path_following.md` |
| **experiments** | `documents/experiments/` | baseline实验记录、训练配置、结果分析 | `2025-12-02_ppo_benchmark.md` |
| **changelog** | `documents/changelog/` | 变更日志、重构记录、会话总结 | `2025-12-02_session_summary.md` |

### Category Selection Rules

1. **architecture/**: 系统结构、设计模式、组件关系文档
2. **guides/**: 面向用户的教程和操作指南
3. **navigation/**: 路径/轨迹/导航相关的技术文档
4. **experiments/**: baseline训练配置、实验计划、结果分析（需日期前缀）
5. **changelog/**: 日常进度日志、会话总结、重构记录（需日期前缀）

### Document Lifecycle (文档生命周期)

- **Living Documents (长期维护)**: 
  - Categories: `architecture/`, `guides/`, `navigation/`
  - These documents should represent the *current* state of the project.
  - **Do not create new files** for updates. Edit existing files in-place when code changes.
  - No timestamp in filename.

- **Historical Records (历史记录)**:
  - Categories: `experiments/`, `changelog/`
  - These represent a snapshot in time (experiment results, daily logs).
  - **Create new files** for new entries.
  - **Must** have timestamp prefix.

### Naming Rules

- **Timestamped**: `experiments/` & `changelog/` → `YYYY-MM-DD_{topic}.md`
- **Descriptive**: All other folders → `{topic}.md` (snake_case, no date)

### Document Metadata Rules（文档元数据规则）

Every document **MUST** include a YAML front matter block at the top with the following fields:

```yaml
---
title: Document Title
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
author: Author Name
status: draft | review | published | deprecated
---
```

| Field | Required | Description |
|-------|----------|-------------|
| `title` | Yes | 文档标题 |
| `version` | Yes | 语义版本号 (major.minor.patch)，每次修改时递增 |
| `created` | Yes | 创建日期 (YYYY-MM-DD) |
| `updated` | Yes | 最后修改日期 (YYYY-MM-DD)，每次更新时同步修改 |
| `author` | No | 作者名 |
| `status` | No | 文档状态：draft(草稿)/review(评审中)/published(已发布)/deprecated(已废弃) |

**版本号规则**：
- `patch` (+0.0.1): 修正错误、改进措辞、格式调整
- `minor` (+0.1.0): 新增章节、补充内容、结构调整
- `major` (+1.0.0): 重大重写、架构变更、不兼容修改
