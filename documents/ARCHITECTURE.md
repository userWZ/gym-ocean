# Gym-Ocean Architecture Documentation

## Overview

This document describes the refactored architecture of gym-ocean, which follows modern software engineering best practices with clear separation of concerns, SOLID principles, and design patterns.

## Architecture Principles

1. **Single Responsibility**: Each class has one well-defined responsibility
2. **Dependency Inversion**: High-level modules don't depend on low-level modules
3. **Strategy Pattern**: Tasks are interchangeable strategies
4. **Factory Pattern**: Scenarios and environments are created through factories
5. **Interface Segregation**: Clean interfaces between components

## Directory Structure

```
gym_ocean/
├── core/                    # Core abstractions and interfaces
│   ├── base_env.py         # Base environment interface
│   ├── task.py             # Task abstraction (Strategy pattern)
│   ├── vehicle.py          # Vehicle interface
│   └── physics_engine.py   # Physics engine interface
│
├── envs/                   # Environment implementations
│   ├── ocean_navigation_env.py  # Main environment (refactored PathColav3d)
│   ├── tasks/              # Task implementations
│   │   ├── path_following.py
│   │   ├── obstacle_avoidance.py
│   │   └── energy_efficiency.py
│   ├── components/         # Existing components (to be refactored)
│   │   ├── observation_manager.py
│   │   ├── sensor_system.py
│   │   ├── energy_monitor.py
│   │   ├── reward_calculator.py
│   │   └── constraint_evaluator.py
│   └── scenarios/          # Scenario system (existing)
│
├── simulation/             # Simulation infrastructure
│   ├── physics_engine.py   # Analytical physics engine
│   ├── episode_manager.py  # Episode lifecycle management
│   └── integrators.py      # Numerical integrators (RK45, Euler, RK4)
│
├── vehicles/               # Vehicle models
│   └── auv/               # AUV implementation
│       ├── auv_base.py     # Main AUV class
│       ├── auv_config.py   # Configuration dataclass
│       ├── auv_dynamics.py # 6-DOF dynamics
│       ├── auv_kinematics.py # Coordinate transformations
│       └── auv_actuators.py # Actuator system
│
├── navigation/             # Navigation systems
│   ├── path_tracker.py     # Path following guidance
│   └── waypoint_manager.py # Waypoint sequence management
│
├── objects/                # Legacy objects (being refactored)
│   ├── auv3d.py           # Old AUV (deprecated, use vehicles/auv/)
│   ├── path3d.py          # Path representation
│   ├── obstacle3d.py      # Obstacle models
│   └── current3d.py       # Ocean current models
│
└── utils/                  # Utility functions
    ├── geomutils.py       # Geometry utilities
    └── visualization.py   # Visualization tools
```

## Component Relationships

```
OceanNavigationEnv
├── Vehicle (AUV)
│   ├── AUVDynamics
│   ├── AUVKinematics
│   └── AUVActuators
├── PhysicsEngine (AnalyticalPhysicsEngine)
│   └── Integrator (RK45)
├── Task (PathFollowingTask/ObstacleAvoidanceTask/EnergyEfficiencyTask)
├── EpisodeManager
├── Navigation
│   ├── PathTracker
│   └── WaypointManager
└── Observation System
    ├── ObservationManager
    ├── SensorSystem
    ├── EnergyMonitor (optional)
    └── ConstraintEvaluator
```

## Key Classes

### Core Layer

#### BaseOceanEnv
- **Purpose**: Abstract base class for all ocean environments
- **Responsibilities**: Define Gymnasium interface, manage environment lifecycle
- **Key Methods**: `reset()`, `step()`, `render()`, `close()`

#### Task
- **Purpose**: Abstract base class for mission tasks (Strategy pattern)
- **Responsibilities**: Define objectives, compute rewards, check termination
- **Key Methods**: `reset()`, `compute_reward()`, `is_terminated()`, `is_truncated()`

#### Vehicle
- **Purpose**: Abstract interface for underwater vehicles
- **Responsibilities**: Define common vehicle operations
- **Key Methods**: `step()`, `reset()`, properties for state components

#### PhysicsEngine
- **Purpose**: Abstract physics simulation interface
- **Responsibilities**: Coordinate physical simulation
- **Key Methods**: `step()`, `compute_environmental_forces()`, `check_collisions()`

### Environment Layer

#### OceanNavigationEnv
- **Purpose**: Main environment implementation (refactored PathColav3d)
- **Responsibilities**: 
  - Coordinate all subsystems
  - Implement Gymnasium interface
  - Manage episode flow
- **Key Methods**: `reset()`, `step()`, `render()`
- **Status**: ✅ Implemented

### Simulation Layer

#### AnalyticalPhysicsEngine
- **Purpose**: Physics engine using analytical models
- **Responsibilities**: Integrate dynamics, compute forces, detect collisions
- **Status**: ✅ Implemented

#### EpisodeManager
- **Purpose**: Manage episode lifecycle
- **Responsibilities**: Track steps, collect statistics, manage history
- **Status**: ✅ Implemented

#### Integrators
- **Purpose**: Numerical integration methods
- **Implementations**: Euler, RK4, RK45
- **Status**: ✅ Implemented

### Vehicle Layer

#### AUV
- **Purpose**: Complete AUV implementation
- **Responsibilities**: Integrate all AUV subsystems
- **Status**: ✅ Implemented

#### AUVDynamics
- **Purpose**: 6-DOF dynamics equations
- **Responsibilities**: Compute accelerations, forces, matrices
- **Status**: ✅ Implemented

#### AUVKinematics
- **Purpose**: Coordinate transformations
- **Responsibilities**: Frame conversions, Euler angles, rotation matrices
- **Status**: ✅ Implemented

#### AUVActuators
- **Purpose**: Actuator system (thruster, control surfaces)
- **Responsibilities**: Command validation, force generation, power consumption
- **Status**: ✅ Implemented

### Navigation Layer

#### PathTracker
- **Purpose**: Path following guidance
- **Responsibilities**: Compute tracking errors, guidance commands
- **Status**: ✅ Implemented

#### WaypointManager
- **Purpose**: Waypoint sequence management
- **Responsibilities**: Track progress through waypoints, detect completion
- **Status**: ✅ Implemented

### Task Layer

#### PathFollowingTask
- **Purpose**: Path following mission
- **Responsibilities**: Reward accurate path tracking, detect goal reaching
- **Status**: ✅ Implemented

#### ObstacleAvoidanceTask
- **Purpose**: Obstacle avoidance mission
- **Responsibilities**: Penalize collisions, reward safe navigation
- **Status**: ✅ Implemented

#### EnergyEfficiencyTask
- **Purpose**: Energy-efficient navigation
- **Responsibilities**: Penalize energy use, reward efficient completion
- **Status**: ✅ Implemented

## Design Patterns Used

### Strategy Pattern
- **Where**: Task system
- **Benefit**: Easy to add new mission types
- **Example**: PathFollowingTask, ObstacleAvoidanceTask, EnergyEfficiencyTask

### Factory Pattern
- **Where**: Scenario generation (existing), Environment creation (planned)
- **Benefit**: Centralized object creation logic

### Dependency Injection
- **Where**: All major components
- **Benefit**: Testability, flexibility

### Composition over Inheritance
- **Where**: AUV composed of Dynamics, Kinematics, Actuators
- **Benefit**: Modularity, reusability

## Migration Guide

### For Users (Backwards Compatibility)

The new architecture maintains compatibility with existing code:

```python
# Old way (still works)
from gym_ocean import PathColav3d
env = PathColav3d(config, scenario="beginner")

# New way (recommended)
from gym_ocean.envs import OceanNavigationEnv
env = OceanNavigationEnv(config, scenario="beginner")
```

### For Developers (Extending the Environment)

#### Adding a New Task Type

```python
from gym_ocean.core.task import Task

class MyCustomTask(Task):
    def reset(self, **kwargs):
        super().reset()
        # Custom initialization
        return {}
    
    def compute_reward(self, state, action, next_state):
        # Custom reward logic
        return reward
    
    def is_terminated(self, state):
        # Success condition
        return False
    
    def is_truncated(self, state):
        # Failure condition
        return False
```

#### Adding a New Vehicle Type

```python
from gym_ocean.core.vehicle import Vehicle

class MyVehicle(Vehicle):
    # Implement required methods
    pass
```

## Implementation Status

### ✅ Completed (Phase 1)
- Core abstractions (base_env, task, vehicle, physics_engine)
- Simulation infrastructure (physics_engine, episode_manager, integrators)
- Vehicle layer (AUV complete refactor)
- Navigation layer (path_tracker, waypoint_manager)
- Task implementations (path_following, obstacle_avoidance, energy_efficiency)
- Main environment (OceanNavigationEnv)

### 🚧 In Progress
- Component migration (sensors, rewards, constraints, observation)
- Scenario factory pattern
- Bug fixes (import issues, initialization)

### 📋 Planned (Phase 2+)
- Code quality improvements (type hints, docstrings, linting)
- Logging system
- Performance optimizations
- Extended test coverage
- CI/CD setup
- New features (curriculum learning, additional sensors)
- Documentation (API docs, tutorials)
- Benchmarks and evaluation framework

## Testing Strategy

1. **Unit Tests**: Each component tested in isolation
2. **Integration Tests**: Component interactions tested
3. **Scenario Tests**: Each scenario validated
4. **Performance Tests**: Benchmark and regression tracking
5. **End-to-End Tests**: Complete episodes with different tasks

## Future Enhancements

1. **Multi-Vehicle Support**: Extend to cooperative tasks
2. **Real-time Simulator Integration**: Connect to HoloOcean or similar
3. **GPU Acceleration**: Batch simulation for training
4. **Advanced Physics**: Wave models, terrain interaction
5. **Additional Sensors**: DVL, IMU, camera
6. **Curriculum Learning**: Automatic difficulty progression

## Contributing

When contributing to gym-ocean:
1. Follow the architecture principles
2. Add tests for new components
3. Update this document for architectural changes
4. Maintain backwards compatibility where possible

