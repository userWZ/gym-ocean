<!-- DEPRECATED: Describes migration from objects/core/navigation dirs no longer present; kept only for historical context. -->
# 2025-11-30 Architecture Refactoring

## Overview

This document summarizes the major architectural refactoring completed on 2025-11-30, which consolidates the codebase structure and removes legacy code.

## Changes Summary

### 1. Obstacle System Consolidation

**Before:**
- `gym_ocean/objects/obstacle3d.py` - Legacy obstacle with complex movement patterns
- `gym_ocean/environment/obstacles.py` - New simplified obstacle classes

**After:**
- `gym_ocean/environment/obstacles.py` - Unified obstacle module with all features

**New Features in `environment/obstacles.py`:**

```python
from gym_ocean.environment import Obstacle, MovingObstacle, MovementPattern

# Static obstacle
obstacle = Obstacle(position=[10, 20, -15], radius=5.0)

# Moving obstacle with different patterns
moving = MovingObstacle(
    position=[0, 0, -10],
    velocity=[1.0, 0, 0],
    radius=5.0,
    movement_pattern=MovementPattern.CIRCULAR,
    movement_params={'radius': 10.0, 'axis': [0, 0, 1]}
)
```

**Supported Movement Patterns:**
| Pattern | Description |
|---------|-------------|
| `STATIC` | No movement |
| `LINEAR` | Constant velocity motion |
| `CIRCULAR` | Circular motion around an axis |
| `RANDOM_WALK` | Random direction changes at intervals |
| `OSCILLATING` | Sinusoidal oscillation |

### 2. File Relocations

| Original Location | New Location | Purpose |
|-------------------|--------------|---------|
| `objects/obstacle3d.py` | Merged into `environment/obstacles.py` | Obstacle classes |
| `objects/QPMI.py` | `utils/QPMI.py` | Quadratic path interpolation |
| `objects/path3d.py` | `navigation/path3d.py` | 3D path representation |
| `objects/resources/` | `gym_ocean/resources/` | 3D model files (AUV.obj, USV.obj) |

### 3. Deleted Legacy Code

The following legacy directories and files were removed:

```
gym_ocean/objects/                    # Entire directory removed
├── __init__.py
├── obstacle3d.py                    # → Merged into environment/obstacles.py
├── path3d.py                        # → Moved to navigation/
├── QPMI.py                          # → Moved to utils/
└── resources/                       # → Moved to gym_ocean/resources/

gym_ocean/envs/scenarios/            # Old scenario system
├── base.py
├── registry.py
├── scenario_generator.py
├── training/
├── test/
├── missions/
└── moving/

gym_ocean/envs/tasks/                # Old task system (replaced by gym_ocean/tasks/)
├── __init__.py
├── path_following.py
├── trajectory_tracking.py
├── obstacle_avoidance.py
└── energy_efficiency.py

gym_ocean/core/task.py               # Replaced by gym_ocean/tasks/base.py
```

### 4. New Architecture

The refactored codebase follows a cleaner module structure:

```
gym_ocean/
├── core/                    # Abstract interfaces and protocols
│   ├── base_env.py         # Base environment class
│   ├── physics_engine.py   # Physics engine interface
│   ├── protocols.py        # Type protocols (duck typing)
│   ├── reward_component.py # Reward component interface
│   ├── vehicle.py          # Vehicle interface
│   ├── world_config.py     # ocean environment configuration
│   └── world_generator.py  # World object generator
│
├── environment/             # Environment components
│   ├── obstacles.py        # Unified obstacle system (NEW)
│   ├── ocean/              # Ocean current models
│   └── terrain/            # Seafloor terrain
│
├── navigation/              # Navigation system
│   ├── path_follower.py    # Path following controller
│   ├── path3d.py           # 3D path class (MOVED)
│   ├── trajectory_tracker.py
│   └── waypoint_manager.py
│
├── tasks/                   # Task definitions (NEW)
│   ├── base.py             # Base task class
│   ├── path_following.py
│   ├── trajectory_tracking.py
│   ├── hover.py
│   ├── docking.py
│   └── registry.py
│
├── rewards/                 # Reward components (NEW)
│   ├── tracking.py
│   ├── energy.py
│   ├── safety.py
│   ├── smoothness.py
│   └── obstacle_avoidance.py
│
├── presets/                 # Environment presets (NEW)
│   └── __init__.py
│
├── utils/
│   ├── QPMI.py             # Quadratic path interpolation (MOVED)
│   ├── geomutils.py
│   └─��� visualization.py
│
└── resources/               # Resource files (MOVED)
    ├── AUV.obj
    └── USV.obj
```

### 5. Import Changes

**Old imports (deprecated):**
```python
from gym_ocean.objects.obstacle3d import Obstacle
from gym_ocean.objects.QPMI import QPMI
from gym_ocean.envs.tasks import PathFollowingTask
```

**New imports:**
```python
from gym_ocean.environment import Obstacle, MovingObstacle, MovementPattern
from gym_ocean.utils.QPMI import QPMI
from gym_ocean.navigation import Path3D
from gym_ocean.tasks import PathFollowingTask
```

### 6. Updated Dependencies

- `world_generator.py` now imports from:
  - `environment.obstacles` instead of `objects.obstacle3d`
  - `utils.QPMI` instead of `objects.QPMI`

- `navigation/__init__.py` now exports:
  - `Path3D`
  - `generate_random_waypoints`

- `environment/__init__.py` now exports:
  - `MovementPattern`

## Testing

All 153 unit and integration tests pass:

```bash
pytest tests/ --ignore=tests/integration/test_rendering.py
# ============================= 153 passed in 0.22s ==============================
```

## Migration Guide

### For Existing Code Using obstacles

```python
# Old code
from gym_ocean.objects.obstacle3d import Obstacle, MovementPattern
obstacle = Obstacle(radius=5.0, position=[10, 20, -15])

# New code
from gym_ocean.environment import Obstacle, MovingObstacle, MovementPattern
obstacle = Obstacle(position=[10, 20, -15], radius=5.0)  # Note: argument order changed!
```

### For Existing Code Using Path3D

```python
# Old code
from gym_ocean.objects.path3d import Path3D

# New code
from gym_ocean.navigation import Path3D
```

### For Existing Code Using QPMI

```python
# Old code
from gym_ocean.objects.QPMI import QPMI

# New code
from gym_ocean.utils.QPMI import QPMI
```

## Breaking Changes

1. **Obstacle Constructor Argument Order**: Changed from `Obstacle(radius, position)` to `Obstacle(position, radius)`
2. **Import Paths**: All `gym_ocean.objects.*` imports must be updated
3. **Removed Modules**: `gym_ocean.envs.scenarios` and `gym_ocean.envs.tasks` are removed

## Benefits of Refactoring

1. **Cleaner Module Structure**: Related functionality is grouped together
2. **Reduced Duplication**: Single source of truth for obstacle classes
3. **Better Discoverability**: Modules are organized by function (navigation, environment, tasks)
4. **Protocol-based Design**: Uses Python Protocols for duck typing with type safety
5. **Easier Maintenance**: Less legacy code to maintain
