# 目录结构重构计划

## 目标

简化目录结构，将相关功能按任务组织，移除不必要的中间层级。

## 当前结构

```
gym_ocean/
├── core/                    # 抽象接口
├── simulation/              # 只有2个文件，要移除
│   ├── episode_manager.py   # → core/
│   └── integrators.py       # → vehicles/
├── tasks/                   # 扁平结构，各任务混在一起
│   ├── base.py
│   ├── path_following.py
│   ├── trajectory_tracking.py
│   ├── hover.py
│   ├── docking.py
│   └── registry.py
├── navigation/              # 独立的导航模块
│   ├── path_following/      # → tasks/path_following/
│   └── trajectory/          # → tasks/trajectory_tracking/
├── rewards/                 # 独立的奖励模块 → envs/rewards/
├── envs/
├── environment/
├── vehicles/
├── config/
└── utils/
```

## 目标结构

```
gym_ocean/
├── core/
│   ├── __init__.py
│   ├── base_env.py
│   ├── episode_manager.py   # 从 simulation/ 移来
│   ├── protocols.py
│   ├── reward_component.py
│   ├── vehicle.py
│   ├── world_config.py
│   └── world_generator.py
│
├── vehicles/
│   ├── __init__.py
│   ├── integrators.py       # 从 simulation/ 移来
│   ├── remus100/
│   └── ntnu/
│
├── tasks/
│   ├── __init__.py
│   ├── base.py              # PrimaryTask 基类
│   ├── registry.py          # 任务注册表
│   │
│   ├── path_following/
│   │   ├── __init__.py
│   │   ├── task.py          # PathFollowingPrimaryTask
│   │   ├── navigation/
│   │   │   ├── __init__.py
│   │   │   ├── path_follower.py
│   │   │   ├── path3d.py
│   │   │   ├── waypoint_generator.py
│   │   │   └── waypoint_manager.py
│   │   └── rewards/
│   │       ├── __init__.py
│   │       └── tracking.py  # TrackingReward
│   │
│   ├── trajectory_tracking/
│   │   ├── __init__.py
│   │   ├── task.py          # TrajectoryTrackingPrimaryTask
│   │   ├── navigation/
│   │   │   ├── __init__.py
│   │   │   └── trajectory_tracker.py
│   │   └── rewards/
│   │       ├── __init__.py
│   │       └── tracking.py  # TrajectoryTrackingReward
│   │
│   ├── hover/
│   │   ├── __init__.py
│   │   ├── task.py          # HoverPrimaryTask
│   │   └── rewards/
│   │       ├── __init__.py
│   │       └── position.py  # PositionTrackingReward
│   │
│   └── docking/
│       ├── __init__.py
│       ├── task.py          # DockingPrimaryTask
│       └── rewards/
│           ├── __init__.py
│           └── docking.py   # (如有需要)
│
├── envs/
│   ├── __init__.py
│   ├── auv_env.py
│   ├── components/
│   ├── wrappers/
│   └── rewards/             # 通用奖励组件
│       ├── __init__.py
│       ├── energy.py        # EnergyReward, EnergyCost
│       ├── obstacle_avoidance.py
│       ├── smoothness.py    # 所有平滑性奖励
│       └── safety.py        # SafetyReward 和 Costs
│
├── environment/             # 保持不变
├── config/                  # 保持不变
└── utils/                   # 保持不变
```

## 重构步骤

### 阶段 1: 移除 simulation/ 目录

1. **移动 episode_manager.py → core/**

   - 更新 `core/__init__.py` 导出
   - 更新 `envs/auv_env.py` 导入路径
   - 更新 `tests/conftest.py` 导入路径
   - 更新 `gym_ocean/__init__.py` 导入路径
2. **移动 integrators.py → vehicles/**

   - 更新 `vehicles/__init__.py` 导出
   - 更新 `vehicles/remus100/remus100.py` 导入路径
   - 更新 `vehicles/ntnu/ntnu.py` 导入路径
   - 更新 `gym_ocean/__init__.py` 导入路径
3. **删除 simulation/ 目录**

### 阶段 2: 重组 tasks/ 目录

1. **创建任务子目录结构**

   ```
   tasks/path_following/
   tasks/trajectory_tracking/
   tasks/hover/
   tasks/docking/
   ```
2. **移动任务文件**

   - `tasks/path_following.py` → `tasks/path_following/task.py`
   - `tasks/trajectory_tracking.py` → `tasks/trajectory_tracking/task.py`
   - `tasks/hover.py` → `tasks/hover/task.py`
   - `tasks/docking.py` → `tasks/docking/task.py`
3. **更新 tasks/__init__.py 和 registry.py**

### 阶段 3: 将 navigation/ 移入对应任务

1. **移动 path_following 导航组件**

   - `navigation/path_following/*` → `tasks/path_following/navigation/`
   - 创建 `tasks/path_following/navigation/__init__.py`
2. **移动 trajectory 导航组件**

   - `navigation/trajectory/*` → `tasks/trajectory_tracking/navigation/`
   - 创建 `tasks/trajectory_tracking/navigation/__init__.py`
3. **更新所有导入路径**

   - `envs/auv_env.py`
   - `gym_ocean/__init__.py`
4. **删除 navigation/ 目录**

### 阶段 4: 重组 rewards/

1. **移动通用奖励到 envs/rewards/**

   - `rewards/energy.py` → `envs/rewards/energy.py`
   - `rewards/obstacle_avoidance.py` → `envs/rewards/obstacle_avoidance.py`
   - `rewards/smoothness.py` → `envs/rewards/smoothness.py`
   - `rewards/safety.py` → `envs/rewards/safety.py`
2. **移动任务特定奖励到任务目录**

   - `rewards/tracking.py` 中的 `TrackingReward` → `tasks/path_following/rewards/`
   - `rewards/tracking.py` 中的 `TrajectoryTrackingReward` → `tasks/trajectory_tracking/rewards/`
   - `rewards/tracking.py` 中的 `PositionTrackingReward` → `tasks/hover/rewards/`
3. **更新所有导入路径和工厂函数**
4. **删除 rewards/ 目录**

### 阶段 5: 更新导入和测试

1. **更新 gym_ocean/__init__.py**

   - 保持向后兼容的公共 API
   - 添加兼容性别名（如需要）
2. **更新所有测试文件导入**
3. **运行测试验证**

   ```bash
   pytest tests/
   ```

## 导入路径变更汇总

| 原路径                                                   | 新路径                                                                   |
| -------------------------------------------------------- | ------------------------------------------------------------------------ |
| `from ..simulation import EpisodeManager`              | `from ..core import EpisodeManager`                                    |
| `from ...simulation.integrators import RK45Integrator` | `from ..integrators import RK45Integrator`                             |
| `from ..navigation import PathFollower`                | `from ..tasks.path_following.navigation import PathFollower`           |
| `from ..navigation import TrajectoryTracker`           | `from ..tasks.trajectory_tracking.navigation import TrajectoryTracker` |
| `from ..rewards import TrackingReward`                 | `from ..tasks.path_following.rewards import TrackingReward`            |
| `from ..rewards import EnergyReward`                   | `from ..envs.rewards import EnergyReward`                              |

## 向后兼容策略

在 `gym_ocean/__init__.py` 中保持原有导出：

```python
# 兼容性导出 - 新位置
from .core import EpisodeManager
from .vehicles import RK45Integrator, EulerIntegrator

# 导航组件 - 从新位置重新导出
from .tasks.path_following.navigation import PathFollower, Path3D, WaypointManager
from .tasks.trajectory_tracking.navigation import TrajectoryTracker
```

## 风险与注意事项

1. **循环导入风险**: 需要仔细处理 tasks/ 和 envs/ 之间的依赖
2. **测试覆盖**: 每个阶段完成后都需要运行测试
3. **配置文件**: config/ 中的 YAML 文件可能需要更新路径引用
