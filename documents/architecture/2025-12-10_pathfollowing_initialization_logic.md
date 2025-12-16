# PathFollowing 任务初始化逻辑复盘

## 概述

本文档详细分析 PathFollowing 任务的初始化逻辑，包括各组件的初始化顺序、依赖关系以及相互约束。

**更新 (2025-12-10)**: 已实现完整的初始化约束检查系统。

## 1. 初始化流程总体架构

### 1.1 核心初始化流程层级（自上而下）

```
env.reset()  [BaseAUVEnv]
  ├─ 设置随机种子
  ├─ self._environs = self._world_config.generate()  [WorldGenerator]
  │   ├─ Phase 1: 生成路径 (Path)
  │   ├─ Phase 2: 计算边界 (Bounds) ← 依赖 Path
  │   ├─ Phase 3: 生成地形 (Terrain) ← 依赖 Bounds
  │   ├─ Phase 4: 约束航点到地形 ← ✅ 新增
  │   ├─ Phase 5: 生成障碍物（含地形约束）← ✅ 新增
  │   ├─ Phase 6: 生成海流（含多项约束）← ✅ 新增
  │   ├─ Phase 7: 生成初始状态 + 验证
  │   └─ 返回 GeneratedWorld
  ├─ 重置载具状态：vehicle.reset(initial_state)
  ├─ 重置计数器和能量监视器
  ├─ self._task_reset()  [PathFollowingEnv]
  │   ├─ 校验任务设置
  │   ├─ 创建 WaypointManager
  │   └─ 初始化路径跟踪器
  └─ 返回观测和元信息
```

### 1.2 关键文件位置

| 功能 | 文件 | 关键函数 |
|------|------|---------|
| 环境主 reset | `envs/base_env.py:270-329` | `BaseAUVEnv.reset()` |
| 任务 reset | `envs/path_following/env.py` | `PathFollowingEnv._task_reset()` |
| 世界生成 | `envs/world/world_generator.py:52-116` | `WorldGenerator.generate()` |
| 边界计算 | `envs/world/world_config.py:60-111` | `BoundsConfig.compute_*()` |
| 地形生成 | `envs/world/world_generator.py:367-486` | `WorldGenerator._generate_terrain()` |
| 障碍生成 | `envs/world/world_generator.py:199-333` | `WorldGenerator._generate_obstacles()` |
| 涡流生成 | `environment/ocean/components/eddy_field.py:96-148` | `EddyField._generate_random_eddies()` |
| 初始状态 | `envs/world/world_generator.py:487-515` | `WorldGenerator._generate_initial_state()` |
| 状态验证 | `envs/world/world_generator.py:517-554` | `WorldGenerator._validate_initial_state()` |

---

## 2. 各组件初始化详解

### 2.1 AUV 位置初始化

**代码位置**: `world_generator.py:487-515`

```python
def _generate_initial_state(self, path, waypoints, world_config):
    initial_state = np.zeros(12)  # [x, y, z, φ, θ, ψ, u, v, w, p, q, r]

    if world_config.path.type == 'hover' and world_config.path.hover_position:
        # Hover 任务：从悬停位置开始
        pos = np.array(world_config.path.hover_position)
        initial_state[0:3] = pos
    elif waypoints is not None and len(waypoints) > 0:
        # PathFollowing 任务：从第一个航点开始
        initial_state[0:3] = waypoints[0]  # ← AUV 起始位置

        # 朝向第二航点的方向
        if len(waypoints) > 1 and path is not None:
            heading, pitch = path.get_direction_angles(0.0)
            initial_state[4] = pitch   # 俯仰角
            initial_state[5] = heading  # 偏航角
    else:
        initial_state[0:3] = [0, 0, -10]

    # 初始前进速度
    initial_state[6] = 0.5  # u 速度分量

    return initial_state
```

**关键点**:
- **位置**: 从第一个航点 `waypoints[0]` 复制
- **姿态**: 通过 `path.get_direction_angles(0.0)` 计算朝向第二航点
- **速度**: 初始前进速度 `u = 0.5 m/s`

### 2.2 涡流（Eddy）位置初始化

**代码位置**: `environment/ocean/components/eddy_field.py:96-148`

```python
def _generate_random_eddies(self) -> List[EddyConfig]:
    eddies = []
    (x_min, x_max), (y_min, y_max) = self.bounds
    max_radius = self.config.radius_range[1]

    # 边界外边距（防止溢出）
    margin = max_radius * 1.5

    for _ in range(self.config.count):
        for attempt in range(50):  # 最多50次尝试
            # 随机参数
            radius = self.rng.uniform(*self.config.radius_range)
            strength = self.rng.uniform(*self.config.strength_range)
            rotation = self.rng.choice([-1, 1])

            # 在安全范围内随机位置
            x = self.rng.uniform(x_min + margin, x_max - margin)
            y = self.rng.uniform(y_min + margin, y_max - margin)
            center = np.array([x, y])

            # 互相分离约束
            min_separation = radius + max_radius
            valid = True
            for existing in eddies:
                dist = np.linalg.norm(center - existing.center)
                if dist < min_separation:
                    valid = False
                    break

            if valid:
                eddy = EddyConfig(
                    center=center,
                    strength=strength,
                    radius=radius,
                    rotation=rotation,
                    depth_range=(-200.0, 0.0),  # 默认深度范围
                )
                eddies.append(eddy)
                break
```

**涡流约束**:
| 约束类型 | 约束值 | 说明 |
|---------|--------|------|
| 位置范围 | bounds ± margin | 必须在计算的 bounds 边界内 |
| 边界 margin | `max_radius * 1.5` | 与边界保持安全距离 |
| 涡流间距 | `radius1 + max_radius` | 涡旋中心间距必须大于两涡旋半径之和 |
| 深度范围 | `(-200.0, 0.0)` | 默认深度范围（可配置） |
| 生成尝试 | 50 次 | 若50次尝试都失败，该涡旋被跳过 |

**当前问题**:
- ❌ **涡流与 AUV 无约束**: 涡流生成时不检查与 AUV 初始位置的关系
- ❌ **涡流与障碍物无约束**: 涡流和障碍物独立生成，无相互约束

### 2.3 地形初始化

**代码位置**: `environment/terrain/seafloor.py`

地形类 `Terrain` 支持多种生成方式：

```python
# 预设类型
'flat'      # 平坦海底
'slope'     # 斜坡（大陆架风格）
'seamount'  # 海山
'canyon'    # 海底峡谷
'ridge'     # 海脊
'complex'   # 复杂地形
'coastal'   # 沿海地形
'abyssal'   # 深海平原

# 从 GEBCO 数据加载
Terrain.from_gebco(filepath, lon_bounds, lat_bounds)
```

**地形生成参数**:
- `x_bounds, y_bounds`: 从 BoundsConfig 获取（依赖 Path）
- `seafloor_z`: 海底深度（默认 -50.0m）
- `resolution`: 网格分辨率（默认 100）

### 2.4 障碍物初始化

**代码位置**: `world_generator.py:199-333`

```python
def _generate_obstacles(self, config, path, waypoints, bounds):
    # 预设数量映射
    preset_counts = {
        'none': 0,
        'sparse': 5,
        'dense': 15,
        'very_dense': 30,
    }
    n_obstacles = config.count or preset_counts.get(config.preset, 0)

    for _ in range(max_attempts):
        # 位置生成策略
        if config.placement == 'on_path' and path is not None:
            pos = self._generate_obstacle_on_path(path, config)
        elif config.placement == 'around_goal' and waypoints is not None:
            pos = self._generate_obstacle_around_goal(waypoints, config)
        else:
            pos = self._generate_random_obstacle_position(waypoints, config, bounds)

        # 重叠检查
        if not self._check_obstacle_overlap(obstacle, obstacles, path, waypoints):
            obstacles.append(obstacle)
```

**障碍物重叠检查** (`_check_obstacle_overlap`):

```python
def _check_obstacle_overlap(self, new_obstacle, existing, path, waypoints):
    # 1. 与目标距离约束（目标周围10m禁区）
    if waypoints is not None:
        goal = waypoints[-1]
        if np.linalg.norm(goal - new_obstacle.position) < new_obstacle.radius + 10:
            return True  # 重叠

    # 2. 互相距离约束（至少3m间距）
    for obs in existing:
        dist = np.linalg.norm(obs.position - new_obstacle.position)
        if dist < obs.radius + new_obstacle.radius + 3:
            return True  # 重叠

    return False
```

**障碍物约束**:
| 约束类型 | 距离要求 | 说明 |
|---------|---------|------|
| 与目标（终点） | > radius + 10m | 目标周围保护区 |
| 障碍物互相 | > r1 + r2 + 3m | 最小3m间隔 |
| 与起���（AUV） | (隐含) | 由 `_validate_initial_state` 保证 |

**当前问题**:
- ❌ **障碍物与 Path 无显式约束**: 除了 `on_path` 放置策略，无路径避让检查
- ❌ **障碍物与地形无约束**: 障碍物可能位于海底以下

---

## 3. 组件关系分析

### 3.1 初始化依赖关系图

```
随机种子 (seed)
    │
    ▼
路径 (Path) ────────────────────────────────┐
    │                                        │
    ▼                                        │
边界 (Bounds) ──────────────────────┐        │
    │                               │        │
    ├───────────────────────────────┼────────┼───────┐
    │                               │        │       │
    ▼                               ▼        ▼       ▼
地形 (Terrain)              障碍物 (Obstacles)    海流 (Ocean)
    │                               │               │
    │                               │               │ (独立)
    ▼                               ▼               │
    └───────────────────────────────┴───────────────┘
                        │
                        ▼
                初始状态 (Initial State)
                        │
                        ▼
                初始状态验证
```

### 3.2 约束检查矩阵

| 被约束对象 | Path | Bounds | Terrain | Obstacles | Ocean/Eddy | AUV Initial |
|-----------|:----:|:------:|:-------:|:---------:|:----------:|:-----------:|
| **AUV Initial** | ✅ 位置=wp[0] | ✅ 深度范围 | ✅ clearance>1m | ✅ distance>1m | ❌ 无 | - |
| **Path** | - | ✅ 航点在范围内 | ❌ 无 | ❌ 无 | ❌ 无 | N/A |
| **Obstacles** | ⚠️ 放置策略 | ✅ 随机位置范围 | ❌ 无 | ✅ 互相>3m | ❌ 无 | ❌ 无 |
| **Terrain** | N/A | ✅ x/y范围 | - | ❌ 无 | ❌ 无 | N/A |
| **Ocean/Eddy** | N/A | ✅ 涡流范围 | ❌ 无 | ❌ 无 | ✅ 互相分离 | ❌ 无 |

图例:
- ✅ 有约束检查
- ⚠️ 部分约束
- ❌ 无约束检查
- N/A 不适用

### 3.3 详细关系分析

#### 3.3.1 地形与 AUV 的关系

**当前状态**: ✅ 有约束

**约束实现** (`world_generator.py:549-554`):
```python
if terrain is not None and hasattr(terrain, 'get_clearance'):
    clearance = terrain.get_clearance(position[0], position[1], position[2])
    if clearance < safety_radius:  # safety_radius = 1.0m
        raise ValueError(f"Initial position too close to seafloor")
```

**约束内容**:
- AUV 初始位置与海底的 clearance 必须 > 1m

#### 3.3.2 地形与 Path 的关系

**当前状态**: ❌ 无约束

**问题**:
- 航点生成时不检查地形高度
- 航点可能在海底以下或太接近海底

**Terrain 类已有接口** (`terrain/seafloor.py:214-270`):
```python
def is_path_valid(self, waypoints, seafloor_margin=3.0, surface_margin=2.0):
    """Check if path is valid (doesn't intersect seafloor or surface)."""

def constrain_waypoints(self, waypoints, seafloor_margin=3.0, surface_margin=2.0):
    """Adjust waypoints to ensure path doesn't violate terrain constraints."""
```

**建议**: 在 `_generate_path()` 后调用 `terrain.constrain_waypoints()` 或 `terrain.is_path_valid()`

#### 3.3.3 地形与障碍物的关系

**当前状态**: ❌ 无约束

**问题**:
- 障碍物可能生成在海底以下
- 障碍物可能与地形特征重叠

**建议**:
```python
# 在障碍物生成时检查地形
def _generate_random_obstacle_position(...):
    pos = ...
    seafloor_z = terrain.get_seafloor_z(pos[0], pos[1])
    if pos[2] < seafloor_z + obstacle_radius + margin:
        # 调整或重新生成
```

#### 3.3.4 地形与涡流的关系

**当前状态**: ❌ 无约束

**问题**:
- 涡流中心为 2D (x, y)，无 z 坐标
- 涡流的 `depth_range` 默认 `(-200.0, 0.0)`，不考虑实际地形

**建议**:
- 涡流的 `depth_range` 应该考虑地形的 `min_seafloor_z`
- 在浅水区域自动禁用或调整涡流

#### 3.3.5 涡流与 AUV 的关系

**当前状态**: ❌ 无约束

**问题**:
- 涡流可能生成在 AUV 初始位置附近
- 可能导致训练初期 AUV 受到强烈干扰

**建议**:
```python
# 在涡流生成时检查与 AUV 初始位置的距离
for existing in eddies:
    dist = np.linalg.norm(center - initial_auv_pos[:2])
    if dist < eddy_radius + auv_safety_margin:
        valid = False
        break
```

#### 3.3.6 涡流与障碍物的关系

**当前状态**: ❌ 无约束

**问题**:
- 涡流和障碍物独立生成
- 强涡流可能将 AUV 推向障碍物

**建议**:
- 可选择在障碍物密集区域降低涡流强度
- 或确保涡流中心远离障碍物区域

---

## 4. 当前约束检查流程（已更新）

### 4.1 WorldGenerator.generate() 的新约束检查顺序

```python
def generate(self, world_config):
    # Phase 1: 路径生成
    path, waypoints = self._generate_path(world_config.path)

    # Phase 2: 边界计算（基于航点）
    bounds.compute_from_points(waypoints)

    # Phase 3: 地形生成（使用边界）
    terrain = self._generate_terrain(world_config.terrain, bounds)

    # Phase 4: ✅ 航点约束到地形（新增）
    if terrain is not None and waypoints is not None:
        waypoints = self._constrain_waypoints_to_terrain(waypoints, terrain, bounds)
        path = QPMI(waypoints)  # 重新生成路径

    # Phase 5: ✅ 障碍物生成（含地形约束，新增）
    obstacles = self._generate_obstacles_with_terrain(
        config, path, waypoints, bounds, terrain
    )

    # Phase 6: ✅ 海流生成（含多项约束，新增）
    current = self._generate_current_with_constraints(
        config, bounds, terrain, obstacles, initial_auv_pos
    )

    # Phase 7: 初始状态生成 + 验证
    initial_state = self._generate_initial_state(...)
    self._validate_initial_state(initial_state, bounds, obstacles, terrain)
```

### 4.2 新增的约束检查方法

#### 4.2.1 `_constrain_waypoints_to_terrain()`

确保航点在地形上方，不穿透海底：

```python
def _constrain_waypoints_to_terrain(
    self, waypoints, terrain, bounds,
    seafloor_margin=5.0, surface_margin=2.0
):
    """
    对于每个航点:
    1. 获取该位置的海底深度
    2. 计算安全深度范围 [seafloor_z + margin, surface - margin]
    3. 如果航点太深，抬升到安全高度
    4. 如果航点太浅，降低到安全深度
    """
```

#### 4.2.2 `_generate_obstacles_with_terrain()`

生成障碍物时考虑地形约束：

```python
def _generate_obstacles_with_terrain(...):
    """
    障碍物约束:
    1. 不能与目标重叠 (距离 > radius + 10m)
    2. 障碍物之间最小间距 3m
    3. 障碍物底部不能低于海底 (考虑地形)
    4. 障碍物不能与起点重叠 (距离 > radius + 5m)
    """
```

#### 4.2.3 `_generate_current_with_constraints()`

生成海流时应用多项约束：

```python
def _generate_current_with_constraints(...):
    """
    涡流约束:
    1. 涡流深度范围与地形配合
    2. 涡流不能在障碍物附近 (> 20m)
    3. 涡流不能在 AUV 初始位置附近 (> 30m)
    4. 涡流之间保持合理间距 (> 2.5 * (r1 + r2))
    5. 涡流密度不能过高 (max_eddy_density)
    """
```

---

## 5. 约束检查状态（已更新）

### 5.1 当前约束状态矩阵

| 约束 | 状态 | 实现方法 |
|------|------|---------|
| Path 与 Terrain | ✅ 已实现 | `_constrain_waypoints_to_terrain()` |
| Obstacles 与 Terrain | ✅ 已实现 | `_adjust_obstacle_to_terrain()` |
| Obstacles 与起点 | ✅ 已实现 | `_check_obstacle_overlap_extended()` |
| Eddy 与 AUV 初始位置 | ✅ 已实现 | `_generate_constrained_eddies()` |
| Eddy 与 Obstacles | ✅ 已实现 | `_generate_constrained_eddies()` |
| Eddy 深度与 Terrain | ✅ 已实现 | `_generate_current_with_constraints()` |
| Eddy 密度限制 | ✅ 已实现 | `max_eddy_density` 参数 |
| Eddy 互相间距 | ✅ 已实现 | `min_eddy_separation_factor` 参数 |

### 5.2 约束参数默认值

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `seafloor_margin` (航点) | 5.0m | 航点距海底最小距离 |
| `seafloor_margin` (障碍物) | 2.0m | 障碍物底部距海底最小距离 |
| `auv_safety_distance` | 30.0m | 涡流中心距 AUV 初始位置最小距离 |
| `obstacle_safety_distance` | 20.0m | 涡流中心距障碍物最小距离 |
| `min_eddy_separation_factor` | 2.5 | 涡流间距因子（间距 >= factor * (r1+r2)）|
| `max_eddy_density` | 0.0001 | 最大涡流密度（个/m²）|

---

## 6. 配置示例分析

以 `proficient.yaml` 为例：

```yaml
world:
  path:
    type: random
    n_waypoints: 7
    depth_range: [-15, -5]    # 航点深度范围
    spread: 60
    complexity: medium

  ocean:
    preset: calm              # 无海流干扰

  obstacles:
    preset: custom
    count: 8                  # 8个障碍物
    placement: on_path        # 放置在路径上
    radius_min: 4.0
    radius_max: 10.0

  terrain:
    preset: flat              # 平坦地形
```

**约束检查结果**:
1. ✅ `depth_range: [-15, -5]` 在 flat 地形（seafloor=-50）下是安全的
2. ✅ `placement: on_path` 时，障碍物会自动调整到地形上方
3. ✅ 起点周围 5m 内不会放置障碍物

---

## 7. 总结

### 7.1 已实现的改进

1. ✅ **航点-地形约束**: 航点自动调整到安全深度，不会低于海底
2. ✅ **障碍物-地形约束**: 障碍物底部不会穿透海底
3. ✅ **障碍物-起点约束**: 起点周围保护区（5m）
4. ✅ **涡流-AUV约束**: 涡流远离 AUV 初始位置（30m）
5. ✅ **涡流-障碍物约束**: 涡流远离障碍物（20m）
6. ✅ **涡流-地形约束**: 涡流深度范围适配实际地形
7. ✅ **涡流密度约束**: 限制单位面积内涡流数量
8. ✅ **涡流间距约束**: 涡流之间保持合理间距

### 7.2 元数据反馈

`GeneratedWorld.metadata` 现在包含约束应用信息：

```python
metadata = {
    ...
    'constraints_applied': {
        'waypoints_terrain_constrained': True,
        'obstacles_terrain_constrained': True,
        'eddy_constraints_applied': True,
    },
}
```

### 7.3 后续可能的改进

1. **路径平滑约束**: 确保相邻航点之间的路径不会穿过地形
2. **动态障碍物约束**: MovingObstacle 的运动范围约束
3. **可配置约束参数**: 通过配置文件自定义约束阈值
