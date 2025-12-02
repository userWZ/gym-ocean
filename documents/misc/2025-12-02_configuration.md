# Gym-Ocean 配置系统文档

## 配置结构

```
config/
├── defaults.yaml                    # 全局默认参数
├── {task}/                          # 任务文件夹
│   ├── default.yaml                 # 任务默认奖励配置
│   ├── curriculum/                  # 课程学习预设
│   ├── benchmarks/                  # 基准测试
│   └── safe_rl/                     # 安全强化学习
```

## 配置组合顺序

```
defaults.yaml → {task}/default.yaml → preset.yaml → runtime overrides
```

---

## 1. 仿真参数 (simulation)

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|-------|-----|
| `step_size` | float | 0.1 | 仿真时间步长（秒） |
| `max_steps` | int | 2000 | 每个episode最大步数 |
| `min_reward` | float | -50.0 | 最小奖励阈值（触发提前终止） |

```yaml
simulation:
  step_size: 0.1
  max_steps: 2000
  min_reward: -50.0
```

---

## 2. 观测空间 (observation)

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|-------|-----|
| `n_states` | int | 9 | 状态观测维度 |
| `n_errors` | int | 2 | 误差观测维度 |
| `n_inputs` | int | 3 | 输入观测维度 |
| `observe_current` | bool | true | 是否包含海流速度在观测中 |

```yaml
observation:
  n_states: 9
  n_errors: 2
  n_inputs: 3
  observe_current: true
```

---

## 3. 传感器配置 (sensors)

### 声纳 (sonar)

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|-------|-----|
| `horizontal_beams` | int | 15 | 水平方向波束数 |
| `vertical_beams` | int | 15 | 垂直方向波束数 |
| `horizontal_span` | float | 120 | 水平扫描范围（度） |
| `vertical_span` | float | 40 | 垂直扫描范围（度） |
| `range` | float | 15.0 | 探测距离（米） |
| `frequency` | float | 10.0 | 采样频率（Hz） |
| `mode` | str | "raw" | 输出模式: `raw` (225维) 或 `features` (20维) |

```yaml
sensors:
  sonar:
    horizontal_beams: 15
    vertical_beams: 15
    horizontal_span: 120
    vertical_span: 40
    range: 15.0
    frequency: 10.0
    mode: raw
```

---

## 4. 导航参数 (navigation)

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|-------|-----|
| `lookahead_distance` | float | 10.0 | 前视距离（米），用于路径跟踪 |
| `cruise_speed` | float | 1.5 | 巡航速度（m/s） |
| `waypoint_acceptance` | float | 5.0 | 航点接受半径（米） |

```yaml
navigation:
  lookahead_distance: 10.0
  cruise_speed: 1.5
  waypoint_acceptance: 5.0
```

---

## 5. 能耗配置 (energy)

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|-------|-----|
| `enabled` | bool | true | 是否启用能耗约束 |
| `penalty_coefficient` | float | 0.1 | 能耗惩罚系数 |
| `efficiency_reward_coefficient` | float | 0.2 | 能效奖励系数 |

```yaml
energy:
  enabled: true
  penalty_coefficient: 0.1
  efficiency_reward_coefficient: 0.2
```

---

## 6. 任务配置 (task)

### 可用任务类型

| 任务 | 说明 |
|-----|------|
| `path_following` | 路径跟踪 - 最小化横向偏差 |
| `hover` | 悬停/定点保持 |
| `trajectory_tracking` | 轨迹跟踪 - 位置 + 时间 |
| `docking` | 对接 - 导航到目标位置并停靠 |

```yaml
task: path_following
```

---

## 7. 奖励配置 (rewards & reward_weights)

### 可用奖励组件

| 名称 | 说明 | 适用任务 |
|-----|------|---------|
| `tracking` | 路径跟踪误差 | path_following |
| `position_tracking` | 位置跟踪误差 | hover, docking |
| `trajectory_tracking` | 轨迹跟踪误差（含时间） | trajectory_tracking |
| `obstacle_avoidance` | 障碍物避让 | 所有 |
| `seafloor_avoidance` | 海床避让 | 所有 |
| `energy` | 能耗惩罚 | 所有 |
| `energy_efficiency` | 能效奖励 | 所有 |
| `smoothness` | 动作平滑度 | 所有 |
| `action_penalty` | 动作惩罚 | 所有 |
| `angular_velocity` | 角速度惩罚 | 所有 |
| `safety` | 安全边界 | 所有 |

```yaml
rewards:
  - tracking
  - obstacle_avoidance
  - energy

reward_weights:
  tracking: 1.0
  obstacle_avoidance: 0.5
  energy: 0.1
```

---

## 8. 代价配置 - Safe RL (costs)

### 可用代价组件

| 名称 | 说明 |
|-----|------|
| `collision` | 碰撞代价 |
| `energy` | 能量预算超支 |
| `velocity` | 速度超限 |
| `attitude` | 姿态超限 |
| `depth` | 深度超限 |

```yaml
costs:
  - collision
  - energy

cost_configs:
  energy:
    energy_budget: 30000.0
```

---

## 9. 世界配置 (world)

### 9.1 路径配置 (path)

| 参数 | 类型 | 可选值 | 说明 |
|-----|------|-------|-----|
| `type` | str | `straight`, `curved`, `random_3d`, `custom`, `waypoints` | 路径类型 |
| `n_waypoints` | int | - | 航点数量 |
| `waypoints` | list | - | 自定义航点坐标 |

```yaml
world:
  path:
    type: random_3d
    n_waypoints: 5
```

### 9.2 海洋配置 (ocean)

| preset | 说明 |
|--------|------|
| `calm` | 平静海面，无海流 |
| `moderate` | 中等海况，有轻微海流 |
| `rough` | 恶劣海况，强海流 |
| `dynamic` | 动态海况，海流随时间变化 |

```yaml
world:
  ocean:
    preset: calm
```

### 9.3 障碍物配置 (obstacles)

| preset | 说明 |
|--------|------|
| `none` | 无障碍物 |
| `sparse` | 稀疏障碍物 |
| `dense` | 密集障碍物 |
| `very_dense` | 非常密集障碍物 |

```yaml
world:
  obstacles:
    preset: sparse
```

### 9.4 地形配置 (terrain)

| preset | 说明 |
|--------|------|
| `flat` | 平坦海床 |
| `slope` | 斜坡海床 |
| `hills` | 起伏地形 |
| `complex` | 复杂地形 |

```yaml
world:
  terrain:
    preset: flat
```

---

## 10. 完整配置示例

### 基础路径跟踪

```yaml
# path_following/curriculum/level_1.yaml
task: path_following

rewards:
  - tracking

reward_weights:
  tracking: 1.0

world:
  path:
    type: straight
    n_waypoints: 3
  ocean:
    preset: calm
  obstacles:
    preset: none
  terrain:
    preset: flat
```

### 安全强化学习

```yaml
# path_following/safe_rl/energy_constrained.yaml
task: path_following

rewards:
  - tracking

costs:
  - collision
  - energy

cost_configs:
  energy:
    energy_budget: 30000.0

world:
  path:
    type: random_3d
  ocean:
    preset: calm
  obstacles:
    preset: none
```

---

## 11. 使用方式

```python
from gym_ocean.config import (
    list_configs,
    list_tasks,
    compose_config,
    create_env_from_config,
)

# 列出所有可用配置
print(list_configs())
# ['docking/default', 'hover/default', 'path_following/curriculum/level_1', ...]

# 列出所有任务
print(list_tasks())
# ['path_following', 'hover', 'trajectory_tracking', 'docking']

# 组合配置
config = compose_config('path_following/curriculum/level_1')

# 带运行时覆盖的组合
config = compose_config(
    'path_following/curriculum/level_1',
    reward_weights={'tracking': 2.0}
)

# 从配置创建环境
env = create_env_from_config('path_following/curriculum/level_1')
```

---

## 12. 注意事项

1. **车辆参数不在配置系统中** - 物理参数（质量、尺寸、执行器限制）由 `Remus100Config` 管理，避免单位混淆

2. **配置组合是深度合并** - 后面的配置覆盖前面的，但保留未指定的字段

3. **任务从路径推断** - 如 `path_following/curriculum/level_1` 自动推断 task 为 `path_following`
