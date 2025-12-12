# 动态障碍物系统设计

**日期**: 2025-12-11  
**状态**: 已实现

## 设计理念

海洋中的"障碍物"主要是**动态实体**（船只、鱼群、漂浮物等），而静态障碍物（礁石）应该是**地形的一部分**。悬浮在水中的固定障碍物在海洋中不太现实。

## 障碍物分类

| 类型 | 物理特征 | 实现方式 |
|------|----------|----------|
| 礁石、岩石 | 固定在海底 | `TerrainGenerator.add_rocks()` |
| 沉船残骸 | 固定在海底 | 地形特征 |
| 其他船只/AUV | 移动 | `MovingObstacle` (LINEAR, WAYPOINT_PATH) |
| 鱼群/海洋生物 | 移动 | `MovingObstacle` (RANDOM_WALK) |
| 漂浮物 | 随流漂移 | `MovingObstacle` (CURRENT_DRIFT) |
| 浮标 | 锚定但摆动 | `MovingObstacle` (OSCILLATING) |

## 运动模式

### MovementPattern 枚举

```python
class MovementPattern(Enum):
    STATIC = "static"           # 静态（不推荐用于海洋）
    LINEAR = "linear"           # 线性运动
    CIRCULAR = "circular"       # 圆周运动
    RANDOM_WALK = "random_walk" # 随机游走
    OSCILLATING = "oscillating" # 振荡
    CURRENT_DRIFT = "current_drift"   # 随洋流漂移（新增）
    WAYPOINT_PATH = "waypoint_path"   # 沿航点路径（新增）
```

### CURRENT_DRIFT 模式

漂浮物受洋流影响漂移：

```python
drift_velocity = base_drift + current_coupling * ocean_current_velocity
position += drift_velocity * dt
```

参数：
- `current_coupling`: 洋流耦合系数 (0-1)
- `base_drift`: 基础漂移速度

### WAYPOINT_PATH 模式

沿预定义航点路径运动（模拟船只）：

```python
movement_params = {
    'waypoints': [[x1,y1,z1], [x2,y2,z2], ...],
    'loop': True  # 是否循环
}
```

## 配置示例

### 动态障碍物配置

```yaml
obstacles:
  preset: sparse
  count: 8
  moving: true           # 启用移动障碍物
  moving_ratio: 1.0      # 全部为移动障碍物
  min_speed: 0.3
  max_speed: 1.5
  current_coupling: 0.8  # 洋流耦合系数
```

### 自定义障碍物

```yaml
obstacles:
  custom_obstacles:
    - position: [30, 10, -5]
      radius: 8.0
      pattern: waypoint_path
      speed: 2.0
      movement_params:
        waypoints: [[30, 10, -5], [80, 40, -5]]
        loop: true
    
    - position: [40, 20, -3]
      radius: 2.0
      pattern: current_drift
      movement_params:
        current_coupling: 0.9
```

### 岩石地形配置

```yaml
terrain:
  preset: rocky
  rock_features:
    count: 15
    height_range: [3, 12]
    radius_range: [5, 15]
```

或在其他地形上添加岩石：

```yaml
terrain:
  preset: slope
  rock_features:
    count: 10
    height_range: [3, 10]
```

## 核心文件

- `gym_ocean/environment/obstacles/obstacles.py` - MovingObstacle 类
- `gym_ocean/envs/world/world_generator.py` - 障碍物生成逻辑
- `gym_ocean/envs/world/world_config.py` - ObstacleConfig, TerrainConfig
- `gym_ocean/environment/terrain/generator.py` - add_rocks(), add_rock_field()
- `gym_ocean/envs/base_env.py` - _update_moving_obstacles() 洋流耦合

## 演示脚本

```bash
python examples/dynamic_obstacles_demo.py --mode basic
python examples/dynamic_obstacles_demo.py --mode custom
```

## 测试

```bash
pytest tests/unit/test_moving_obstacles.py -v
```
