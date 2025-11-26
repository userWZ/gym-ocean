# PathFollower 速度控制开关

## 新增功能

`PathFollower` 现在支持通过 `enable_speed_control` 参数控制是否启用速度控制。

## 参数说明

```python
PathFollower(
    lookahead_distance: float = 10.0,
    cruise_speed: float = 1.5,
    enable_speed_control: bool = True  # 新增参数
)
```

### `enable_speed_control` (bool, 默认 True)

- **True**: 启用定速控制（与 pathcolav3d.py 一致）
  - 需要提供 `vehicle_velocity` 参数
  - 计算并返回 `speed_error` 和 `cruise_speed`
  - 归一化误差中包含 `speed_error_norm`

- **False**: 纯路径跟随（无速度约束）
  - `vehicle_velocity` 可以为任意值（会被忽略）
  - 不返回 `speed_error` 和 `cruise_speed`
  - 归一化误差中不包含 `speed_error_norm`

## 使用示例

### 模式 1: 启用速度控制（默认，与 pathcolav3d.py 一致）

```python
from gym_ocean.navigation import PathFollower

# 方式 1: 使用默认值（启用速度控制）
path_follower = PathFollower(
    lookahead_distance=10.0,
    cruise_speed=1.5
)

# 方式 2: 显式启用
path_follower = PathFollower(
    lookahead_distance=10.0,
    cruise_speed=1.5,
    enable_speed_control=True  # 显式指定
)

# 使用时必须提供 vehicle_velocity
result = path_follower.update(
    vehicle_position,
    vehicle_velocity,  # 必需！
    vehicle_attitude,
    path,
    progress
)

# 返回值包含速度相关字段
print(result['speed_error'])    # 速度误差
print(result['cruise_speed'])   # 巡航速度
```

### 模式 2: 禁用速度控制（纯路径跟随）

```python
from gym_ocean.navigation import PathFollower

# 创建不带速度控制的 PathFollower
path_follower = PathFollower(
    lookahead_distance=10.0,
    enable_speed_control=False  # 禁用速度控制
)

# 使用时 vehicle_velocity 可以是任意值（会被忽略）
result = path_follower.update(
    vehicle_position,
    vehicle_velocity,  # 仍需提供，但会被忽略
    vehicle_attitude,
    path,
    progress
)

# 返回值不包含速度相关字段
print('speed_error' in result)   # False
print('cruise_speed' in result)  # False

# 只有路径跟踪误差
print(result['cross_track_error'])
print(result['heading_error'])
```

## 对比表

| 特性 | `enable_speed_control=True` | `enable_speed_control=False` |
|------|----------------------------|------------------------------|
| **速度误差计算** | ✅ 是 | ❌ 否 |
| **需要 vehicle_velocity** | ✅ 必需 | ⚠️ 需要但忽略 |
| **返回 speed_error** | ✅ 是 | ❌ 否 |
| **返回 cruise_speed** | ✅ 是 | ❌ 否 |
| **speed_error_norm** | ✅ 在归一化中 | ❌ 不在归一化中 |
| **用途** | 定速巡航控制 | 纯几何路径跟随 |
| **与 pathcolav3d 一致** | ✅ 是 | ❌ 否 |

## 返回值差异

### 启用速度控制 (enable_speed_control=True)

```python
{
    'cross_track_error': float,
    'altitude_error': float,
    'heading_error': float,
    'pitch_error': float,
    'speed_error': float,          # ← 有
    'cruise_speed': float,         # ← 有
    'desired_heading': float,
    'desired_pitch': float,
    'path_heading': float,
    'path_pitch': float,
}
```

### 禁用速度控制 (enable_speed_control=False)

```python
{
    'cross_track_error': float,
    'altitude_error': float,
    'heading_error': float,
    'pitch_error': float,
    # speed_error: 不存在        # ← 无
    # cruise_speed: 不存在       # ← 无
    'desired_heading': float,
    'desired_pitch': float,
    'path_heading': float,
    'path_pitch': float,
}
```

## 归一化误差差异

### 启用速度控制

```python
normalized = path_follower.get_normalized_errors()

# 输出
{
    'cross_track_error_norm': float,
    'altitude_error_norm': float,
    'heading_error_norm': float,
    'pitch_error_norm': float,
    'speed_error_norm': float,     # ← 有
}
```

### 禁用速度控制

```python
normalized = path_follower.get_normalized_errors()

# 输出
{
    'cross_track_error_norm': float,
    'altitude_error_norm': float,
    'heading_error_norm': float,
    'pitch_error_norm': float,
    # speed_error_norm: 不存在   # ← 无
}
```

## 何时使用哪种模式？

### 使用 enable_speed_control=True ✅

适用场景：
- **定速巡航任务**：需要保持恒定速度
- **能量优化**：在特定速度下能耗最优
- **与 pathcolav3d.py 一致**：迁移现有代码
- **需要速度控制**：使用 PI/PID 控制器控制推力

示例：
```python
# 海底探测任务，需要保持 1.5 m/s 巡航速度
path_follower = PathFollower(
    lookahead_distance=10.0,
    cruise_speed=1.5,
    enable_speed_control=True
)

# 使用 PI 控制器根据速度误差控制推力
thrust = PI_controller.u(result['speed_error'])
```

### 使用 enable_speed_control=False ✅

适用场景：
- **纯几何路径跟随**：不关心速度
- **速度自由调节**：根据环境动态调整速度
- **避障优先**：需要频繁加减速
- **兼容旧代码**：不想修改速度控制逻辑

示例：
```python
# 避障任务，需要根据障碍物距离动态调整速度
path_follower = PathFollower(
    lookahead_distance=10.0,
    enable_speed_control=False  # 不使用固定速度
)

# 速度由其他逻辑控制（如避障算法）
if obstacle_distance < 10:
    thrust = 0.3  # 慢速
else:
    thrust = 0.8  # 快速
```

## 与其他模块的比较

| 模块 | 速度控制 | 速度类型 | 参数化 |
|------|---------|---------|--------|
| **PathFollower (enable_speed_control=False)** | ❌ 无 | - | 路径参数 s |
| **PathFollower (enable_speed_control=True)** | ✅ 定速 | 常数 | 路径参数 s |
| **TrajectoryTracker** | ✅ 时变 | v(t) | 时间参数 t |

## 测试

所有测试通过（10 个测试）：

```bash
$ python3 -m pytest tests/unit/test_path_follower_correctness.py -v

tests/unit/test_path_follower_correctness.py::test_geomutils_integration PASSED
tests/unit/test_path_follower_correctness.py::test_position_errors_calculation PASSED
tests/unit/test_path_follower_correctness.py::test_guidance_computation PASSED
tests/unit/test_path_follower_correctness.py::test_heading_error_relative_to_desired PASSED
tests/unit/test_path_follower_correctness.py::test_complete_update_cycle PASSED
tests/unit/test_path_follower_correctness.py::test_speed_error_calculation PASSED
tests/unit/test_path_follower_correctness.py::test_normalized_errors PASSED
tests/unit/test_path_follower_correctness.py::test_speed_control_disabled PASSED     # 新增
tests/unit/test_path_follower_correctness.py::test_speed_control_enabled PASSED      # 新增
tests/unit/test_path_follower_correctness.py::test_speed_control_requires_velocity PASSED  # 新增

============================== 10 passed in 0.04s ===============================
```

## 迁移指南

### 从旧版本（无速度控制）迁移

如果你之前使用的是没有速度控制的版本：

```python
# 旧版本（假设）
path_follower = PathFollower(lookahead_distance=10.0)
result = path_follower.update(
    vehicle_position, 
    vehicle_attitude,  # 只需要姿态
    path, 
    progress
)
```

**选项 1**: 保持原有行为（推荐兼容性）

```python
# 新版本 - 禁用速度控制
path_follower = PathFollower(
    lookahead_distance=10.0,
    enable_speed_control=False  # 保持原有行为
)
result = path_follower.update(
    vehicle_position,
    vehicle_velocity,  # 需要添加，但会被忽略
    vehicle_attitude,
    path,
    progress
)
```

**选项 2**: 启用速度控制（推荐新功能）

```python
# 新版本 - 启用速度控制
path_follower = PathFollower(
    lookahead_distance=10.0,
    cruise_speed=1.5,
    enable_speed_control=True  # 启用新功能
)
result = path_follower.update(
    vehicle_position,
    vehicle_velocity,  # 必需
    vehicle_attitude,
    path,
    progress
)

# 使用速度误差
thrust = PI_controller.u(result['speed_error'])
```

### 从 pathcolav3d.py 迁移

如果你从 `pathcolav3d.py` 迁移：

```python
# pathcolav3d.py
self.u_error = (self.cruise_speed - self.vessel.relative_velocity[0]) / 2
thrust = self.thrust_controller.u(self.u_error)
```

**直接对应**：

```python
# gym_ocean PathFollower
path_follower = PathFollower(
    lookahead_distance=self.la_dist,
    cruise_speed=self.cruise_speed,
    enable_speed_control=True  # 保持一致
)

result = path_follower.update(
    vehicle_position,
    vehicle_velocity,
    vehicle_attitude,
    path,
    progress
)

thrust = thrust_controller.u(result['speed_error'])  # 与 u_error 相同
```

## 配置示例

### 在环境配置中

```python
# config.py
config = {
    # Path following 配置
    'la_dist': 10.0,           # 前视距离
    'cruise_speed': 1.5,       # 巡航速度
    'enable_speed_control': True,  # 是否启用速度控制
}

# 在环境中使用
class OceanNavigationEnv:
    def _initialize_navigation(self):
        self.path_follower = PathFollower(
            lookahead_distance=self.config['la_dist'],
            cruise_speed=self.config.get('cruise_speed', 1.5),
            enable_speed_control=self.config.get('enable_speed_control', True)
        )
```

## 总结

### 新增功能

✅ `enable_speed_control` 参数控制是否启用速度控制  
✅ 默认 `True`（与 pathcolav3d.py 一致）  
✅ 可设为 `False`（纯路径跟随）  
✅ 完整测试覆盖  
✅ 灵活切换两种模式

### 优势

- **灵活性**: 一个类支持两种使用模式
- **兼容性**: 默认行为与 pathcolav3d.py 一致
- **简洁性**: 无需维护两个不同的类
- **可测试**: 所有模式都有完整测试

### 推荐用法

```python
# 默认用法（推荐）
path_follower = PathFollower(
    lookahead_distance=10.0,
    cruise_speed=1.5
    # enable_speed_control=True 是默认值
)

# 如需纯路径跟随
path_follower = PathFollower(
    lookahead_distance=10.0,
    enable_speed_control=False
)
```


