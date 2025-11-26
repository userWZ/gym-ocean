# PathFollower 增加定速控制

## 修改说明

根据用户要求，`PathFollower` 现已增加与 `pathcolav3d.py` 一致的定速控制功能。

## 主要变更

### 1. 添加 cruise_speed 参数

```python
class PathFollower:
    def __init__(self, lookahead_distance: float = 10.0, cruise_speed: float = 1.5):
        """
        Args:
            lookahead_distance: 前视距离 (米)
            cruise_speed: 巡航速度 (m/s)，默认 1.5 m/s
        """
        self.lookahead_distance = lookahead_distance
        self.cruise_speed = cruise_speed
        self.speed_error = 0.0
```

### 2. 更新 update() 方法签名

```python
def update(
    self,
    vehicle_position: np.ndarray,
    vehicle_velocity: np.ndarray,  # 新增！
    vehicle_attitude: np.ndarray,
    path: any,
    progress: float
) -> dict:
```

**关键变更**: 现在需要传入 `vehicle_velocity` (体坐标系速度 [u, v, w])

### 3. 速度误差计算

```python
# 计算速度误差（匹配原始实现）
current_forward_speed = vehicle_velocity[0]  # u 分量 (surge)
self.speed_error = np.clip((self.cruise_speed - current_forward_speed) / 2.0, -1, 1)
```

**公式**: `speed_error = clip((cruise_speed - u) / 2, -1, 1)`

这与 `pathcolav3d.py` 中的实现完全一致：
```python
# pathcolav3d.py Line 358
self.u_error = np.clip((self.cruise_speed - self.vessel.relative_velocity[0])/2, -1, 1)
```

### 4. 返回值增加

```python
return {
    'cross_track_error': ...,
    'altitude_error': ...,
    'heading_error': ...,
    'pitch_error': ...,
    'speed_error': self.speed_error,        # 新增
    'cruise_speed': self.cruise_speed,      # 新增
    'desired_heading': ...,
    'desired_pitch': ...,
    'path_heading': ...,
    'path_pitch': ...,
}
```

### 5. 归一化误差

```python
def get_normalized_errors(self, max_cross_track: float = 20.0) -> dict:
    return {
        'cross_track_error_norm': ...,
        'altitude_error_norm': ...,
        'heading_error_norm': ...,
        'pitch_error_norm': ...,
        'speed_error_norm': self.speed_error,  # 新增（已归一化）
    }
```

## 使用示例

### 基本用法

```python
from gym_ocean.navigation import PathFollower

# 创建 PathFollower（带定速控制）
path_follower = PathFollower(
    lookahead_distance=10.0,
    cruise_speed=1.5  # 期望巡航速度 1.5 m/s
)

# 在仿真循环中
vehicle_position = np.array([x, y, z])
vehicle_velocity = np.array([u, v, w])  # 体坐标系速度
vehicle_attitude = np.array([roll, pitch, yaw])
progress = path.get_closest_u(vehicle_position)

result = path_follower.update(
    vehicle_position,
    vehicle_velocity,  # 必须提供！
    vehicle_attitude,
    path,
    progress
)

# 使用速度误差
speed_error = result['speed_error']
cruise_speed = result['cruise_speed']

# 速度控制（例如使用 PI 控制器）
from gym_ocean.utils.controllers import PI
thrust_controller = PI()
thrust = thrust_controller.u(speed_error)
```

### 在环境中使用

```python
class OceanNavigationEnv:
    def _initialize_navigation(self):
        self.path_follower = PathFollower(
            lookahead_distance=self.config.get('la_dist', 10.0),
            cruise_speed=self.config.get('cruise_speed', 1.5)
        )
    
    def step(self, action):
        # 更新路径跟踪
        progress = self.path.get_closest_u(self.vehicle.position)
        
        result = self.path_follower.update(
            self.vehicle.position,
            self.vehicle.velocity,  # 体坐标系速度
            self.vehicle.attitude,
            self.path,
            progress
        )
        
        # 使用速度误差控制推力
        speed_error = result['speed_error']
        thrust = self.thrust_controller.u(speed_error)
        
        # 使用姿态误差控制舵角
        rudder = -K_rudder * result['heading_error']
        elevator = -K_elevator * result['pitch_error']
        
        # 执行控制
        self.vehicle.step([thrust, rudder, elevator], dt)
```

## 与 pathcolav3d.py 的一致性

| 特性 | pathcolav3d.py | PathFollower (修改后) |
|------|----------------|----------------------|
| **速度误差公式** | `(cruise_speed - u) / 2` | ✅ 相同 |
| **误差范围** | `[-1, 1]` | ✅ 相同 |
| **速度维度** | 1D (前向速度 u) | ✅ 相同 |
| **速度类型** | 常数 (cruise_speed) | ✅ 相同 |
| **LOS 制导** | ✅ 有 | ✅ 有 |
| **横向误差** | ✅ 有 | ✅ 有 |
| **高度误差** | ✅ 有 | ✅ 有 |

## 测试

所有测试通过：

```bash
$ python3 -m pytest tests/unit/test_path_follower_correctness.py -v

tests/unit/test_path_follower_correctness.py::test_geomutils_integration PASSED
tests/unit/test_path_follower_correctness.py::test_position_errors_calculation PASSED
tests/unit/test_path_follower_correctness.py::test_guidance_computation PASSED
tests/unit/test_path_follower_correctness.py::test_heading_error_relative_to_desired PASSED
tests/unit/test_path_follower_correctness.py::test_complete_update_cycle PASSED
tests/unit/test_path_follower_correctness.py::test_speed_error_calculation PASSED  # 新增
tests/unit/test_path_follower_correctness.py::test_normalized_errors PASSED

============================== 7 passed in 0.03s ===============================
```

## 迁移指南

如果你已经在使用旧版本的 `PathFollower`，需要以下修改：

### 修改 1: 更新初始化

```python
# 旧版本
path_follower = PathFollower(lookahead_distance=10.0)

# 新版本
path_follower = PathFollower(
    lookahead_distance=10.0,
    cruise_speed=1.5  # 添加巡航速度
)
```

### 修改 2: 更新 update() 调用

```python
# 旧版本
result = path_follower.update(
    vehicle_position,
    vehicle_attitude,
    path,
    progress
)

# 新版本
result = path_follower.update(
    vehicle_position,
    vehicle_velocity,  # 添加速度参数
    vehicle_attitude,
    path,
    progress
)
```

### 修改 3: 使用速度误差

```python
# 新增功能
speed_error = result['speed_error']
cruise_speed = result['cruise_speed']

# 可以用于推力控制
thrust = PI_controller.u(speed_error)
```

## 向后兼容性

**注意**: 这是一个 **破坏性变更**（Breaking Change）

- `update()` 方法的签名已改变
- 所有调用 `PathFollower.update()` 的代码都需要更新
- 建议更新版本号为 `0.2.0`

## 总结

`PathFollower` 现在实现了与 `pathcolav3d.py` 一致的功能：

✅ **LOS 制导** (横向误差 + 高度误差)  
✅ **定速控制** (巡航速度误差)  
✅ **完整测试覆盖**  
✅ **与原始实现一致**

这使得 `PathFollower` 成为一个功能完整的路径跟随模块，适合用于 AUV 的 3D 路径跟踪任务。


