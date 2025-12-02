# State统一完成 - 严格12D

生成时间：2025-12-02

---

## 统一目标 ✅

**所有vehicle使用统一的12D state向量，不再支持6D输入**

---

## 标准State定义

```
state = [x, y, z, φ, θ, ψ, u, v, w, p, q, r]  (12D)
         └─────────┘  └─────────┘  └─────────┘  └─────────┘
         position(3)  attitude(3)  linear_vel(3) angular_vel(3)
```

### 详细说明

| Index | Name | Description | Unit | Frame |
|-------|------|-------------|------|-------|
| 0 | x | North position | m | NED |
| 1 | y | East position | m | NED |
| 2 | z | Down position | m | NED |
| 3 | φ | Roll angle | rad | Euler |
| 4 | θ | Pitch angle | rad | Euler |
| 5 | ψ | Yaw angle | rad | Euler |
| 6 | u | Surge velocity | m/s | Body |
| 7 | v | Sway velocity | m/s | Body |
| 8 | w | Heave velocity | m/s | Body |
| 9 | p | Roll rate | rad/s | Body |
| 10 | q | Pitch rate | rad/s | Body |
| 11 | r | Yaw rate | rad/s | Body |

### 子向量

- **eta (η)**: `state[0:6]` = position + attitude
- **nu (ν)**: `state[6:12]` = linear_velocity + angular_velocity

---

## 已修改的文件

### 1. Vehicle基类 ✅

**文件**: `gym_ocean/core/vehicle.py`

**修改**:
- ✅ 添加了12D state的详细文档说明
- ✅ `reset(state)` 方法：仅接受12D或None
- ✅ 移除了6D eta的支持

```python
@abstractmethod
def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Reset vehicle to initial state.
    
    Standard 12D state vector: [x, y, z, φ, θ, ψ, u, v, w, p, q, r]
    
    Args:
        state: 12D initial state vector. If None, use config defaults.
        
    Returns:
        12D state vector
    """
```

---

### 2. NTNU Vehicle ✅

**文件**: `gym_ocean/vehicles/ntnu/ntnu.py`

**修改**:
- ✅ 参数名统一：`state_or_eta` → `state`
- ✅ 移除6D eta支持
- ✅ 严格12D维度检查

**之前**:
```python
def reset(self, state_or_eta: np.ndarray = None):
    if state_or_eta.shape[0] == 12:
        # 12D
    elif state_or_eta.shape[0] == 6:
        # 6D eta
```

**现在**:
```python
def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
    if state is not None:
        if state.shape[0] != 12:
            raise ValueError(f"Expected 12D state, got {state.shape[0]}D")
        self._state = state.copy()
    else:
        # Use defaults
```

---

### 3. Remus100 Vehicle ✅

**文件**: `gym_ocean/vehicles/remus100/remus100.py`

**修改**:
- ✅ 移除6D eta支持
- ✅ 严格12D维度检查

**之前**:
```python
def reset(self, state: Optional[np.ndarray] = None):
    if state is None:
        self._state = self.get_default_state()
    else:
        self._state = state.copy()  # 没有维度检查
```

**现在**:
```python
def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
    if state is not None:
        if state.shape[0] != 12:
            raise ValueError(f"Expected 12D state, got {state.shape[0]}D")
        self._state = state.copy()
    else:
        self._state = self.get_default_state()
```

---

## 统一后的API

### 所有Vehicle类

**reset方法**:
```python
def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Args:
        state: 12D state vector or None
    
    Returns:
        12D state vector
    """
```

**属性访问**:
```python
vehicle.state           # 12D: [x,y,z,φ,θ,ψ,u,v,w,p,q,r]
vehicle.position        # 3D: [x,y,z]
vehicle.attitude        # 3D: [φ,θ,ψ]
vehicle.velocity        # 3D: [u,v,w] or NED velocity
vehicle.angular_velocity # 3D: [p,q,r]
```

---

## 使用示例

### 正确的使用方式 ✅

```python
from gym_ocean.vehicles.ntnu import NTNU
import numpy as np

vehicle = NTNU()

# 方式1: 使用默认状态
vehicle.reset()  # ✅ 使用config中的初始值

# 方式2: 传入12D state
state_12d = np.array([
    0, 0, -10,      # position
    0, 0, 0,        # attitude
    0.5, 0, 0,      # linear velocity
    0, 0, 0         # angular velocity
])
vehicle.reset(state_12d)  # ✅ 正确

# WorldGenerator生成的状态（环境中使用）
from gym_ocean.core.world_config import WorldConfig
world_config = WorldConfig.create('random', 'calm', 'none')
world = world_config.generate()
vehicle.reset(world.initial_state)  # ✅ 12D state
```

### 错误的使用方式 ❌

```python
# ❌ 传入6D eta（不再支持）
eta_6d = np.array([0, 0, -10, 0, 0, 0])
vehicle.reset(eta_6d)  # ❌ ValueError: Expected 12D state, got 6D

# ❌ 错误维度
vehicle.reset(np.zeros(10))  # ❌ ValueError: Expected 12D state, got 10D
```

---

## 测试验证

### 单元测试 ✅

```python
# Test 1: None输入（使用默认值）
state = vehicle.reset()
assert state.shape == (12,)  # ✅

# Test 2: 12D state输入
state_12d = np.zeros(12)
state = vehicle.reset(state_12d)
assert state.shape == (12,)  # ✅
assert np.allclose(state, state_12d)  # ✅

# Test 3: 6D应该抛出错误
try:
    vehicle.reset(np.zeros(6))
    assert False, "Should have raised ValueError"
except ValueError:
    pass  # ✅ 正确抛出错误
```

### 场景配置验证 ✅

```bash
$ python baselines/validate_scenario_configs.py

Total: 11 configs
Passed: 11 ✅
Failed: 0 ❌

🎉 ALL TESTS PASSED!
```

---

## 优势

### 1. 简化API ✅

**之前**:
- 需要区分6D eta和12D state
- reset参数名不统一（`state_or_eta`, `initial_state`, `state`）
- 需要文档说明何时用6D，何时用12D

**现在**:
- 统一只用12D state
- 所有reset参数名都是`state`
- API简单清晰

### 2. 减少错误 ✅

**之前**:
- 6D输入可能导致速度被意外重置为默认值
- 不清楚是传6D还是12D

**现在**:
- 维度错误立即被检测
- 明确的错误提示

### 3. 代码更简洁 ✅

**之前**:
```python
if state.shape[0] == 12:
    # ...
elif state.shape[0] == 6:
    # ...
else:
    raise ValueError(...)
```

**现在**:
```python
if state.shape[0] != 12:
    raise ValueError(...)
self._state = state.copy()
```

### 4. 文档更清晰 ✅

**统一说明**:
- State固定为12D
- eta = state[0:6]
- nu = state[6:12]

---

## 影响范围

### 不受影响 ✅

以下代码不需要修改：
- ✅ WorldGenerator（已经生成12D）
- ✅ AUVEnv（已经传递12D）
- ✅ 场景配置文件（不涉及state）
- ✅ Vehicle内部实现（已经使用12D）

### 如果有旧代码

如果之前有代码传入6D eta：

**旧代码**:
```python
vehicle.reset(np.array([x, y, z, roll, pitch, yaw]))  # 6D
```

**修改为**:
```python
# 手动添加速度
state_12d = np.array([
    x, y, z, roll, pitch, yaw,  # eta
    0.5, 0, 0, 0, 0, 0           # nu (默认速度)
])
vehicle.reset(state_12d)  # 12D
```

---

## 总结

### ✅ 完成的工作

1. ✅ 统一所有vehicle的reset参数名为`state`
2. ✅ 严格限制为12D state输入
3. ✅ 移除6D eta支持
4. ✅ 添加维度检查和清晰的错误提示
5. ✅ 更新所有文档和注释
6. ✅ 验证所有场景配置正常工作

### 🎯 核心改进

- **简化**: API更简单，只需要知道12D state
- **统一**: 所有vehicle行为一致
- **清晰**: 文档明确，错误提示清晰
- **可靠**: 维度检查防止错误

### 📝 标准定义

**12D State向量**:
```
[x, y, z, φ, θ, ψ, u, v, w, p, q, r]
 └─position─┘ └attitude┘ └─linear─┘ └angular┘
 └────────eta (η)──────┘ └─────nu (ν)──────┘
```

---

**结论**: State已完全统一为12D，API简洁清晰，所有测试通过！✅

