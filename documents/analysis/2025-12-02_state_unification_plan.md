# State统一规范计划

生成时间：2025-12-02

---

## 统一目标

**所有vehicle使用统一的12维state向量**：

```
state = [x, y, z, φ, θ, ψ, u, v, w, p, q, r]
         └─────────┘  └─────────┘  └─────────┘  └─────────┘
         position(3)  attitude(3)  linear_vel(3) angular_vel(3)
         
         └───────────────────────┘  └──────────────────────────┘
                 η (6D)                      ν (6D)
```

### 术语定义

- **state**: 12维完整状态向量
- **eta (η)**: state的前6维 = position + attitude
- **nu (ν)**: state的后6维 = linear_velocity + angular_velocity

---

## 当前状态审计

### 1. Vehicle基类 ✅ 已规范

```python
# gym_ocean/core/vehicle.py
class Vehicle(ABC):
    def __init__(self, config: Dict, initial_state: Optional[np.ndarray] = None):
        self._state = initial_state if initial_state is not None else self.get_default_state()
    
    @abstractmethod
    def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
        """Reset to initial state (12D)."""
        pass
```

**结论**: ✅ 基类使用`state`参数名，规范清晰

---

### 2. NTNU Vehicle ⚠️ 需要统一

**当前状态**:
```python
# ntnu.py
def reset(self, state_or_eta: np.ndarray = None):  # ⚠️ 参数名不一致
    """
    Args:
        state_or_eta: Can be 6D eta or 12D state
    """
    if state_or_eta.shape[0] == 12:
        self._state = state_or_eta.copy()
    elif state_or_eta.shape[0] == 6:
        self._state = np.hstack([state_or_eta, default_nu])
```

**问题**:
1. 参数名`state_or_eta`与Vehicle基类的`state`不一致
2. 支持6D输入增加了复杂性

**统一方案**:
```python
def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Reset vehicle to initial state.
    
    Args:
        state: 12D state vector [x,y,z,φ,θ,ψ,u,v,w,p,q,r]
               If None, use config defaults
               For backward compatibility, also accepts 6D eta
    
    Returns:
        12D state vector
    """
    if state is not None:
        state = np.asarray(state)
        if state.shape[0] == 12:
            # Standard: 12D full state
            self._state = state.copy()
        elif state.shape[0] == 6:
            # Backward compatibility: 6D eta
            # Extend with default velocities
            init_nu = np.hstack([
                self.config.initial_velocity,
                self.config.initial_angular_velocity
            ])
            self._state = np.hstack([state, init_nu])
        else:
            raise ValueError(
                f"Invalid state dimension: {state.shape[0]}. "
                f"Expected 12 (full state) or 6 (eta for backward compatibility)"
            )
    else:
        # Use config defaults
        init_eta = np.hstack([
            self.config.initial_position,
            self.config.initial_attitude
        ])
        init_nu = np.hstack([
            self.config.initial_velocity,
            self.config.initial_angular_velocity
        ])
        self._state = np.hstack([init_eta, init_nu])
    
    # Reset subsystems
    self.actuators.reset()
    self.energy_model.reset()
    self._position_dot = np.zeros(3)
    
    return self._state.copy()
```

---

### 3. Remus100 Vehicle ✅ 已规范

**当前状态**:
```python
# remus100.py
def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Args:
        state: Initial state (if None, use default)
    """
    if state is None:
        self._state = self.get_default_state()  # 12D
    else:
        self._state = state.copy()
```

**问题**: ⚠️ 不支持6D eta输入

**统一方案**:
```python
def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Reset AUV to initial state.
    
    Args:
        state: 12D state vector [x,y,z,φ,θ,ψ,u,v,w,p,q,r]
               If None, use config defaults
               For backward compatibility, also accepts 6D eta
    
    Returns:
        12D state vector
    """
    if state is not None:
        state = np.asarray(state)
        if state.shape[0] == 12:
            # Standard: 12D full state
            self._state = state.copy()
        elif state.shape[0] == 6:
            # Backward compatibility: 6D eta
            # Extend with default velocities
            default_state = self.get_default_state()
            self._state = state.copy()
            self._state = np.hstack([state, default_state[6:12]])
        else:
            raise ValueError(
                f"Invalid state dimension: {state.shape[0]}. "
                f"Expected 12 (full state) or 6 (eta for backward compatibility)"
            )
    else:
        self._state = self.get_default_state()
    
    # Reset subsystems
    self.actuators.reset()
    
    # Reset time tracking
    self._episode_time = 0.0
    self._step_count = 0
    
    return self._state.copy()
```

---

### 4. WorldGenerator ✅ 已规范

```python
def _generate_initial_state(...) -> np.ndarray:
    """Generate initial vehicle state."""
    initial_state = np.zeros(12)  # ✅ 明确12D
    
    # Set position (0:3)
    initial_state[0:3] = waypoints[0]
    
    # Set attitude (3:6)
    heading, pitch = path.get_direction_angles(0.0)
    initial_state[4] = pitch
    initial_state[5] = heading
    
    # Set initial velocity (6:12)
    initial_state[6] = 0.5  # u
    
    return initial_state
```

**结论**: ✅ WorldGenerator清晰地生成12D state

---

### 5. AUVEnv ✅ 已规范

```python
# auv_env.py
self.vehicle.reset(self._environs.initial_state)  # 传递12D state
```

**结论**: ✅ AUVEnv正确传递12D state

---

## 统一方案总结

### 规范定义

**12D State向量**:
```
Index   Name    Description             Unit    Range
-----   ----    -----------             ----    -----
0       x       North position          m       [-∞, ∞]
1       y       East position           m       [-∞, ∞]
2       z       Down position           m       [-∞, 0]
3       φ       Roll angle              rad     [-π, π]
4       θ       Pitch angle             rad     [-π/2, π/2]
5       ψ       Yaw angle               rad     [-π, π]
6       u       Surge velocity          m/s     [-5, 5]
7       v       Sway velocity           m/s     [-5, 5]
8       w       Heave velocity          m/s     [-5, 5]
9       p       Roll rate               rad/s   [-2, 2]
10      q       Pitch rate              rad/s   [-2, 2]
11      r       Yaw rate                rad/s   [-2, 2]
```

**子向量**:
- **eta (η)**: `state[0:6]` = position + attitude
- **nu (ν)**: `state[6:12]` = linear_velocity + angular_velocity
- **position**: `state[0:3]` = [x, y, z]
- **attitude**: `state[3:6]` = [φ, θ, ψ]
- **linear_velocity**: `state[6:9]` = [u, v, w]
- **angular_velocity**: `state[9:12]` = [p, q, r]

---

### 统一API

**所有Vehicle类的reset方法**:
```python
def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Reset vehicle to initial state.
    
    Args:
        state: Initial state vector
               - If None: Use config defaults
               - If 12D: Full state [x,y,z,φ,θ,ψ,u,v,w,p,q,r]
               - If 6D: Only eta [x,y,z,φ,θ,ψ], velocities set to defaults
    
    Returns:
        12D state vector
    """
```

**标准化规则**:
1. ✅ 参数名统一为`state`（不再用`eta`, `state_or_eta`, `initial_state`）
2. ✅ 返回值固定为12D state
3. ✅ 内部存储`self._state`固定为12D
4. ✅ 支持6D输入（向后兼容），但主要推荐12D

---

## 修改清单

### 需要修改的文件

1. ✅ `gym_ocean/core/vehicle.py` - 基类已规范
2. ⚠️ `gym_ocean/vehicles/ntnu/ntnu.py` - 参数名需要统一
3. ⚠️ `gym_ocean/vehicles/remus100/remus100.py` - 需要添加6D支持
4. ✅ `gym_ocean/core/world_generator.py` - 已规范
5. ✅ `gym_ocean/envs/auv_env.py` - 已规范

### 不需要修改的文件

- ✅ `ntnu_dynamics.py` - 内部使用清晰（state, eta, nu）
- ✅ `remus100_dynamics.py` - 内部使用清晰
- ✅ WorldConfig相关文件 - 不涉及state

---

## 向后兼容性

### 兼容旧代码

支持6D eta输入（向后兼容）：
```python
# 旧代码：只传入位姿
vehicle.reset(np.array([0, 0, 0, 0, 0, 0]))  # 6D eta
# ✅ 仍然有效，自动扩展为12D

# 新代码：传入完整状态
vehicle.reset(np.array([0, 0, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0]))  # 12D state
# ✅ 推荐使用
```

---

## 实施步骤

### Step 1: 修改NTNU.reset ⚠️
- 参数名：`state_or_eta` → `state`
- 保持6D/12D智能识别
- 更新文档字符串

### Step 2: 修改Remus100.reset ⚠️
- 添加6D/12D智能识别
- 与NTNU保持一致

### Step 3: 更新文档 ⚠️
- 明确12D state的标准定义
- 说明eta和nu的含义
- 更新所有vehicle类的文档字符串

### Step 4: 测试验证 ⚠️
- 测试12D state输入
- 测试6D eta输入（向后兼容）
- 测试None输入（默认值）

---

## 预期结果

### 统一的使用方式

```python
# 方式1: 使用默认状态
vehicle.reset()  # → 12D state from config

# 方式2: 传入12D state（推荐）
state_12d = np.array([0, 0, -10, 0, 0, 0, 0.5, 0, 0, 0, 0, 0])
vehicle.reset(state_12d)  # → 12D state

# 方式3: 传入6D eta（兼容）
eta_6d = np.array([0, 0, -10, 0, 0, 0])
vehicle.reset(eta_6d)  # → 自动扩展为12D state

# 方式4: WorldGenerator生成（环境使用）
world = world_config.generate()
vehicle.reset(world.initial_state)  # 12D state → ✅
```

### 清晰的属性访问

```python
# 完整状态
state = vehicle.state  # 12D

# 子向量
position = vehicle.position  # state[0:3]
attitude = vehicle.attitude  # state[3:6]
velocity = vehicle.velocity  # state[6:9] (或NED速度)
angular_velocity = vehicle.angular_velocity  # state[9:12]

# 组合向量
eta = state[0:6]  # position + attitude
nu = state[6:12]  # linear_vel + angular_vel
```

---

**下一步**: 执行修改

