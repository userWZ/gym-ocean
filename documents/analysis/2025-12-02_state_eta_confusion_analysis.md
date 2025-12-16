# State vs Eta 混淆问题分析

生成时间：2025-12-02

---

## 问题描述

环境中state和eta的使用存在混淆，需要统一规范。

---

## 术语定义

### 标准6-DOF AUV状态表示

1. **eta (η)**: 6维位姿向量
   ```
   η = [x, y, z, φ, θ, ψ]
   ```
   - `[x, y, z]`: 位置（NED坐标系）
   - `[φ, θ, ψ]`: 姿态角（roll, pitch, yaw）

2. **nu (ν)**: 6维速度向量
   ```
   ν = [u, v, w, p, q, r]
   ```
   - `[u, v, w]`: 线速度（body坐标系）
   - `[p, q, r]`: 角速度（body坐标系）

3. **state**: 12维完整状态向量
   ```
   state = [η, ν] = [x, y, z, φ, θ, ψ, u, v, w, p, q, r]
   ```

---

## 当前使用情况分析

### 1. NTNU Vehicle ✅ 已统一

**状态表示**:
```python
# ntnu.py
self._state = np.zeros(12)  # [η, ν]
```

**reset方法**: ✅ 正确处理
```python
def reset(self, state_or_eta: np.ndarray = None):
    """
    Args:
        state_or_eta: Can be:
            - None: Use defaults
            - 6D [x, y, z, φ, θ, ψ]: Position/attitude only (eta)
            - 12D [x, y, z, φ, θ, ψ, u, v, w, p, q, r]: Full state
    """
    if state_or_eta.shape[0] == 12:
        self._state = state_or_eta.copy()
    elif state_or_eta.shape[0] == 6:
        init_eta = state_or_eta
        init_nu = np.hstack([...])
        self._state = np.hstack([init_eta, init_nu])
```

**属性访问**:
```python
@property
def state(self) -> np.ndarray:
    """Full 12D state vector."""
    return self._state.copy()

@property
def position(self) -> np.ndarray:
    """Position [x, y, z] in NED frame."""
    return self._state[0:3].copy()

@property
def attitude(self) -> np.ndarray:
    """Attitude [φ, θ, ψ]."""
    return self._state[3:6].copy()
```

**结论**: ✅ NTNU vehicle的命名和使用是清晰的

---

### 2. Remus100 Vehicle ⚠️ 需要检查

**状态表示**:
```python
# remus100.py
# State vector (12D):
#     [x, y, z, roll, pitch, yaw, u, v, w, p, q, r]
```

**初始化**: ⚠️ 使用initial_state参数
```python
def __init__(
    self,
    config: Optional[Remus100Config] = None,
    initial_state: Optional[np.ndarray] = None  # ⚠️ 命名：initial_state
):
    super().__init__(config.to_dict(), initial_state)
```

**reset方法**: ❌ 继承自Vehicle基类，需要检查

---

### 3. Vehicle基类 ❌ 需要检查

**问题**: Remus100使用`initial_state`参数，但需要检查Vehicle基类如何处理

需要检查：
1. `Vehicle.__init__`如何处理initial_state
2. `Vehicle.reset`方法的签名和行为
3. 是否与NTNU的reset签名一致

---

### 4. WorldGenerator ✅ 清晰

**生成initial_state**:
```python
def _generate_initial_state(...) -> np.ndarray:
    """Generate initial vehicle state."""
    initial_state = np.zeros(12)  # ✅ 明确是12D
    
    if waypoints is not None and len(waypoints) > 0:
        initial_state[0:3] = waypoints[0]  # position
        if len(waypoints) > 1 and path is not None:
            heading, pitch = path.get_direction_angles(0.0)
            initial_state[4] = pitch
            initial_state[5] = heading
    
    initial_state[6] = 0.5  # u (forward velocity)
    
    return initial_state
```

**结论**: ✅ WorldGenerator清晰地生成12D initial_state

---

### 5. AUVEnv ⚠️ 需要统一命名

**reset中的使用**:
```python
# auv_env.py line 343
self.vehicle.reset(self._environs.initial_state)  # ⚠️ 传递12D state
```

**问题**:
- WorldGenerator生成的叫`initial_state` (12D)
- NTNU.reset接收`state_or_eta` (6D或12D)
- Remus100.__init__接收`initial_state` (维度未知)

---

## 混淆点总结

### 混淆1: reset方法的参数名不一致

| Vehicle | reset参数名 | 支持的维度 | 状态 |
|---------|-----------|----------|------|
| NTNU | `state_or_eta` | 6D或12D | ✅ 清晰 |
| Remus100 | 继承Vehicle基类 | ？ | ⚠️ 需要检查 |

### 混淆2: __init__的参数名不一致

| Vehicle | __init__参数名 | 维度 | 状态 |
|---------|--------------|------|------|
| NTNU | 无initial_state参数 | - | ✅ 清晰 |
| Remus100 | `initial_state` | ？ | ⚠️ 需要检查 |

### 混淆3: 术语使用不统一

- WorldGenerator: `initial_state` (12D) ✅
- NTNU: `state_or_eta` (6D或12D) ✅
- Remus100: `initial_state` (维度未知) ⚠️
- AUVEnv: 传递`initial_state` (12D) ✅

---

## 需要排查的关键点

### 1. Vehicle基类 ❗ 优先

需要检查：
```python
# gym_ocean/core/vehicle.py
class Vehicle:
    def __init__(self, config, initial_state):
        # ❓ 如何处理initial_state？
        # ❓ 是否直接赋值给self._state？
        # ❓ 是否做了维度检查？
        pass
    
    def reset(self, ...):
        # ❓ 签名是什么？
        # ❓ 支持6D还是12D？
        pass
```

### 2. Remus100的reset行为 ❗

需要确认：
- 是否有自己的reset方法？
- 是否完全依赖Vehicle基类？
- 是否支持6D eta输入？

### 3. 统一API设计 ❗

目标：
```python
# 统一的API设计
class Vehicle:
    """Base vehicle class."""
    
    def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Reset vehicle to initial state.
        
        Args:
            state: Initial state, can be:
                - None: Use config defaults
                - 6D [x,y,z,φ,θ,ψ]: Position/attitude (eta)
                - 12D [x,y,z,φ,θ,ψ,u,v,w,p,q,r]: Full state
        
        Returns:
            12D state vector
        """
        pass
```

---

## 建议的统一方案

### 方案A: 全部使用`state`命名 ✅ 推荐

**优点**:
- 清晰：state就是12D
- 简单：减少混淆
- 一致：所有地方都用state

**修改**:
```python
# Vehicle基类
class Vehicle:
    def __init__(self, config: Dict, initial_state: Optional[np.ndarray] = None):
        """
        Args:
            initial_state: 12D state or 6D eta
        """
        pass
    
    def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Args:
            state: 12D state or 6D eta (智能识别)
        """
        pass

# NTNU (修改参数名)
class NTNU:
    def reset(self, state: Optional[np.ndarray] = None):  # ✅ 统一命名
        """
        Args:
            state: 12D state or 6D eta
        """
        if state is not None:
            state = np.asarray(state)
            if state.shape[0] == 12:
                self._state = state.copy()
            elif state.shape[0] == 6:
                # 6D = eta, construct full state
                self._state = np.hstack([state, default_nu])
```

### 方案B: 区分eta和state ⚠️ 不推荐

**缺点**:
- 需要两个参数
- API复杂
- 容易混淆

---

## 行动计划

### 步骤1: 检查Vehicle基类 ✅
- 查看Vehicle.__init__和reset的实现
- 确认当前行为

### 步骤2: 统一reset签名 ✅
- 所有vehicle的reset都使用`state`参数名
- 所有reset都支持智能识别6D/12D

### 步骤3: 统一__init__签名 ✅
- 如果需要initial_state，统一叫`initial_state`
- 都支持6D/12D智能识别

### 步骤4: 更新文档 ✅
- 明确说明12D state = [eta, nu]
- 明确说明6D eta可以自动扩展

### 步骤5: 添加验证 ✅
- 在reset中添加维度检查
- 抛出清晰的错误信息

---

## 预期结果

### 统一后的使用方式

```python
# 方式1: 使用默认配置
vehicle.reset()

# 方式2: 只指定位姿（6D eta）
vehicle.reset(np.array([0, 0, 0, 0, 0, 0]))

# 方式3: 指定完整状态（12D state）
vehicle.reset(np.array([0, 0, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0]))

# WorldGenerator生成12D，直接传递
world = world_config.generate()
vehicle.reset(world.initial_state)  # ✅ 12D state，正常工作
```

---

**下一步**: 检查Vehicle基类的实现

