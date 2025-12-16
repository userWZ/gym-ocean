# NTNU Vehicle Bug修复

生成时间：2025-12-02

---

## 问题

场景配置验证时发现NTNU vehicle出现状态维度错误：

```
ValueError: operands could not be broadcast together with shapes (12,) (6,)
```

---

## 根本原因

### Bug定位

错误发生在`ntnu_dynamics.py`第369行：

```python
eta_dot = J(eta) @ (nu_r + nu_c)
```

其中：
- `J(eta)`: (6, 6)矩阵
- `nu_r`: 应该是6维
- `nu_c`: 应该是6维
- 但实际`nu_r`是12维！

### 原因追溯

1. **WorldGenerator生成12D初始状态**：
   ```python
   # world_generator.py line 452
   initial_state = np.zeros(12)  # [x,y,z,φ,θ,ψ,u,v,w,p,q,r]
   ```

2. **AUVEnv传递12D状态给vehicle.reset**：
   ```python
   # auv_env.py line 343
   self.vehicle.reset(self._environs.initial_state)  # 12D
   ```

3. **NTNU.reset错误处理12D输入**：
   ```python
   # 旧代码
   def reset(self, eta: np.ndarray = None):
       if eta is not None:
           init_eta = np.asarray(eta)  # ❌ 将12D当作eta处理
       else:
           init_eta = np.hstack([cfg.initial_position, cfg.initial_attitude])
       
       init_nu = np.hstack([cfg.initial_velocity, cfg.initial_angular_velocity])
       self._state = np.hstack([init_eta, init_nu])  # ❌ 12D + 6D = 18D！
   ```

4. **导致状态维度错误**：
   - `self._state`变成18维
   - `state[6:]`变成12维（而不是预期的6维）
   - `nu_r + nu_c`失败（12维 + 6维）

---

## 修复方案

### 修改NTNU.reset()方法

让其能正确处理6D和12D输入：

```python
def reset(self, state_or_eta: np.ndarray = None) -> np.ndarray:
    """
    Reset vehicle to initial state.

    Args:
        state_or_eta: Initial state, can be:
            - None: Use config defaults
            - 6D [x, y, z, φ, θ, ψ]: Position/attitude only
            - 12D [x, y, z, φ, θ, ψ, u, v, w, p, q, r]: Full state

    Returns:
        Initial state vector (12D)
    """
    cfg = self.config

    if state_or_eta is not None:
        state_or_eta = np.asarray(state_or_eta)
        if state_or_eta.shape[0] == 12:
            # ✅ Full 12D state provided
            self._state = state_or_eta.copy()
        elif state_or_eta.shape[0] == 6:
            # ✅ Only eta (position/attitude) provided
            init_eta = state_or_eta
            init_nu = np.hstack([cfg.initial_velocity, cfg.initial_angular_velocity])
            self._state = np.hstack([init_eta, init_nu])
        else:
            raise ValueError(
                f"Invalid state dimension: {state_or_eta.shape[0]}. "
                f"Expected 6 (eta) or 12 (full state)"
            )
    else:
        # Use config defaults
        init_eta = np.hstack([cfg.initial_position, cfg.initial_attitude])
        init_nu = np.hstack([cfg.initial_velocity, cfg.initial_angular_velocity])
        self._state = np.hstack([init_eta, init_nu])

    self._position_dot = np.zeros(3)

    # Reset components
    self.actuators.reset()
    self.energy_model.reset()

    return self._state.copy()
```

---

## 测试验证

### 单元测试

```python
# Test case 1: No argument
vehicle1 = NTNU()
result1 = vehicle1.reset()
assert vehicle1._state.shape == (12,)  # ✅ PASS

# Test case 2: 6D eta
vehicle2 = NTNU()
eta_6d = np.array([1, 2, 3, 0.1, 0.2, 0.3])
result2 = vehicle2.reset(eta_6d)
assert vehicle2._state.shape == (12,)  # ✅ PASS

# Test case 3: 12D full state
vehicle3 = NTNU()
state_12d = np.array([1, 2, 3, 0.1, 0.2, 0.3, 0.5, 0, 0, 0, 0, 0])
result3 = vehicle3.reset(state_12d)
assert vehicle3._state.shape == (12,)  # ✅ PASS
```

### 场景配置验证

```bash
$ python baselines/validate_scenario_configs.py

Total: 11 configs
Passed: 11 ✅
Failed: 0 ❌

🎉 ALL TESTS PASSED!
```

---

## 影响范围

### 修复前 ❌

- ✅ 单独创建NTNU vehicle: 正常
- ❌ 通过AUVEnv创建: 状态维度错误（18D）
- ❌ 所有场景配置: step时崩溃

### 修复后 ✅

- ✅ 单独创建NTNU vehicle: 正常
- ✅ 通过AUVEnv创建: 正常（12D）
- ✅ 所有场景配置: 正常运行

---

## 兼容性

### 向后兼容 ✅

旧代码调用方式仍然有效：

```python
# 方式1：不传参数（使用默认值）
vehicle.reset()  # ✅ 仍然有效

# 方式2：传入6D eta
vehicle.reset(np.array([0, 0, 0, 0, 0, 0]))  # ✅ 仍然有效

# 方式3：传入12D state（新功能）
vehicle.reset(np.array([0, 0, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0]))  # ✅ 新支持
```

---

## 相关文件

### 修改的文件

- ✅ `gym_ocean/vehicles/ntnu/ntnu.py` - 修复reset方法

### 受益的文件

- ✅ `gym_ocean/envs/auv_env.py` - 现在可以正确传递12D initial_state
- ✅ `gym_ocean/core/world_generator.py` - 生成的12D状态被正确处理
- ✅ 所有场景配置文件 - 现在都能正常运行

---

## 总结

### 问题本质

NTNU.reset()的API设计与实际使用不匹配：
- **设计**: 接收6D eta参数
- **实际**: 被传入12D full state

### 解决方案

让reset()方法智能识别输入维度，同时支持6D和12D输入。

### 效果

✅ **11/11场景配置全部通过！**

---

**结论**: NTNU vehicle bug已完全修复，所有场景配置现在都能正常运行！🎉

