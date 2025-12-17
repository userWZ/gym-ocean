# TrajectoryTracking 奖励系统重构

**日期**: 2025-12-10
**任务**: 将 TrajectoryTracking 环境的奖励系统重构为二级架构，参考 TT_OA 项目的设计
**状态**: ✅ 完成

---

## 📋 重构目标

将 TrajectoryTracking 环境的奖励系统从**一��架构**（简单权重）重构为**二级架构**（组件化 + 内部参数），并整合 TT_OA 项目的奖励设计思路。

---

## 🎯 参考来源

### **TT_OA 项目奖励设计**

从 `/Users/wangzihao/Projects/TT_OA/env/auv_tracking_obstacle_avoidance_env.py` 提取的关键设计：

1. **位置跟踪**：使用 `tanh` 归一化（`-tanh(d_path / 10.0)`）
2. **姿态跟踪**：使用 `cos` 函数（`cos(pitch_error)`, `cos(yaw_error)`）
3. **进步奖励**：跟踪相对上一步的改进
4. **避障奖励**：
   - 距离 < safe_distance: 指数惩罚 `-exp(-d / safe_distance)`
   - 距离 >= safe_distance: 小额奖励 `0.1`
   - 远离障碍物: 额外进步奖励

---

## 🏗️ 架构对比

### **重构前：一级架构**

```python
# TrajectoryTrackingReward (旧)
class TrajectoryTrackingReward:
    def __init__(self, weights: Dict[str, float], max_position_error: float):
        self.weights = weights

    def compute(self, state_dict, action):
        reward = 0.0
        reward += self.weights['position'] * pos_error / max_error
        reward += self.weights['velocity'] * vel_error
        # ...
        return reward, info
```

**配置**：
```yaml
reward_weights:
  position: 0.1
  velocity: 0.05
```

---

### **重构后：二级架构**

```python
# TrajectoryTrackingReward (新)
class TrajectoryTrackingReward:
    def __init__(
        self,
        position_tracking_cfg: Dict,
        velocity_tracking_cfg: Dict,
        attitude_tracking_cfg: Dict,
        obstacle_cfg: Dict,
        ...
    ):
        self.k_position = position_tracking_cfg.get('k_position', 1.0)
        self.k_pitch = attitude_tracking_cfg.get('k_pitch', 0.5)
        # ...

    def compute(self, state_dict, action, energy_monitor=None):
        reward_components = {}
        reward_components['position_tracking'] = self._compute_position_tracking(...)
        reward_components['velocity_tracking'] = self._compute_velocity_tracking(...)
        reward_components['attitude_tracking'] = self._compute_attitude_tracking(...)
        # ...
        return reward_components, detail_info
```

**配置**：
```yaml
rewards: [position_tracking, velocity_tracking, attitude_tracking, ...]
reward_weights: {position_tracking: 1.0, ...}
reward_configs:
  position_tracking:
    k_position: 1.0
    k_progress: 0.5
    position_scale: 10.0
  attitude_tracking:
    k_pitch: 0.5
    k_yaw: 0.5
```

---

## 🎯 奖励组件设计

### **组件层级结构**

```
TrajectoryTrackingReward.compute() → Dict[str, float]:
├── position_tracking       # 综合奖励（位置 + 进步）
│   ├── position_error      # tanh 归一化惩罚
│   └── progress_reward     # 相对上一步的改进
├── velocity_tracking       # 速度跟踪
│   └── velocity_error      # tanh 归一化惩罚
├── attitude_tracking       # 姿态跟踪（综合）
│   ├── pitch_reward        # cos(pitch_error)
│   ├── yaw_reward          # cos(yaw_error)
│   ├── attitude_stability  # roll/pitch 稳定性
│   └── yaw_rate_stability  # yaw rate 稳定性
├── smoothness              # 动作平滑度
├── energy                  # 能量效率
├── obstacle_avoidance      # 避障（传感器/距离）
├── collision               # 碰撞惩罚（固定）
└── completion              # 轨迹完成奖励（固定）
```

---

## 📊 关键创新点

### **1. TT_OA 启发的设计**

#### **位置跟踪（tanh 归一化）**
```python
# 参考 TT_OA: -tanh(d_path / 10.0)
position_penalty = -np.tanh(pos_norm / self.position_scale) * self.k_position
```
**优势**：
- 误差大时惩罚趋于恒定（避免爆炸）
- 误���小时更敏感
- 归一化到 [-1, 0] 范围

#### **姿态跟踪（cos 函数）**
```python
# 参考 TT_OA: cos(pitch_error), cos(yaw_error)
pitch_reward = np.cos(pitch_error) * self.k_pitch  # [0, k_pitch]
yaw_reward = np.cos(yaw_error) * self.k_yaw
```
**优势**：
- 误差为 0 时奖励最大
- 误差为 ±π 时奖励最小
- 自然的周期性处理

#### **避障（指数惩罚 + 进步奖励）**
```python
# 参考 TT_OA
if obstacle_distance < safe_distance:
    obstacle_reward = -np.exp(-obstacle_distance / safe_distance)
else:
    obstacle_reward = 0.1

# 进步奖励
if distance_improvement > 0:
    obstacle_reward += 0.5 * distance_improvement
```
**优势**：
- 距离越近惩罚指数增长
- 鼓励远离障碍物
- 保持安全距离有奖励

---

### **2. 进步奖励机制**

跟踪相对上一步的改进：
```python
if self._last_position_error is not None:
    improvement = self._last_position_error - pos_norm
    progress_reward = np.clip(improvement * self.k_progress, -1.0, 1.0)
```

**应用场景**：
- 位置跟踪：鼓励逐步靠近目标
- 避障：鼓励远离障碍物

---

## 🎓 奖励组件说明

| 组件名 | 类型 | 说明 | 建议权重 | TT_OA 对应 |
|--------|------|------|----------|-----------|
| **position_tracking** | 综合 | 位置跟踪��tanh + progress） | 1.0 | path_reward |
| **velocity_tracking** | 独立 | 速度跟踪（tanh） | 0.5 | - |
| **attitude_tracking** | 综合 | 姿态跟踪（cos pitch/yaw + stability） | 1.0 | pitch_reward + yaw_reward |
| **smoothness** | 独立 | 动作平滑度 | 0.1 | - |
| **energy** | 独立 | 能量效率 | 0.5 | - |
| **obstacle_avoidance** | 独立 | 避障（指数惩罚） | 2.0 | obstacle_reward |
| **collision** | 固定 | 碰撞惩罚 | 1.0 | collision_penalty |
| **completion** | 固定 | 轨迹完成奖励 | 1.0 | - |

---

## 🔧 修改文件清单

### **1. `gym_ocean/envs/trajectory_tracking/rewards.py`**

**主要变更**：
- ✅ 构造函数：4 个 cfg 字典（position, velocity, attitude, obstacle）
- ✅ `compute()` 返回：`(Dict[str, float], Dict[str, float])`
- ✅ 8 个私有方法：
  - `_compute_position_tracking()`: tanh 归一化 + 进步奖励
  - `_compute_velocity_tracking()`: tanh 归一化
  - `_compute_attitude_tracking()`: cos pitch/yaw + stability
  - `_compute_control_quality()`: 平滑度 + 效率
  - `_compute_obstacle_avoidance_sensor()`: 传感器避障
  - `_compute_obstacle_avoidance_distance()`: 距离避障（TT_OA 风格）
- ✅ 状态跟踪：`_last_action`, `_last_position_error`, `_last_obstacle_distance`

**新增功能**：
- TT_OA 风格的位置归一化（tanh）
- TT_OA 风格的姿态奖励（cos）
- TT_OA 风格的避障（指数惩罚 + 进步奖励）
- 双模式避障（传感器/距离）

---

### **2. `gym_ocean/config/trajectory_tracking/default.yaml`**

**主要变更**：
```yaml
# 新增：奖励组件启用列表
rewards:
  - position_tracking
  - velocity_tracking
  - attitude_tracking
  - smoothness
  - energy

# 扩展：奖励权重（参考 TT_OA）
reward_weights:
  position_tracking: 1.0
  velocity_tracking: 0.5
  attitude_tracking: 1.0
  smoothness: 0.1
  energy: 0.5
  obstacle_avoidance: 2.0
  collision: 1.0
  completion: 1.0

# 新增：二级参数配置
reward_configs:
  position_tracking:
    k_position: 1.0
    k_progress: 0.5
    position_scale: 10.0  # tanh 尺度

  velocity_tracking:
    k_velocity: 0.5
    velocity_scale: 2.0

  attitude_tracking:
    k_pitch: 0.5
    k_yaw: 0.5
    k_attitude_stability: 0.1
    k_yaw_rate: 0.05

  obstacle_avoidance:
    safe_distance: 3.0  # TT_OA 参数
```

---

### **3. `gym_ocean/envs/trajectory_tracking/env.py`**

**主要变更**：
- ✅ 移除 `REWARD_SCHEMA` 和 `_load_reward_weights()`
- ✅ 更新 `__init__()` 中的 `TrajectoryTrackingReward` 初始化
- ✅ 重写 `_compute_reward()` 支持组件权重和开关

---

## 📊 与其他任务对比

| 任务 | 主要奖励 | 特色组件 | TT_OA 参考 |
|------|----------|----------|-----------|
| **PathFollowing** | tracking | cross_track + heading | ❌ |
| **Hover** | position_tracking | stability_progress | ❌ |
| **TrajectoryTracking** | position + attitude | pitch/yaw (cos) | ✅ |
| **Docking** | - | - | ❌ |

---

## 🎓 使用示例

### **示例 1：默认配置**
```python
env = gym.make('Ocean-TrajectoryTracking-v0')
# 使用 config/trajectory_tracking/default.yaml
# 启用: position_tracking, velocity_tracking, attitude_tracking, smoothness, energy
```

### **示例 2：启用避障**
```yaml
# my_trajectory_config.yaml
rewards:
  - position_tracking
  - velocity_tracking
  - attitude_tracking
  - obstacle_avoidance  # 新增

reward_weights:
  obstacle_avoidance: 2.0
```

### **示例 3：调整 TT_OA 参数**
```yaml
reward_configs:
  position_tracking:
    position_scale: 5.0  # 减小尺度，更敏感
  attitude_tracking:
    k_pitch: 1.0         # 增加 pitch 权重
  obstacle_avoidance:
    safe_distance: 5.0   # 增大安全距离
```

---

## 🔬 TT_OA 对比分析

### **相同点**
| 特性 | TT_OA | gym-ocean TrajectoryTracking |
|------|-------|----------------------------|
| 位置归一化 | `tanh(d_path / 10.0)` | `tanh(pos_error / position_scale)` |
| Pitch 奖励 | `cos(pitch_error)` | `cos(pitch_error) * k_pitch` |
| Yaw 奖励 | `cos(yaw_error)` | `cos(yaw_error) * k_yaw` |
| 避障指数惩罚 | `-exp(-d / safe_distance)` | `-exp(-d / safe_distance)` |
| 进步奖励 | `clip(progress * 0.5, -1, 1)` | `clip(improvement * k_progress, -1, 1)` |

### **扩展点**
| 特性 | TT_OA | gym-ocean |
|------|-------|----------|
| 速度跟踪 | ❌ | ✅ 独立组件 |
| 能量监控 | ❌ | ✅ EnergyMonitor 集成 |
| 传感器避障 | ❌ | ✅ 双模式（传感器/距离） |
| 组件开关 | ❌ | ✅ `rewards` 列表 |
| 二级配置 | ❌ | ✅ `reward_configs` |

---

## ✅ 测试建议

1. **基本功能测试**：
   ```python
   env = gym.make('Ocean-TrajectoryTracking-v0')
   obs, info = env.reset()
   obs, reward, term, trunc, info = env.step(env.action_space.sample())
   print(info['reward_info'])  # 检查组件结构
   ```

2. **TT_OA 风格测试**：
   ```python
   # 测试 tanh 归一化
   assert 'position_penalty' in info['reward_info']
   # 测试 cos 姿态奖励
   assert 'pitch_reward' in info['reward_info']
   assert 'yaw_reward' in info['reward_info']
   ```

3. **避障测试**：
   ```python
   # 启用避障
   config = load_config('trajectory_tracking/default')
   config['rewards'].append('obstacle_avoidance')
   env = create_env_from_config(config)
   ```

---

## 📝 兼容性说明

### **向后兼容**
- ❌ **不兼容**：旧配置需更新
- ✅ **API 兼容**：环境接口未改变

### **迁移指南**
旧配置：
```yaml
reward_weights:
  position: 0.1
  velocity: 0.05
```

新配置：
```yaml
rewards: [position_tracking, velocity_tracking]
reward_weights:
  position_tracking: 1.0
  velocity_tracking: 0.5
reward_configs:
  position_tracking:
    k_position: 1.0
    position_scale: 10.0
```

---

## 🚀 后续优化方向

1. **参数自动调优**：基于 TT_OA 的成功经验自动调整权重
2. **LOS 制导集成**：参考 TT_OA 的 LOS 算法（`_update_desired_states`）
3. **动态难度**：根据轨迹复杂度自适应调整奖励权重
4. **可视化对比**：与 TT_OA 的奖励曲线对比

---

## 📚 相关文档

- `documents/refactoring/2025-12-10_hover_reward_system_unification.md`: Hover 奖励重构
- `gym_ocean/config/trajectory_tracking/default.yaml`: 默认配置
- `/Users/wangzihao/Projects/TT_OA/env/auv_tracking_obstacle_avoidance_env.py`: TT_OA 参考实现

---

## 总结

本次重构成功将 TrajectoryTracking 环境的奖励系统升级为二级架构，并整合了 TT_OA 项目的优秀设计：

✅ **TT_OA 设计借鉴**：tanh 归一化、cos 姿态奖励、指数避障惩罚
✅ **组件化设计**：8 个独立奖励组件
✅ **灵活配置**：二级参数系统
✅ **架构统一**：与 PathFollowing/Hover 保持一致
✅ **功能增强**：双模式避障、进步奖励、能量监控

这为后续与 TT_OA 项目的深度集成奠定了基础！
