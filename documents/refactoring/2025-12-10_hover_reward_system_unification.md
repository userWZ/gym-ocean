# Hover 奖励系统统一重构

**日期**: 2025-12-10
**任务**: 将 Hover 环境的奖励系统重构为与 PathFollowing 一致的二级架构
**状态**: ✅ 完成

---

## 📋 重构目标

将 Hover 环境的奖励系统从简单的**一级架构**（单层权重）重构为**二级架构**（组件化 + 内部参数），与 PathFollowing 保持一致。

---

## 🏗️ 架构对比

### **重构前：一级架构**

```python
# HoverReward (旧)
class HoverReward:
    def __init__(self, weights: Dict[str, float], ...):
        self.weights = weights  # 简单权重字典

    def compute(self, state_dict, action):
        reward = 0.0
        reward += self.weights['position'] * error
        reward += self.weights['velocity'] * speed
        # ...
        return reward, info  # 返回标量 + info
```

**配置**：
```yaml
reward_weights:
  position: 0.1
  velocity: 0.05
  stable: 0.1
```

**问题**：
- ❌ 无法组件化开关
- ❌ 缺少内部可调参数
- ❌ 与 PathFollowing 架构不一致

---

### **重构后：二级架构**

```python
# HoverReward (新)
class HoverReward:
    def __init__(
        self,
        position_tracking_cfg: Dict,  # 组件内部参数
        attitude_cfg: Dict,
        obstacle_cfg: Dict,
        ...
    ):
        self.k_position = position_tracking_cfg.get('k_position', 1.0)
        self.k_velocity = position_tracking_cfg.get('k_velocity', 0.5)
        # ...

    def compute(self, state_dict, action, energy_monitor=None):
        reward_components = {}
        reward_components['position_tracking'] = self._compute_position_tracking(...)
        reward_components['attitude_stability'] = self._compute_attitude_stability(...)
        reward_components['smoothness'] = ...
        # ...
        return reward_components, detail_info  # 返回组件字典 + 详细信息
```

**配置**：
```yaml
# 第一级：启用哪些组件
rewards:
  - position_tracking
  - attitude_stability
  - smoothness
  - energy

# 第一级：组件权重
reward_weights:
  position_tracking: 1.0
  attitude_stability: 0.3
  smoothness: 0.1
  energy: 0.5

# 第二级：组件内部参数
reward_configs:
  position_tracking:
    k_position: 1.0
    k_velocity: 0.5
    k_stability_bonus: 0.1
    k_stability_progress: 0.5

  attitude_stability:
    k_attitude: 0.1
    k_yaw_rate: 0.05
```

**优势**：
- ✅ 组件化开关（通过 `rewards` 列表）
- ✅ 精细参数控制（通过 `reward_configs`）
- ✅ 与 PathFollowing 架构统一
- ✅ 更好的可组合性和可扩展性

---

## 🎯 奖励组件设计

### **组件层级结构**

```
HoverReward.compute() → Dict[str, float]:
├── position_tracking      # 综合奖励（主任务）
│   ├── position_error     # 位置误差惩罚（归一化）
│   ├── velocity_error     # 速度惩罚（鼓励静止）
│   ├── stability_bonus    # 稳定奖励（在容差内）
│   └── stability_progress # 进度奖励（0~1）
├── attitude_stability     # 姿态稳定
│   ├── roll/pitch         # 姿态偏离惩罚
│   └── yaw_rate           # 偏航率惩罚
├── smoothness             # 动作平滑度
├── energy                 # 能量效率（EnergyMonitor）
├── obstacle_avoidance     # 避障（传感器）
├── collision              # 碰撞惩罚（固定）
└── success                # 任务完成奖励（固定）
```

### **组件说明**

| 组件名 | 类型 | 说明 | 建议权重 |
|--------|------|------|----------|
| **position_tracking** | 综合 | 位置跟踪主任务（position + velocity + stability） | 1.0 |
| **attitude_stability** | 独立 | 姿态稳定性（roll, pitch, yaw_rate） | 0.3 |
| **smoothness** | 独立 | 动作平滑度（action_change） | 0.1 |
| **energy** | 独立 | 能量效率（来自 EnergyMonitor） | 0.5 |
| **obstacle_avoidance** | 独立 | 避障（基于传感器读数） | 0.4 |
| **collision** | 固定 | 碰撞惩罚（始终启用） | 10.0 |
| **success** | 固定 | 任务完成奖励（始终启用） | 100.0 |

---

## 🔧 修改文件清单

### **1. `gym_ocean/envs/hover/rewards.py`**

**主要变更**：
- ✅ 构造函数从 `weights` 改为 `position_tracking_cfg`, `attitude_cfg`, `obstacle_cfg`
- ✅ `compute()` 返回从 `(float, dict)` 改为 `(Dict[str, float], Dict[str, float])`
- ✅ 添加私有方法：
  - `_compute_position_tracking()`: 综合位置跟踪奖励
  - `_compute_attitude_stability()`: 姿态稳定奖励
  - `_compute_control_quality()`: 平滑度 + 控制效率
  - `_compute_obstacle_avoidance()`: 避障奖励
- ✅ 支持 `energy_monitor` 参数
- ✅ 跟踪 `_last_action` 用于计算平滑度

**新增功能**：
- 稳定进度奖励（`stability_progress`）
- 控制效率惩罚（`control_efficiency`）
- 避障支持（基于传感器）

---

### **2. `gym_ocean/config/hover/default.yaml`**

**主要变更**：
```yaml
# 新增：奖励组件启用列表
rewards:
  - position_tracking
  - attitude_stability
  - smoothness
  - energy

# 扩展：奖励权重
reward_weights:
  position_tracking: 1.0     # 主任务
  attitude_stability: 0.3    # 姿态稳定
  smoothness: 0.1            # 平滑度
  energy: 0.5                # 能量效���
  obstacle_avoidance: 0.4    # 避障
  collision: 10.0            # 碰撞
  success: 100.0             # 完成

# 新增：二级参数配置
reward_configs:
  position_tracking:
    k_position: 1.0
    k_velocity: 0.5
    k_stability_bonus: 0.1
    k_stability_progress: 0.5
    k_smoothness: 0.1
    k_control_efficiency: 0.05
    success_bonus: 100.0

  attitude_stability:
    k_attitude: 0.1
    k_yaw_rate: 0.05

  obstacle_avoidance:
    sonar_range: 25.0
    sensor_span: [140, 140]
    sensor_suite: [15, 15]
```

---

### **3. `gym_ocean/envs/hover/env.py`**

**主要变更**：
- ✅ 移除 `REWARD_SCHEMA` 和 `_load_reward_weights()`
- ✅ 更新 `__init__()` 中的 `HoverReward` 初始化：
  ```python
  self.reward_model = HoverReward(
      position_tracking_cfg=reward_configs.get('position_tracking', {}),
      attitude_cfg=reward_configs.get('attitude_stability', {}),
      obstacle_cfg=reward_configs.get('obstacle_avoidance', {}),
      position_tolerance=self._position_tolerance,
      hold_duration=self._hold_duration,
      max_position_error=self._max_position_error,
  )
  ```
- ✅ 重写 `_compute_reward()` 支持组件权重和开关：
  ```python
  def _compute_reward(self, state_dict, action):
      reward_components, detail_info = self.reward_model.compute(
          state_dict, action, energy_monitor=self.energy_monitor
      )

      # 应用权重和开关
      enabled_rewards = set(self._env_config.rewards or [])
      total_reward = 0.0
      for component_name, component_value in reward_components.items():
          if component_name in enabled_rewards or component_name in ('collision', 'success'):
              weight = reward_weights.get(component_name, 1.0)
              total_reward += component_value * weight

      return total_reward, reward_info
  ```

---

## 📊 与 PathFollowing 的对齐

### **PathFollowing 奖励组件**
```python
PathFollowingReward.compute() → Dict[str, float]:
├── tracking               # 综合（cross_track + heading + pitch + progress）
├── obstacle_avoidance     # 独立
├── roll_stability         # 独立
├── smoothness             # 独立
├── energy                 # 独立
└── completion             # 独立
```

### **Hover 奖励组件**
```python
HoverReward.compute() → Dict[str, float]:
├── position_tracking      # 综合（position + velocity + stability）
├── attitude_stability     # 独立（对应 roll_stability）
├── smoothness             # 独立
├── energy                 # 独立
├── obstacle_avoidance     # 独立
├── collision              # 独立（新增）
└── success                # 独立（对应 completion）
```

**对齐点**：
- ✅ 都使用二级配置（`reward_configs`）
- ✅ 都返回 `Dict[str, float]` 组件字典
- ✅ 都支持组件开关（`rewards` 列表）
- ✅ 都支持 `energy_monitor` 参数
- ✅ 都有综合奖励 + 独立奖励

**差异点**：
- Hover 有 `collision` 和 `success`（固定启用）
- PathFollowing 有 `completion`（可选启用）
- Hover 的 `position_tracking` 包含 `stability_progress`（特有）

---

## 🎓 使用示例

### **示例 1：默认配置**
```python
env = gym.make('Ocean-Hover-v0')
# 使用 config/hover/default.yaml
# 启用: position_tracking, attitude_stability, smoothness, energy
```

### **示例 2：自定义组件**
```yaml
# my_hover_config.yaml
rewards:
  - position_tracking
  - smoothness

reward_weights:
  position_tracking: 1.5
  smoothness: 0.2
```

### **示例 3：调整内部参数**
```yaml
reward_configs:
  position_tracking:
    k_position: 2.0              # 增加位置误差权重
    k_stability_bonus: 0.5       # 增加稳定奖励
    k_stability_progress: 1.0    # 增加进度奖励
```

---

## ✅ 测试建议

1. **基本功能测试**：
   ```python
   env = gym.make('Ocean-Hover-v0')
   obs, info = env.reset()
   obs, reward, term, trunc, info = env.step(env.action_space.sample())
   print(info)  # 检查 reward_info 结构
   ```

2. **组件开关测试**：
   ```python
   # 只启用 position_tracking
   config = load_config('hover/default')
   config['rewards'] = ['position_tracking']
   env = create_env_from_config(config)
   ```

3. **参数调整测试**：
   ```python
   config['reward_configs']['position_tracking']['k_position'] = 5.0
   env = create_env_from_config(config)
   ```

---

## 📝 兼容性说明

### **向后兼容**
- ❌ **不兼容**：旧配置文件需要更新
- ✅ **API 兼容**：环境接口未改变（`reset()`, `step()`）

### **迁移指南**
旧配置：
```yaml
reward_weights:
  position: 0.1
  velocity: 0.05
```

新配置：
```yaml
rewards: [position_tracking]
reward_weights:
  position_tracking: 1.0
reward_configs:
  position_tracking:
    k_position: 0.1
    k_velocity: 0.05
```

---

## 🚀 后续优化方向

1. **统一接口**：为所有任务（PathFollowing, Hover, TrajectoryTracking, Docking）创建统一的奖励基类
2. **奖励可视化**：添加奖励组件的实时绘图
3. **自动调参**：基于任务难度自动调整奖励权重
4. **奖励预设**：为不同训练阶段提供预设（beginner, intermediate, expert）

---

## 📚 相关文档

- `documents/architecture/2025-12-10_path_following_task_specification.md`: PathFollowing 任务规范
- `documents/refactoring/2025-12-10_reward_system_unification.md`: 奖励系统统一重构
- `gym_ocean/config/hover/default.yaml`: Hover 默认配置
- `gym_ocean/config/path_following/default.yaml`: PathFollowing 配置参考

---

## 总结

本次重构成功将 Hover 环境的奖励系统升级为与 PathFollowing 一致的二级架构，实现了：

✅ **组件化设计**：7 个独立奖励组件
✅ **灵活配置**：二级参数系统（组件开关 + 内部参数）
✅ **架构统一**：与 PathFollowing 保持一致
✅ **功能增强**：稳定进度奖励、避障支持、能量监控
✅ **可扩展性**：易于添加新组件和调整参数

这为后续统一所有任务的奖励系统奠定了基础！
