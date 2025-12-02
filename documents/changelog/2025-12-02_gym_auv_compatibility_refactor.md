# gym_auv 兼容性重构总结

日期：2025-12-02

## 概述

将 `auv_env_v2.py` 的功能重构到 gym_ocean 的组件系统中，而不是作为独立的环境类。这种方式更符合 gym_ocean 的架构设计（组合优于继承）。

## 核心变更

### 1. 奖励组件扩展

**TrackingReward** (`rewards/tracking.py`)
- 新增 `use_cross_track_error` 配置：设为 `False` 可禁用 cross-track error 惩罚（gym_auv 风格）
- 新增 `use_normalized_errors` 配置：设为 `True` 时使用已归一化的 chi_error/upsilon_error

**ObstacleAvoidanceReward** (`rewards/obstacle_avoidance.py`)
- 新增 `mode` 配置：`'distance'`（默认）或 `'sensor'`
- `'sensor'` 模式使用基于传感器读数的避障惩罚，与 gym_auv 一致

**新增 RollStabilityReward** (`rewards/smoothness.py`)
- 惩罚 roll 角度和 roll 角速度
- 配置项：`roll_weight`, `rollrate_weight`

**新增 ControlUsageReward** (`rewards/smoothness.py`)
- 惩罚控制量使用（舵角、升降舵）
- 支持 2D 和 3D 动作空间
- 配置项：`rudder_weight`, `elevator_weight`, `thrust_weight`

### 2. 推力控制组件

**AutoThrustController** (`envs/components/auto_thrust_controller.py`)
- 使用 PI 控制器自动维持巡航速度
- 将 2D 动作 [rudder, elevator] 扩展为 3D 动作 [thrust, rudder, elevator]

**ThrustControlMode**
- `'manual'`：3D 动作空间，PPO 需要学习推力控制
- `'auto'`：2D 动作空间，推力由 PI 控制器自动控制

### 3. AUVEnv 扩展

- 新增 `thrust_mode` 参数（默认 `'manual'`）
- `thrust_mode='auto'` 时使用 2D 动作空间
- `_build_state_dict()` 现在提供：
  - `sensor_readings`：传感器数据
  - `roll`, `roll_rate`：稳定性信息
  - `chi_error`, `upsilon_error`：归一化误差
  - `energy_consumption`, `energy_efficiency`：能量信息

### 4. 配置文件

新增 `config/path_following/gym_auv_compatible.yaml`：
- 完整的 gym_auv 兼容配置
- 包含所有奖励权重和组件配置

## 使用方式

### 方式 1：使用配置预设
```python
from gym_ocean.envs import AUVEnv
env = AUVEnv.from_preset('path_following/gym_auv_compatible')
```

### 方式 2：直接配置
```python
from gym_ocean.envs import AUVEnv

env = AUVEnv(
    task='path_following',
    thrust_mode='auto',  # 2D 动作空间
    rewards=['tracking', 'obstacle_avoidance', 'roll_stability', 'control_usage'],
    reward_configs={
        'tracking': {
            'use_cross_track_error': False,
            'use_normalized_errors': True
        },
        'obstacle_avoidance': {
            'mode': 'sensor'
        }
    }
)
```

## 删除的文件

- `gym_ocean/envs/auv_env_v2.py`：功能已合并到 AUVEnv

## 架构优势

1. **组合优于继承**：通过配置切换行为，而不是创建新的子类
2. **组件复用**：奖励组件可独立使用和组合
3. **向后兼容**：默认行为不变（`thrust_mode='manual'`）
4. **灵活配置**：可以通过 YAML 配置或代码参数调整所有设置

## 新增奖励组件一览

| 组件名 | 用途 | gym_auv 对应 |
|--------|------|--------------|
| `tracking` | 路径跟踪 | ✅ 支持 gym_auv 模式 |
| `obstacle_avoidance` | 避障 | ✅ 支持 sensor 模式 |
| `roll_stability` | Roll 稳定性 | ✅ 新增 |
| `control_usage` | 控制量惩罚 | ✅ 新增 |
