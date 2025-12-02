# AUVEnv 单位转换错误修复报告

**日期**: 2025-12-02
**状态**: 已修复

## 问题描述

在将 Remus100 高保真 AUV 模型集成到 gym-ocean 环境后，PPO 训练完全失败，成功率为 0%，且约 67% 的随机种子会导致仿真数值爆炸。

### 症状

1. **数值不稳定**: 位置在 2-10 步内爆炸至 ±10,000m
2. **速度异常**: 第一步后速度从 0.5 m/s 跳变为 [-0.372, -0.037, -0.775] m/s（应为稳定的 ~0.49 m/s）
3. **PPO 学习失败**: 模型学会了"什么都不做"策略以避免惩罚
4. **奖励异常**: 评估奖励为 -3.27（应为 ~67）

### 根本原因

在 `gym_ocean/envs/auv_env.py` 的 `_initialize_vehicle()` 方法中，环境配置中的控制面角度限制以**度**为单位传递给了 `Remus100Config`，但后者期望的是**弧度**。

**错误的架构设计**:
```python
# gym_ocean/config.py (全局配置，使用度)
'max_rudder_angle': 30.0,   # 度
'max_elevator_angle': 15.0, # 度

# gym_ocean/vehicles/remus100/remus100_config.py (车辆配置，使用弧度)
max_rudder: float = 15.0 * math.pi / 180.0  # 弧度

# gym_ocean/envs/auv_env.py (错误地传递度数)
vehicle_config['max_rudder'] = self.config['max_rudder_angle']  # 30.0 被当作弧度!
```

**后果**:
- 舵角命令被放大约 60 倍（30° vs 0.52 rad）
- 产生了巨大的水动力力矩，导致动力学方程数值发散

## 解决方案

### 方案一（临时修复）: 添加单位转换
在传递参数时添加 `np.radians()` 转换。

### 方案二（彻底修复）: 移除重复配置 ✓

从 `config.py` 中移除所有车辆相关参数，让 `Remus100Config` 成为唯一的车辆配置来源：

**修改 1: `gym_ocean/config.py`**
```python
# 移除以下参数：
# 'max_thrust': 100.0,
# 'max_rudder_angle': 30.0,
# 'max_elevator_angle': 15.0,
# 'max_speed': 2.0,
# 'init_position', 'init_velocity', etc.

# 添加说明：
# NOTE: Vehicle-specific parameters are now defined in the vehicle config
# (e.g., Remus100Config). Do NOT add vehicle parameters here.
```

**修改 2: `gym_ocean/envs/auv_env.py`**
```python
def _initialize_vehicle(self) -> None:
    """Initialize vehicle (Remus100 AUV).

    Vehicle parameters are defined in Remus100Config, not in the global config,
    to avoid unit/naming conflicts.
    """
    # Only pass simulation step_size; all physical parameters come from Remus100Config
    vehicle_config = {
        'step_size': self.config.get('step_size', 0.1),
    }
    remus_config = Remus100Config.from_dict(vehicle_config)
    self.vehicle = Remus100(remus_config)
```

## 验证结果

### 修复前 vs 修复后对比

| 指标 | 修复前 | 修复后 |
|------|--------|--------|
| 稳定性 | 33% 种子稳定 | **100% 种子稳定** |
| 随机动作成功率 | ~0% | **100%** |
| PPO 最佳奖励 | -0.74 | **67.59** |
| PPO 成功率 | 0% | **100%** |
| 完成步数 | 2000（超时） | **952 步** |

### 配置架构改进

| 配置类型 | 修复前 | 修复后 |
|---------|--------|--------|
| 车辆物理参数 | 分散在 config.py 和 Remus100Config | **仅在 Remus100Config** |
| 仿真参数 | config.py | config.py（保持不变） |
| 传感器配置 | config.py | config.py（保持不变） |

## 修改的文件

1. `gym_ocean/config.py` - 移除车辆相关参数
2. `gym_ocean/envs/auv_env.py` - 简化 `_initialize_vehicle()`

## 经验教训

1. **单一职责原则**: 车辆配置应只在车辆模块中定义
2. **避免参数重复**: 重复的配置项会导致不一致和错误
3. **单位一致性**: 同一概念的参数在不同地方使用不同单位是灾难性的
4. **清晰的接口**: 模块接口应明确标注期望的单位和值域

## 相关文件

- `/home/wzh/gym-ocean/docs/remus100_integration.md` - Remus100 模型集成文档
- `/home/wzh/gym-ocean/baselines/train_simple_test_v2.py` - PPO 训练测试脚本
- `/home/wzh/gym-ocean/gym_ocean/vehicles/remus100/remus100_config.py` - Remus100 配置类（唯一的车辆配置来源）
