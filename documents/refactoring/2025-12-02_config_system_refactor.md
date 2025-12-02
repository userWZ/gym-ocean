# 配置系统重构报告

**日期**: 2025-12-02
**状态**: 已完成

## 重构目标

将分散的 Python 配置改为集中的 YAML 配置系统，遵循单一职责原则。

## 变更内容

### 1. 新增 `gym_ocean/config/` 目录

```
gym_ocean/config/
├── __init__.py           # 配置加载工具
├── defaults.yaml         # 默认仿真参数
├── curriculum/           # 课程学习预设
│   ├── level_1.yaml      # 基础直线路径
│   ├── level_2.yaml      # 曲线路径 + 能耗
│   ├── level_3.yaml      # 添加障碍物
│   ├── level_4.yaml      # 添加海流
│   └── level_5.yaml      # 完整复杂度
├── benchmarks/           # 基准测试
│   ├── path_accuracy.yaml
│   ├── hover_stability.yaml
│   ├── energy_efficiency.yaml
│   └── obstacle_avoidance.yaml
└── safe_rl/              # 安全RL配置
    ├── constrained_navigation.yaml
    ├── hover_with_constraints.yaml
    └── energy_constrained.yaml
```

### 2. 删除 `gym_ocean/config.py`

旧的单文件配置已删除，同时移除了容易导致错误的车辆参数：
- `max_thrust`
- `max_rudder_angle`
- `max_elevator_angle`
- `max_speed`
- `init_position`, `init_velocity`, etc.

### 3. 简化 `gym_ocean/presets/__init__.py`

从 329 行硬编码配置简化为 ~100 行的包装器，直接调用 `config` 模块。

## 使用方式

```python
from gym_ocean.config import load_config, list_configs, get_default_config

config = get_default_config()               # 默认配置
config = load_config('curriculum/level_1')  # 加载预设
print(list_configs())                       # 列出所有预设

# 从预设创建环境
from gym_ocean import create_env_from_config
env = create_env_from_config('curriculum/level_3')
```

## 配置职责划分

| 配置类型 | 位置 | 说明 |
|---------|------|------|
| 仿真参数 | `config/defaults.yaml` | step_size, max_steps 等 |
| 传感器配置 | `config/defaults.yaml` | sonar 参数 |
| 导航参数 | `config/defaults.yaml` | lookahead, cruise_speed 等 |
| 任务预设 | `config/curriculum/*.yaml` | 课程学习配置 |
| 基准测试 | `config/benchmarks/*.yaml` | 性能测试配置 |
| 安全RL | `config/safe_rl/*.yaml` | 约束配置 |
| **车辆参数** | `Remus100Config` | 质量、尺寸、执行器限制 |

## 优点

1. **单一数据源**: 每个参数只在一个地方定义
2. **易于修改**: YAML 比 Python dict 更易读写
3. **版本控制友好**: YAML 差异更清晰
4. **扩展性**: 添加新预设只需创建新 YAML 文件
5. **避免单位错误**: 车辆参数集中在 `Remus100Config` 中，单位明确

## 注意事项

车辆参数已从全局配置中移除，现在只能通过 `Remus100Config` 设置：

```python
from gym_ocean.vehicles import Remus100Config
import numpy as np

# 自定义车辆配置
vehicle_config = Remus100Config(
    max_rudder=np.radians(45.0)  # 明确使用弧度
)
```
