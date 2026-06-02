---
title: 载具模块
version: 2.0.0
created: 2025-12-17
updated: 2026-04-20
author: Gym-Ocean Team
status: published
---

# 载具模块

`gym_ocean/vehicles/` 负责管理当前系统中的所有载具模型，包括：

- 统一的载具工厂与注册表
- 标准化的 12 维状态表示
- 各载具的动力学、执行器与能耗模型
- 环境侧动作空间构建所依赖的 `action_spec`

当前系统中共有 4 个 vehicle：

- `ntnu`
- `remus100`
- `tt_auv`
- `bluerov2`

它们并不只是“参数不同的同一个 AUV”，而是面向不同研究目标的 4 类模型：

- `NTNU`：轻量、训练友好、适合快速迭代
- `Remus100`：高保真、物理建模更完整
- `TTAUV`：兼容 TT_OA 动力学体系
- `BlueROV2 Heavy`：全驱动悬停型 vehicle，适合 `hover`

## 1. 模块结构

```text
gym_ocean/vehicles/
├── __init__.py                 # 工厂函数、注册表、公共导出
├── vehicle.py                  # Vehicle 抽象接口
├── integrators.py              # Euler / RK4 / RK45 积分器
├── ntnu/
│   ├── ntnu.py
│   ├── ntnu_config.py
│   ├── ntnu_dynamics.py
│   └── ntnu_actuators.py
├── remus100/
│   ├── remus100.py
│   ├── remus100_config.py
│   ├── remus100_dynamics.py
│   └── remus100_actuators.py
├── tt_auv/
│   ├── tt_auv.py
│   ├── tt_auv_config.py
│   ├── tt_auv_dynamics.py
│   └── tt_auv_actuators.py
└── bluerov2/
    ├── bluerov2.py
    ├── bluerov2_config.py
    ├── bluerov2_dynamics.py
    └── bluerov2_actuators.py
```

## 2. 统一接口

### 2.1 工厂入口

环境不会直接硬编码具体载具类，而是通过工厂函数创建：

```python
from gym_ocean.vehicles import create_vehicle

vehicle = create_vehicle("ntnu")
vehicle = create_vehicle("remus100", step_size=0.05)
vehicle = create_vehicle("bluerov2")
```

注册表定义在 `gym_ocean/vehicles/__init__.py`：

```python
VEHICLE_REGISTRY = {
    "ntnu": (NTNU, NTNUConfig),
    "remus100": (Remus100, Remus100Config),
    "tt_auv": (TTAUV, TTAUVConfig),
    "bluerov2": (BlueROV2Heavy, BlueROV2HeavyConfig),
}
```

### 2.2 标准状态表示

所有载具对外都使用同一套 12 维状态向量：

```python
state = [x, y, z, φ, θ, ψ, u, v, w, p, q, r]
```

其中：

- `[x, y, z]`：NED 世界系位置
- `[φ, θ, ψ]`：欧拉角姿态（roll, pitch, yaw）
- `[u, v, w]`：体轴系线速度
- `[p, q, r]`：体轴系角速度

约定分块为：

- `eta = state[0:6]`
- `nu = state[6:12]`

### 2.3 基类约定

`Vehicle` 抽象接口定义在 [vehicle.py](/Users/wangzihao/Projects/gym_ocean/gym_ocean/vehicles/vehicle.py)。

核心要求包括：

- `reset(state)`：重置到给定 12 维状态
- `step(action, dt, external_forces)`：推进一步动力学
- `position`：返回 NED 世界系位置
- `velocity`：返回 NED 世界系 3D 绝对速度
- `attitude`：返回 `[roll, pitch, yaw]`
- `angular_velocity`：返回体轴系角速度
- `get_transform_matrix()`：返回体到世界的旋转矩阵
- `validate_action(action)`：裁剪到物理允许范围
- `action_spec`：向环境声明动作空间结构

需要注意：

- `Remus100`、`TTAUV`、`BlueROV2Heavy` 显式继承 `Vehicle`
- `NTNU` 保留了较早的 legacy 实现风格，但对外仍遵循同一套工厂接口和属性语义

### 2.4 action_spec 与环境动作空间

环境侧并不假设动作空间永远是 3 维，而是依据 vehicle 自身声明动态构建：

```python
{
    "dim": 3,
    "low": np.array([...]),
    "high": np.array([...]),
    "channels": [...],
    "auto_channels": [...],
}
```

这决定了：

- `manual` 模式下 agent 直接输出完整动作
- `auto` 模式下，只对 `auto_channels` 声明的通道启用自动控制

因此鱼雷型 AUV 与全驱动悬停型 vehicle 可以共存于同一环境框架中。

## 3. 当前 4 个载具总览

| 载具 | 类型 | 典型动作空间 | 长度 | 质量 | 数值积分 | 推荐任务 |
|---|---|---|---:|---:|---|---|
| `ntnu` | 轻量鱼雷型 AUV | 3D `[thrust, rudder, elevator]` | 1.08 m | 18 kg | RK45 | `path_following`, `trajectory_tracking`, 快速 RL 实验 |
| `remus100` | 高保真鱼雷型 AUV | 3D `[thrust, rudder, elevator]` | 1.6 m | 约 31.9 kg | RK45 | 高保真控制、物理分析、对照实验 |
| `tt_auv` | TT_OA 风格鱼雷型 AUV | 3D `[thrust, rudder, elevator]` | 2.38 m | 167 kg | RK4 | TT_OA 兼容实验、替代动力学比较 |
| `bluerov2` | 全驱动悬停型 vehicle | 8D `thruster_1 ... thruster_8` | 0.457 m | 13 kg | RK4 | `hover`, station keeping, inspection-style 任务 |

## 4. 速度语义

这是当前 vehicle 系统里最需要明确的一点。

### 4.1 对外统一语义

无论底层实现如何不同，环境和上层代码应依赖以下统一约定：

- `vehicle.velocity`
  - NED 世界系 3D 绝对速度 `[vx, vy, vz]`
- `vehicle.relative_velocity`
  - 体轴系相对水流 3D 线速度 `[u_r, v_r, w_r]`
- `vehicle.angular_velocity`
  - 体轴系角速度 `[p, q, r]`

### 4.2 不同 vehicle 的状态变量差异

虽然对外属性语义统一，但内部 `state[6:12]` 并不完全一样：

| 载具 | `state[6:9]` 内部含义 | 备注 |
|---|---|---|
| `NTNU` | 相对水流线速度 `ν_r` | 需要与海流 `ν_c` 合成后才能恢复绝对速度 |
| `Remus100` | 绝对线速度 `ν` | 相对速度通过 `ν - ν_c` 计算 |
| `TTAUV` | 绝对线速度 `ν` | 相对速度通过 `ν - ν_c` 计算 |
| `BlueROV2Heavy` | 绝对线速度 `ν` | 相对速度通过 `ν - ν_c` 计算 |

这意味着：

- `NTNU` 最接近“直接在相对速度空间建模”的实现
- `Remus100`/`TTAUV`/`BlueROV2Heavy` 更接近“绝对速度为状态、相对速度用于流体力计算”的实现

写新环境或奖励函数时，应优先使用统一属性，而不是直接猜测 `state[6:9]` 的物理意义。

## 5. 共用积分器

积分器定义在 [integrators.py](/Users/wangzihao/Projects/gym_ocean/gym_ocean/vehicles/integrators.py)。

当前提供：

- `EulerIntegrator`
- `RK4Integrator`
- `RK45Integrator`

系统内实际使用：

- `NTNU`：`RK45Integrator`
- `Remus100`：`RK45Integrator`
- `TTAUV`：`RK4Integrator`
- `BlueROV2Heavy`：`RK4Integrator`

经验上可以理解为：

- `RK45`：更适合高保真、非线性更强的鱼雷型模型
- `RK4`：更适合控制结构清晰、强调训练速度的模型

## 6. 各 vehicle 详解

### 6.1 NTNU

#### 来源与定位

`NTNU` 来源于 `gym_auv` 的 AUV3D 思路，是当前系统里最偏“训练友好”的鱼雷型 AUV。

设计目标不是最大化物理细节，而是：

- 保留足够可信的 6-DOF 行为
- 降低建模复杂度
- 提供稳定、快速的 RL 训练对象

#### 主要物理参数

来自 [ntnu_config.py](/Users/wangzihao/Projects/gym_ocean/gym_ocean/vehicles/ntnu/ntnu_config.py)：

- 质量：`18.0 kg`
- 长度：`1.08 m`
- 直径：`0.15 m`
- 最大推力：`14 N`
- 最大速度：`2.0 m/s`
- 最大舵角：`30°`
- 轻微正浮力：`B = W + 1N`

#### 动力学特点

- 6-DOF 非线性动力学
- 使用 Lamb 因子近似附加质量
- 包含线性与非线性阻尼
- 包含 body lift 和舵面升力
- 以相对水流速度 `ν_r` 作为状态变量

#### 执行器与动作空间

动作空间固定为：

```python
[thrust, rudder, elevator]
```

范围为：

- `thrust ∈ [0, 1]`
- `rudder ∈ [-1, 1]`
- `elevator ∈ [-1, 1]`

且：

- `auto_channels = [0]`
- 环境在 `auto` 模式下可自动代管 surge 推力

#### 优点

- 训练速度快
- 结构稳定
- 与项目最早期的环境和控制器兼容最好

#### 局限

- 相比 `Remus100` 物理保真度较低
- 仍然是欠驱动巡航型 AUV，不适合悬停任务

#### 推荐使用场景

- `path_following`
- `trajectory_tracking`
- 课程学习起步实验
- 算法快速迭代与回归测试

### 6.2 Remus100

#### 来源与定位

`Remus100` 基于 Fossen Handbook 中的 Remus 100 建模路线，是当前系统中最“高保真”的鱼雷型 AUV。

如果你需要：

- 更标准的海洋车辆动力学形式
- 更清晰的推进器/舵面物理意义
- 更适合作为论文或工程对照基线的 vehicle

优先考虑 `Remus100`。

#### 主要物理参数

来自 [remus100_config.py](/Users/wangzihao/Projects/gym_ocean/gym_ocean/vehicles/remus100/remus100_config.py)：

- 长度：`1.6 m`
- 直径：`0.19 m`
- 质量：约 `31.9 kg`
- 最大转速：`1525 rpm`
- 最大速度：约 `2.5 m/s`
- 中性浮力近似：`B ≈ W`

#### 动力学特点

- 基于 Fossen 6-DOF 动力学
- 几何上采用椭球近似
- 通过 Lamb 理论计算附加质量
- 推进器采用 Wageningen B-series 螺旋桨系数
- 控制面包括 rudder 和 stern plane
- `state[6:9]` 为体轴系绝对速度 `ν`

#### 执行器与动作空间

同样是 3 通道鱼雷型输入：

```python
[thrust, rudder, elevator]
```

但其物理解释更接近真实 AUV：

- `thrust` 最终映射为 propeller rpm
- `rudder` 映射为尾舵偏角
- `elevator` 映射为升降舵偏角

#### 优点

- 物理解释更完整
- 更适合做控制器行为分析
- 与经典文献对应明确

#### 局限

- 仿真成本高于 `NTNU`
- 对数值稳定和参数敏感性更高
- 仍然不是 hover 专用 vehicle

#### 推荐使用场景

- 高保真 path following / depth control
- 控制器物理行为验证
- 与文献模型对照
- 研究级评估

### 6.3 TTAUV

#### 来源与定位

`TTAUV` 来自 TT_OA 项目的动力学参数与控制思路，是一个兼容性导向的鱼雷型 AUV。

它在项目中的价值不是“替代 Remus100”，而是：

- 保留 TT_OA 动力学风格
- 便于迁移/比较 TT_OA 控制器
- 为系统提供第三种鱼雷型建模选择

#### 主要物理参数

来自 [tt_auv_config.py](/Users/wangzihao/Projects/gym_ocean/gym_ocean/vehicles/tt_auv/tt_auv_config.py)：

- 长度：`2.38 m`
- 质量：`167 kg`
- 最大推力：`500 N`
- 舵角上限：`25°`

#### 动力学特点

- 基于 TT_OA 参数集
- 采用 `RK4` 积分
- roll 被约束为 0
- 更接近“纵向 + 航向”为主的鱼雷型平台

这是一个很关键的特征：

- 它名义上仍是 6-DOF 状态
- 但实现上会显式保持 `roll = 0`
- 因此它比 `NTNU/Remus100` 更偏向特定任务假设下的 vehicle

#### 执行器与动作空间

仍为：

```python
[thrust, rudder, elevator]
```

和其他鱼雷型 AUV 保持一致，便于直接复用环境动作空间和部分 baseline。

#### 优点

- 与 TT_OA 体系兼容
- 推力能力强
- 适合做跨项目动力学对照

#### 局限

- roll 被固定，通用性不如 `NTNU/Remus100`
- 主要价值在兼容性，不在标准海洋动力学保真

#### 推荐使用场景

- TT_OA 控制器迁移
- 替代动力学对照实验
- 特定巡航/避障任务

### 6.4 BlueROV2 Heavy

#### 来源与定位

`BlueROV2 Heavy` 是当前系统里唯一的全驱动悬停型 vehicle。

它参考了开源 Gazebo 资产中的 BlueROV2 Heavy 布局，并转换为当前系统使用的 vehicle 接口。其核心目标是补上鱼雷型 AUV 无法胜任的这类任务：

- 定点保持
- 近距离检查
- station keeping
- `hover`

#### 主要物理参数

来自 [bluerov2_config.py](/Users/wangzihao/Projects/gym_ocean/gym_ocean/vehicles/bluerov2/bluerov2_config.py)：

- 长度：`0.457 m`
- 宽度：`0.575 m`
- 高度：`0.254 m`
- 质量：`13 kg`
- 8 个推进器
- 最大单推进器推力：`20 N`
- 浮力系数：`1.01`

#### 动力学特点

- 8 推进器布局自动生成 `6x8` 推力分配矩阵
- 刚体动力学 + 对角线阻尼
- 重心/浮心偏置产生恢复力矩
- 相比 `Remus100`，这是一个更简化、更偏 RL 训练友好的悬停型模型

换句话说，它不是为了逼真重建 BlueROV2 每一个流体细节，而是为了给任务环境提供：

- 正确的控制结构
- 合理的 6 自由度机动能力
- 足够稳定的训练对象

#### 执行器与动作空间

动作空间为 8 维：

```python
[thruster_1, thruster_2, ..., thruster_8]
```

范围统一为：

- 每个通道 `∈ [-1, 1]`

与鱼雷型 AUV 最大的区别在于：

- `auto_channels = []`
- 当前没有 surge-only 的自动推力假设
- `auto` 模式下不会像鱼雷型 AUV 那样自动代管第 0 通道

#### 优点

- 当前系统中唯一真正适合 `hover` 的 vehicle
- 具备完整 6-DOF 机动能力
- 与环境的动态 `action_spec` 机制天然匹配

#### 局限

- 动力学是“训练导向的简化模型”，不是高保真 ROV 工程仿真
- 现有 baseline/controller 体系大多仍围绕 3 通道鱼雷型 AUV 设计
- 若要把它作为主力 vehicle，需要继续补专用 controller 和预设配置

#### 推荐使用场景

- `hover`
- 定点保持
- inspection-style 任务
- 全驱动控制分配实验

## 7. 如何选择 vehicle

### 7.1 如果你关心训练速度

优先选：

- `ntnu`

原因：

- 模型更轻
- 控制结构简单
- 与现有大量环境和测试最兼容

### 7.2 如果你关心物理保真度

优先选：

- `remus100`

原因：

- Fossen 建模路线明确
- 推进器与舵面的物理解释最好
- 更适合作为高保真基线

### 7.3 如果你需要 TT_OA 兼容

优先选：

- `tt_auv`

### 7.4 如果你做悬停任务

优先选：

- `bluerov2`

不要继续把 `NTNU`、`Remus100`、`TTAUV` 当作 `hover` 主车使用，它们本质上都是巡航型欠驱动鱼雷 AUV。

## 8. 配置方式

通过 `Config.vehicle_type` 选择载具：

```yaml
vehicle_type: ntnu
```

也可以在代码中指定：

```python
from gym_ocean.config import Config
from gym_ocean.envs import HoverEnv

config = Config(task="hover", vehicle_type="bluerov2", thrust_mode="manual")
env = HoverEnv(env_config=config)
```

当前常见组合建议：

| 任务 | 推荐 vehicle |
|---|---|
| `path_following` | `ntnu` 或 `remus100` |
| `trajectory_tracking` | `ntnu` 或 `remus100` |
| `terrain_following` | `ntnu` / `remus100` / `tt_auv` |
| `depth_tracking` | `remus100` 或 `ntnu` |
| `hover` | `bluerov2` |

## 9. 与环境层的关系

`BaseAUVEnv` 与 vehicle 的耦合点主要有 3 个：

### 9.1 动作空间

环境读取 `vehicle.action_spec` 来构造 `action_space`。

这也是为什么：

- 鱼雷型 AUV 可以是 3 维动作
- `BlueROV2 Heavy` 可以是 8 维动作
- 上层环境代码不需要为每个 vehicle 单独重写 action space

### 9.2 碰撞半径

环境使用：

```python
vehicle.config.safety_radius
```

来初始化碰撞检测器。

### 9.3 观测与奖励

环境与奖励函数主要消费这些统一属性：

- `vehicle.position`
- `vehicle.velocity`
- `vehicle.relative_velocity`
- `vehicle.attitude`
- `vehicle.angular_velocity`
- `vehicle.power_consumption`
- `vehicle.total_energy_consumed`

因此编写新 vehicle 时，最重要的不是“继承结构是否优雅”，而是这些对外语义必须稳定。

## 10. 扩展新 vehicle 的约束

如果后续新增 vehicle，建议最少满足以下要求：

1. 使用同一套 12 维状态向量
2. 保证 `velocity` / `relative_velocity` / `attitude` / `angular_velocity` 语义与现有约定一致
3. 提供 `action_spec`
4. 支持 `validate_action`
5. 提供 `power_consumption` 与 `total_energy_consumed`
6. 在 `gym_ocean/vehicles/__init__.py` 中注册到工厂
7. 补充 `tests/unit/vehicles/` 与环境接入测试

## 11. 小结

当前 vehicle 系统不是单一建模路线的“参数表集合”，而是一个统一接口下的多模型集合：

- `NTNU` 解决“训练友好”
- `Remus100` 解决“高保真”
- `TTAUV` 解决“TT_OA 兼容”
- `BlueROV2 Heavy` 解决“悬停型全驱动任务”

理解这四者的差异，比记住它们的参数更重要。实际选型时，优先根据任务控制结构来选 vehicle，而不是只看质量、长度或是否“更高级”。
