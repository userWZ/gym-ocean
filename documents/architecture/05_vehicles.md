---
title: 载具模块
version: 1.1.0
created: 2025-12-17
updated: 2026-03-04
status: published
---

# 载具模块

`vehicles/` 模块提供 AUV 动力学模型实现。

## 模块结构

```
vehicles/
├── vehicle.py       # Vehicle 抽象基类
├── integrators.py   # 数值积分器
├── ntnu/            # NTNU AUV 模型
├── remus100/        # Remus100 模型
└── tt_auv/          # TT-AUV 模型
```

---

## Vehicle（抽象基类）

定义所有载具模型的通用接口。

### 状态表示

```python
# 12D 状态向量
state = [x, y, z, φ, θ, ψ, u, v, w, p, q, r]

# 分解
eta = state[0:6]   # 位置 + 姿态（世界坐标系）
nu = state[6:12]   # 线速度 + 角速度（体坐标系）
```

### 接口方法

```python
class Vehicle(ABC):
    def reset(self, state=None) -> np.ndarray:
        """重置载具状态"""
        
    def step(self, action, dt, external_forces=None) -> np.ndarray:
        """单步更新"""
        
    @property
    def position(self) -> np.ndarray:  # [x, y, z]
    @property
    def velocity(self) -> np.ndarray:  # [vx, vy, vz]
    @property
    def attitude(self) -> np.ndarray:  # [roll, pitch, yaw]
    @property
    def angular_velocity(self) -> np.ndarray:  # [p, q, r]
    
    def get_transform_matrix(self) -> np.ndarray:
        """获取体到世界坐标变换矩阵"""
        
    def validate_action(self, action) -> np.ndarray:
        """验证并裁剪动作"""
```

---

## NTNU AUV

来自 NTNU（挪威科技大学）的 AUV 模型，基于 Fossen 的海洋动力学理论。

```python
from gym_ocean.vehicles import NTNUAUV, NTNUAUVConfig

config = NTNUAUVConfig(
    mass=30.0,
    length=1.5,
    max_speed=2.0,
)
vehicle = NTNUAUV(config)
```

### 特点
- 完整的 6-DOF 动力学
- 考虑附加质量和阻力
- 支持外部力（洋流）

---

## Remus100

基于 WHOI Remus100 的动力学模型。

```python
from gym_ocean.vehicles import Remus100, Remus100Config

config = Remus100Config()
vehicle = Remus100(config)
```

### 参数

| 参数 | 值 | 说明 |
|------|-----|------|
| 长度 | 1.6 m | 载具长度 |
| 质量 | 31.9 kg | 干质量 |
| 最大速度 | 2.5 m/s | 巡航速度 |

---

## TT-AUV

TT-AUV（Torpedo-Type AUV）通用鱼雷型 AUV 模型。

```python
from gym_ocean.vehicles import TTAUV, TTAUVConfig

config = TTAUVConfig(
    length=2.0,
    diameter=0.25,
)
vehicle = TTAUV(config)
```

---

## 数值积分器

用于状态更新的数值积分方法。

```python
from gym_ocean.vehicles import RK45Integrator

integrator = RK45Integrator()
new_state = integrator.integrate(dynamics_fn, state, dt)
```

### 可用积分器

| 积分器 | 精度 | 速度 | 说明 |
|--------|------|------|------|
| `EulerIntegrator` | 一阶 | 最快 | 简单场景 |
| `RK4Integrator` | 四阶 | 中等 | **默认**，NTNU 使用此积分器 |
| `RK45Integrator` | 自适应 | 较慢 | 高精度场景 |

> NTNU AUV 从 RK45 切换为 RK4 固定步长积分，性能提升约 37%，对 RL 训练精度足够。

---

## 配置选项

载具通过 `vehicle_type` 在 Config 中选择：

```yaml
vehicle_type: ntnu    # 或 remus100, tt_auv
```

```python
from gym_ocean.config import Config

config = Config(vehicle_type='remus100')
```
