# 洋流系统快速参考

**最后更新**: 2025-11-26

---

## 🚀 快速开始

### 1. 使用预设

```python
from gym_ocean.environment.ocean import OceanEnvironment

# 静态环境（调试）
ocean = OceanEnvironment.from_preset("calm")

# 中等难度（基础训练）
ocean = OceanEnvironment.from_preset("moderate")

# 完整静态环境（高级训练）
ocean = OceanEnvironment.from_preset("rough")

# 完整动态环境（鲁棒性训练）
ocean = OceanEnvironment.from_preset("rough_dynamic")  # 新增！

# 使用
ocean.reset(seed=42)
for step in range(max_steps):
    ocean.simulate_step(dt=0.1)
    velocity = ocean.get_velocity(position, ocean.current_time)
```

### 2. 自定义配置

```python
from gym_ocean.environment.ocean import (
    OceanConfig, MeanCurrentConfig, 
    EddyFieldConfig, TurbulenceConfig
)

config = OceanConfig(
    mean_current=MeanCurrentConfig(
        enabled=True,
        strength=0.5,                # 基础强度
        ou_enabled=True,             # 启用OU过程
        ou_time_scale=300.0,         # 相关时间
        ou_intensity=0.08,           # 变化幅度
    ),
    eddy_field=EddyFieldConfig(
        enabled=True,
        model="gaussian",            # 高斯涡模型
        count=3,
    ),
    turbulence=TurbulenceConfig(
        enabled=True,
        intensity=0.12,
    ),
)

ocean = OceanEnvironment(config)
```

---

## 📊 预设对比

| 预设 | 背景流 | OU过程 | 涡旋 | 模型 | 湍流 | 适用场景 |
|-----|--------|--------|------|------|------|---------|
| **calm** | ❌ | ❌ | ❌ | - | ❌ | 调试/基础 |
| **moderate** | 0.3 m/s | ❌ | ❌ | - | 0.05 | 初级训练 |
| **rough** | 0.6 m/s | ❌ | 3个 | Rankine | 0.12 | 高级训练 |
| **rough_dynamic** | 0.6 m/s | ✅ | 3个 | Gaussian | 0.12 | 鲁棒性训练 |

---

## 🌀 涡旋模型对比

| 模型 | 速度分布 | 优点 | 缺点 | 使用场景 |
|-----|---------|------|------|---------|
| **Rankine** | 分段 | 简单、经典 | 导数不连续 | 理想涡旋 |
| **Lamb-Oseen** | 平滑粘性 | 物理真实 | 稍复杂 | 研究用 |
| **Gaussian** | 指数衰减 | 平滑、无奇点 | 非传统 | 大尺度涡旋 |

### 切换模型

```python
eddy_field=EddyFieldConfig(
    enabled=True,
    model="gaussian",  # 或 "rankine", "lamb_oseen"
    count=3,
)
```

---

## 🔄 OU过程配置

### 基本参数

```python
mean_current=MeanCurrentConfig(
    strength=0.5,              # 基础强度
    ou_enabled=True,           # 启用
    ou_time_scale=300.0,       # 相关时间[s]
    ou_intensity=0.08,         # 变化幅度[m/s]
)
```

### 参数选择指南

**相关时间 (time_scale)**:
- 短时任务 (5-10分钟): 100-200s
- 中时任务 (10-30分钟): 200-500s
- 长时任务 (>30分钟): 500-1000s

**变化幅度 (intensity)**:
- 弱变化: 基础强度的 10% (0.05 m/s)
- 中等变化: 基础强度的 15-20% (0.08-0.10 m/s)
- 强变化: 基础强度的 30% (0.15 m/s)

---

## 📝 常用代码片段

### 1. 创建固定位置的高斯涡

```python
from gym_ocean.environment.ocean import EddyConfig
import numpy as np

config = OceanConfig(
    eddy_field=EddyFieldConfig(
        enabled=True,
        model="gaussian",
        eddies=[
            EddyConfig(
                center=np.array([1000.0, 1500.0]),
                strength=0.25,
                radius=300.0,
                rotation=1,  # +1: 逆时针, -1: 顺时针
                depth_range=(-100.0, 0.0),
            ),
        ],
    ),
)
```

### 2. 监控OU过程状态

```python
info = ocean.mean_current.get_info()

print(f"基础强度: {info['strength']:.3f} m/s")
print(f"OU偏差:  {info['ou_state']:.3f} m/s")
print(f"有效强度: {info['effective_strength']:.3f} m/s")
```

### 3. 可视化洋流场

```python
X, Y, U, V, speed = ocean.get_field(
    x_range=(0, 5000),
    y_range=(0, 5000),
    depth=-25.0,
    resolution=100.0,
)

import matplotlib.pyplot as plt
plt.quiver(X, Y, U, V, speed)
plt.colorbar(label='Speed (m/s)')
plt.show()
```

### 4. 组合使用（完整示例）

```python
from gym_ocean.environment.ocean import OceanEnvironment
import numpy as np

# 创建环境
ocean = OceanEnvironment.from_preset("rough_dynamic")
ocean.reset(seed=42)

# 仿真循环
position = np.array([1000.0, 1000.0, -25.0])
velocities = []

for step in range(1000):
    # 更新洋流状态
    ocean.simulate_step(dt=0.1)
    
    # 获取当前位置的洋流速度
    vel = ocean.get_velocity(position, ocean.current_time)
    velocities.append(vel)
    
    # 获取状态信息
    if step % 100 == 0:
        info = ocean.get_info()
        print(f"Step {step}: mean={info['mean_current']}")

# 分析结果
velocities = np.array(velocities)
print(f"Mean velocity: {np.mean(velocities, axis=0)}")
print(f"Std velocity: {np.std(velocities, axis=0)}")
```

---

## ⚙️ 参数范围参考

### 基于 REMUS 600 (巡航速度 ~2.0 m/s)

| 参数 | 范围 | 推荐值 | 说明 |
|-----|------|-------|------|
| **背景流** | | | |
| strength | 0.0 - 1.5 m/s | 0.3 - 0.6 | 15-30% 巡航速度 |
| ou_time_scale | 100 - 1000 s | 300 | 5分钟相关 |
| ou_intensity | 0.02 - 0.2 m/s | 0.08 | 基础强度的15% |
| **涡旋** | | | |
| count | 0 - 10 | 3 | 避免过于复杂 |
| strength | 0.1 - 0.5 m/s | 0.15 - 0.35 | 5-25% 巡航速度 |
| radius | 100 - 500 m | 150 - 400 | 适配2-5km区域 |
| **湍流** | | | |
| intensity | 0.0 - 0.3 m/s | 0.05 - 0.12 | 2-6% 巡航速度 |
| time_scale | 0.5 - 5.0 s | 1.5 - 2.0 | OU相关时间 |

---

## 🐛 常见问题

### Q: 如何选择涡旋模型？

**A**: 
- 初学者/一般使用 → `gaussian` (平滑、无奇点)
- 物理研究 → `lamb_oseen` (真实粘性)
- 理论研究 → `rankine` (经典模型)

### Q: OU过程的时间尺度怎么选？

**A**: 根据仿真时长：
- 仿真时长的 1/10 到 1/5
- 例如：30分钟仿真 → 300-600s

### Q: 如何验证OU过程工作正常？

**A**:
```python
# 查看统计信息
info = ocean.mean_current.get_info()
print(f"OU state: {info['ou_state']}")

# 或运行时间序列查看变化
for _ in range(100):
    ocean.simulate_step(0.1)
    print(ocean.mean_current._ou_state)
```

### Q: 性能影响大吗？

**A**: 非常小，< 5% (对于3-5个涡旋)

### Q: 如何关闭某个功能？

**A**:
```python
# 关闭OU过程
mean_current=MeanCurrentConfig(
    ou_enabled=False,
)

# 关闭涡旋
eddy_field=EddyFieldConfig(
    enabled=False,
)

# 关闭湍流
turbulence=TurbulenceConfig(
    enabled=False,
)
```

---

## 📚 更多资源

- **详细文档**: `20251126_GAUSSIAN_EDDY_OU_PROCESS.md`
- **示例代码**: `examples/ocean_gaussian_eddy_demo.py`
- **测试代码**: `tests/test_gaussian_ou.py`
- **设计文档**: `20251125-OCEAN_ENVIRONMENT_REFACTORING.md`

---

## 🔗 API快速查询

```python
# 创建
ocean = OceanEnvironment.from_preset(name)
ocean = OceanEnvironment(config)
ocean = OceanEnvironment.from_difficulty(0.5)

# 使用
ocean.reset(seed=42)
ocean.simulate_step(dt=0.1)
velocity = ocean.get_velocity(position, time)
velocity_body = ocean.get_velocity_body(vehicle_state)

# 查询
info = ocean.get_info()
field = ocean.get_field(x_range, y_range, depth)

# 组件访问
ocean.mean_current
ocean.eddy_field
ocean.turbulence
```

---

**最后更新**: 2025-11-26  
**版本**: v1.0

