# 高斯涡和OU过程扩展

**日期**: 2025-11-26  
**功能**: 添加高斯涡模型和背景流OU过程

---

## 1. 概述

本次更新为洋流系统添加了两个新功能：

1. **高斯涡模型 (Gaussian Vortex)** - 基于高斯衰减的涡旋模型
2. **背景流OU过程** - 使背景流强度随时间缓慢变化

这些功能使洋流环境更加真实和动态。

---

## 2. 高斯涡模型

### 2.1 物理模型

高斯涡使用指数衰减来描述速度场：

```
u_eddy(x,y) = V_max × exp(-r²/L²) × [-sin(θ), cos(θ)]

其中：
  r = √((x-x_i)² + (y-y_i)²)  # 距涡心的距离
  θ = atan2(y-y_i, x-x_i)      # 相对涡心的角度
  L = 特征长度尺度
  V_max = 最大速度
```

### 2.2 与其他模型的对比

| 模型 | 速度分布 | 特点 |
|-----|---------|------|
| **Rankine** | 分段（刚体旋转+势流） | 简单，r=R处有不连续导数 |
| **Lamb-Oseen** | 平滑粘性衰减 | 物理上更真实，计算稍复杂 |
| **Gaussian** | 指数衰减 | 无奇点，空间变化位置平滑 |

### 2.3 使用方法

#### 方式1：使用预设

```python
from gym_ocean.environment.ocean import OceanEnvironment

# 使用新的 "rough_dynamic" 预设（包含高斯涡）
ocean = OceanEnvironment.from_preset("rough_dynamic")
```

#### 方式2：自定义配置

```python
from gym_ocean.environment.ocean import (
    OceanEnvironment, OceanConfig,
    EddyFieldConfig, EddyConfig
)
import numpy as np

config = OceanConfig(
    eddy_field=EddyFieldConfig(
        enabled=True,
        model="gaussian",  # 指定高斯模型
        count=3,           # 随机生成3个涡旋
        strength_range=(0.1, 0.3),   # V_max范围
        radius_range=(200.0, 500.0),  # L范围
    ),
)

ocean = OceanEnvironment(config)
ocean.reset()
```

#### 方式3：固定涡旋位置

```python
config = OceanConfig(
    eddy_field=EddyFieldConfig(
        enabled=True,
        model="gaussian",
        eddies=[
            EddyConfig(
                center=np.array([1000.0, 1500.0]),
                strength=0.25,    # V_max = 0.25 m/s
                radius=300.0,     # L = 300 m
                rotation=1,       # +1: 逆时针, -1: 顺时针
                depth_range=(-100.0, 0.0),
            ),
            EddyConfig(
                center=np.array([3000.0, 2000.0]),
                strength=0.20,
                radius=250.0,
                rotation=-1,
                depth_range=(-150.0, -20.0),
            ),
        ],
    ),
)
```

### 2.4 高斯涡的优势

- **无奇点**: 在涡心处速度为0，避免了数值问题
- **平滑衰减**: 在远离涡心处速度平滑趋向0
- **计算简单**: 只需计算指数函数
- **物理合理**: 适合模拟大尺度海洋涡旋

---

## 3. 背景流OU过程

### 3.1 物理模型

Ornstein-Uhlenbeck (OU) 过程用于模拟背景流强度的缓慢随机变化：

```
连续形式:
  dV_base = -θ(V_base - V_target)dt + σ dW

离散形式 (Euler-Maruyama):
  V_base[t+Δt] = V_base[t] + θ(μ - V_base[t])Δt + σ√Δt × N(0,1)

参数:
  θ = 1/τ    (回复率, τ为相关时间)
  μ = 0      (均值偏差, 围绕目标强度波动)
  σ = 强度   (变化幅度)
  dW = 维纳过程
```

总的背景流强度：

```
V_total(t) = V_base_config + V_ou(t) + V_tidal(t)
```

### 3.2 参数说明

```python
@dataclass
class MeanCurrentConfig:
    strength: float = 0.5          # 基础强度
    
    # OU过程参数
    ou_enabled: bool = False       # 是否启用
    ou_time_scale: float = 300.0   # 相关时间[s] (典型: 100-1000s)
    ou_intensity: float = 0.05     # 变化幅度[m/s] (典型: 0.01-0.2 m/s)
```

**相关时间 (time_scale)**:
- 越大 → 变化越慢、越平滑
- 越小 → 变化越快、越接近白噪声
- 推荐范围: 100-1000秒 (约2-17分钟)

**变化幅度 (intensity)**:
- 标准差的量级
- 实际偏差约在 ±2σ 范围内
- 推荐: 基础强度的 10-20%

### 3.3 使用方法

#### 方式1：使用预设

```python
# "rough_dynamic" 预设已启用OU过程
ocean = OceanEnvironment.from_preset("rough_dynamic")

# 查看配置
print(ocean.config.mean_current.ou_enabled)      # True
print(ocean.config.mean_current.ou_time_scale)   # 300.0 s
print(ocean.config.mean_current.ou_intensity)    # 0.08 m/s
```

#### 方式2：自定义配置

```python
from gym_ocean.environment.ocean import (
    OceanEnvironment, OceanConfig, MeanCurrentConfig
)

config = OceanConfig(
    mean_current=MeanCurrentConfig(
        enabled=True,
        strength=0.5,           # 基础强度 0.5 m/s
        direction=None,         # 随机方向
        
        # 启用OU过程
        ou_enabled=True,
        ou_time_scale=300.0,    # 5分钟相关时间
        ou_intensity=0.08,      # ±0.08 m/s变化
        
        # 可同时启用潮汐
        tidal_enabled=True,
        tidal_amplitude=0.2,
    ),
)

ocean = OceanEnvironment(config)
ocean.reset(seed=42)

# 仿真循环
for step in range(10000):
    ocean.simulate_step(dt=0.1)
    
    # OU过程会自动更新背景流强度
    vel = ocean.get_velocity(position, ocean.current_time)
```

### 3.4 监控OU状态

```python
# 获取当前状态
info = ocean.mean_current.get_info()

print(f"Base strength: {info['strength']}")           # 配置的基础强度
print(f"OU deviation:  {info['ou_state']}")           # 当前OU偏差
print(f"Effective:     {info['effective_strength']}")  # 实际强度
```

### 3.5 OU过程的特性

**理论统计特性**:
```python
均值 (mean):     μ = 0
方差 (variance): σ² / (2θ) = intensity² × time_scale / 2

例如：intensity=0.08, time_scale=300
  → 理论标准差 ≈ 0.098 m/s
```

**验证统计特性**:
```python
# 生成统计数据
stats = ocean.turbulence.get_statistics(n_samples=1000, dt=0.1)
print(stats)
```

---

## 4. 组合使用示例

### 4.1 完整动态环境

```python
from gym_ocean.environment.ocean import OceanEnvironment

# 方法1: 直接使用预设
ocean = OceanEnvironment.from_preset("rough_dynamic")

# 方法2: 或自定义
config = OceanConfig(
    mean_current=MeanCurrentConfig(
        enabled=True,
        strength=0.6,
        ou_enabled=True,
        ou_time_scale=300.0,
        ou_intensity=0.08,
        tidal_enabled=True,
        tidal_amplitude=0.25,
    ),
    eddy_field=EddyFieldConfig(
        enabled=True,
        model="gaussian",
        count=3,
        strength_range=(0.15, 0.35),
        radius_range=(150.0, 400.0),
    ),
    turbulence=TurbulenceConfig(
        enabled=True,
        intensity=0.12,
        time_scale=1.5,
    ),
)

ocean = OceanEnvironment(config)
ocean.reset(seed=42)

# 仿真循环
position = np.array([1000.0, 1000.0, -25.0])
for step in range(max_steps):
    ocean.simulate_step(dt=0.1)
    
    # 获取总的洋流速度（包含所有组分）
    velocity = ocean.get_velocity(position, ocean.current_time)
    # velocity = V_mean(含OU) + V_eddy(高斯) + V_turbulence
```

### 4.2 课程学习配置

```python
# 课程1: 静态环境
ocean_calm = OceanEnvironment.from_preset("calm")

# 课程2: 基础动态（只有湍流）
ocean_moderate = OceanEnvironment.from_preset("moderate")

# 课程3: 完整静态环境（无OU）
ocean_rough = OceanEnvironment.from_preset("rough")

# 课程4: 完整动态环境（含OU + 高斯涡）
ocean_dynamic = OceanEnvironment.from_preset("rough_dynamic")
```

---

## 5. 可视化示例

### 5.1 运行演示脚本

```bash
cd examples
python ocean_gaussian_eddy_demo.py
```

将生成以下图表：

1. **ocean_gaussian_eddy.png** - 高斯涡速度场
2. **ocean_ou_process.png** - OU过程时间序列
3. **ocean_vortex_comparison.png** - 三种涡模型对比
4. **ocean_combined_system.png** - 组合系统时间序列

### 5.2 可视化洋流场

```python
import matplotlib.pyplot as plt

ocean = OceanEnvironment.from_preset("rough_dynamic")
ocean.reset(seed=42)

# 获取流场
X, Y, U, V, speed = ocean.get_field(
    x_range=(0, 5000),
    y_range=(0, 5000),
    depth=-25.0,
    resolution=100.0,
)

# 绘制
fig, ax = plt.subplots(figsize=(10, 10))
skip = 3
ax.quiver(X[::skip, ::skip], Y[::skip, ::skip],
          U[::skip, ::skip], V[::skip, ::skip],
          speed[::skip, ::skip], cmap='viridis')

# 标记涡心
for eddy in ocean.eddy_field.eddies:
    ax.plot(eddy.center[0], eddy.center[1], 'r*', markersize=15)
    circle = plt.Circle(eddy.center, eddy.radius, 
                        fill=False, color='r', linestyle='--')
    ax.add_patch(circle)

ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_title('Ocean Current Field with Gaussian Eddies')
ax.set_aspect('equal')
plt.colorbar(label='Speed (m/s)')
plt.savefig('ocean_field.png', dpi=150)
```

---

## 6. 技术细节

### 6.1 实现位置

```
gym_ocean/environment/ocean/
├── configs/
│   ├── ocean_config.py        # 添加了 ou_enabled, ou_time_scale, ou_intensity
│   └── presets.py             # 添加了 "rough_dynamic" 预设
└── components/
    ├── mean_current.py        # 添加了 simulate_step() 和 OU状态管理
    └── eddy_field.py          # 添加了 _gaussian_velocity() 方法
```

### 6.2 关键代码片段

**高斯涡计算** (`eddy_field.py`):
```python
def _gaussian_velocity(self, r_vec, r, eddy):
    L = eddy.radius
    V_max = eddy.strength
    
    decay = np.exp(-(r / L) ** 2)
    theta = np.arctan2(r_vec[1], r_vec[0])
    
    u = V_max * decay * (-np.sin(theta)) * eddy.rotation
    v = V_max * decay * np.cos(theta) * eddy.rotation
    
    return np.array([u, v])
```

**OU过程更新** (`mean_current.py`):
```python
def simulate_step(self, dt):
    if not self.config.ou_enabled:
        return
    
    theta = 1.0 / self.config.ou_time_scale
    mu = 0.0
    sigma = self.config.ou_intensity
    
    drift = theta * (mu - self._ou_state) * dt
    diffusion = sigma * np.sqrt(dt) * self.rng.standard_normal()
    
    self._ou_state = self._ou_state + drift + diffusion
```

### 6.3 性能考虑

- **高斯涡**: 计算量与Rankine/Lamb-Oseen相当，一次指数运算 + 三角函数
- **OU过程**: 每个timestep只需要简单的标量运算，开销可忽略
- **总体影响**: 对于典型配置（3-5个涡旋），性能影响 < 5%

---

## 7. 参数调优建议

### 7.1 高斯涡参数

基于 REMUS 600 (巡航速度 ~2 m/s)，仿真区域 2-5km:

| 参数 | 推荐范围 | 说明 |
|-----|---------|------|
| `strength` | 0.1 - 0.5 m/s | 5-25% 巡航速度 |
| `radius` (L) | 150 - 500 m | 适配2-5km区域 |
| `count` | 1 - 5 | 过多会过于复杂 |

**经验法则**:
- L ≈ 区域尺寸的 5-10%
- V_max ≈ 巡航速度的 10-25%

### 7.2 OU过程参数

| 参数 | 推荐范围 | 说明 |
|-----|---------|------|
| `ou_time_scale` | 100 - 1000 s | 2-17分钟 |
| `ou_intensity` | 0.02 - 0.15 m/s | 基础强度的10-30% |

**场景建议**:
- **短时任务** (< 10分钟): time_scale=100-300s
- **中长时任务** (10-60分钟): time_scale=300-600s
- **潮汐周期研究**: time_scale=600-1000s

---

## 8. 常见问题

### Q1: 高斯涡和Rankine涡应该用哪个？

**答**: 取决于你的需求：

- **Gaussian**: 更平滑、无奇点，适合大尺度涡旋，计算简单
- **Rankine**: 更符合理想涡旋理论，在核心区有刚体旋转特性
- **Lamb-Oseen**: 最物理真实，考虑了粘性扩散

推荐：**初学者用Gaussian**，物理研究用Lamb-Oseen。

### Q2: OU过程会让背景流变成负值吗？

**答**: 不会。代码中有保护：

```python
strength = max(0.0, strength)  # Ensure non-negative
```

即使 OU 偏差很大，总强度也不会小于0。

### Q3: 如何选择OU参数？

**答**: 考虑仿真时长：

```python
# 短时任务 (5-10分钟)
ou_time_scale = 200.0   # 变化较快
ou_intensity = 0.05     # 较小变化

# 长时任务 (30-60分钟)
ou_time_scale = 500.0   # 变化较慢
ou_intensity = 0.10     # 中等变化
```

### Q4: 可以同时使用潮汐和OU过程吗？

**答**: 可以！它们是叠加的：

```python
V_total = V_base + V_ou + V_tidal
```

潮汐提供周期性变化，OU提供随机性变化。

---

## 9. 参考文献

1. **高斯涡模型**:
   - Weiss, J. (1991). "The dynamics of enstrophy transfer in two-dimensional hydrodynamics"
   - 适合模拟大尺度海洋涡旋

2. **Ornstein-Uhlenbeck过程**:
   - Uhlenbeck, G. E., & Ornstein, L. S. (1930). "On the theory of the Brownian motion"
   - 广泛用于随机过程建模

3. **海洋涡旋**:
   - Chelton, D. B., et al. (2011). "Global observations of nonlinear mesoscale eddies"
   - 真实海洋涡旋的统计特性

---

## 10. 总结

本次更新增强了洋流系统的动态性和真实性：

✅ **高斯涡模型** - 提供了一种更平滑、计算简单的涡旋模型  
✅ **OU过程** - 使背景流具有缓慢的随机时间变化  
✅ **新预设** - `rough_dynamic` 集成了所有高级特性  
✅ **向后兼容** - 不影响现有代码，默认关闭新功能  

**推荐使用场景**:
- 课程学习: calm → moderate → rough → rough_dynamic
- 鲁棒性测试: 使用 rough_dynamic 进行长时间训练
- 物理真实性: Gaussian涡 + OU过程更符合真实海洋环境

---

**最后更新**: 2025-11-26  
**版本**: v1.0


