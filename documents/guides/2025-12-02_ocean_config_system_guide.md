# gym_ocean 海流配置系统指南

生成时间：2025-12-02

---

## 两套海流配置系统

gym_ocean有两套海流配置系统，用于不同场景：

### 1. 简化版 (`core/world_config.py`)

**用途**: 快速世界配置，简单场景

**特点**:
- 简单的preset选择（calm, moderate, rough）
- 可选的固定海流向量（`current_velocity`）
- 适合快速原型开发

```python
from gym_ocean.core import OceanConfig

# 简化配置
ocean = OceanConfig(
    preset='moderate',
    current_velocity=[0.5, 0.3, 0.0]  # 固定3D海流向量
)
```

### 2. 完整版 (`environment/ocean/`)

**用途**: 真实的多尺度海流仿真

**特点**:
- ✅ **Mean Current**: 大尺度背景海流
  - `strength`: 海流强度（magnitude）[m/s]
  - `direction`: 水平方向 [rad]
  - `vertical_angle`: 垂直角度 [rad]
  - 潮汐变化（tidal）
  - OU过程时变（ou_enabled）
  - 深度衰减

- ✅ **Eddy Field**: 中尺度涡流场
  - Rankine/Lamb-Oseen涡模型
  - 动态涡流演化

- ✅ **Turbulence**: 小尺度湍流
  - OU过程随机扰动

```python
from gym_ocean.environment.ocean import OceanEnvironment, OceanConfig, MeanCurrentConfig

# 完整配置
ocean = OceanEnvironment(
    config=OceanConfig(
        mean_current=MeanCurrentConfig(
            enabled=True,
            strength=0.75,        # 海流强度（magnitude）
            direction=0.785,      # 45度
            vertical_angle=0.524, # 30度
            tidal_enabled=True,
            ou_enabled=True
        )
    )
)
```

---

## 场景配置中如何使用

### 方式1：使用简化版（快速配置）

```yaml
# curriculum/beginner.yaml
world:
  ocean:
    preset: calm  # 无海流
```

### 方式2：使用完整版（精细控制）

```yaml
# curriculum/expert.yaml
world:
  ocean:
    preset: rough  # 基础preset
    mean_current:  # 覆盖mean current参数
      strength: 0.75        # 海流强度（这就是magnitude！）
      direction: null       # null = 随机方向
      tidal_enabled: true   # 启用潮汐
      ou_enabled: true      # 启用OU过程
      ou_time_scale: 50.0
```

### 方式3：固定海流（测试用）

```yaml
# tests/test_path_current.yaml
world:
  ocean:
    preset: calm
    mean_current:
      enabled: true
      strength: 0.75        # 恒定流速
      direction: 0.785      # π/4 = 45°
      vertical_angle: 0.524 # π/6 = 30°
      tidal_enabled: false  # 无变化
      ou_enabled: false     # 无变化
```

---

## 参数对照表

### gym_auv → gym_ocean 完整版

| gym_auv | gym_ocean (完整版) | 说明 |
|---------|-------------------|------|
| `Vmin`, `Vmax` | `mean_current.strength` | 海流强度（magnitude） |
| `alpha_init` | `mean_current.direction` | 水平方向角 [rad] |
| `beta_init` | `mean_current.vertical_angle` | 垂直角 [rad] |
| `mu` | `mean_current.ou_time_scale` | OU过程相关时间 |
| 无 | `mean_current.tidal_enabled` | 潮汐变化（gym_ocean扩展） |
| 无 | `eddy_field` | 涡流场（gym_ocean扩展） |
| 无 | `turbulence` | 湍流（gym_ocean扩展） |

### 完整版 vs 简化版

| 特性 | 简化版 | 完整版 |
|------|-------|-------|
| **海流强度** | ❌ 不支持`magnitude` | ✅ `mean_current.strength` |
| **海流方向** | ❌ 仅通过向量 | ✅ `direction`和`vertical_angle` |
| **时变海流** | ⚠️ 有限支持 | ✅ 潮汐+OU过程 |
| **涡流场** | ❌ 不支持 | ✅ 完整涡流模型 |
| **湍流** | ❌ 不支持 | ✅ OU湍流模型 |
| **深度衰减** | ❌ 不支持 | ✅ `depth_decay_rate` |
| **配置复杂度** | 简单 | 复杂但强大 |

---

## MeanCurrentConfig详细参数

```python
@dataclass
class MeanCurrentConfig:
    # 基础海流
    enabled: bool = True
    strength: float = 0.3           # ⭐ 海流强度（magnitude）[m/s]
    direction: Optional[float] = None  # 水平方向 [rad], None=随机
    vertical_angle: float = 0.0     # 垂直角 [rad]
    
    # 潮汐变化
    tidal_enabled: bool = False
    tidal_period: float = 44712.0   # M2潮周期 ~12.42h
    tidal_amplitude: float = 0.2    # 潮汐幅度 [m/s]
    tidal_phase: float = 0.0        # 初始相位 [rad]
    
    # OU过程（缓慢时变）
    ou_enabled: bool = False
    ou_time_scale: float = 200.0    # OU相关时间 [s]
    ou_intensity: float = 0.1       # OU强度 [m/s]
    
    # 深度衰减
    depth_decay_rate: float = 0.01  # 深度衰减率 [1/m]
```

---

## Preset说明

### calm（平静）
- 无任何海流
- 适合：初学者训练，调试

```yaml
ocean:
  preset: calm
```

### moderate（中等）
- 平均海流：0.3 m/s
- 小湍流：0.05 m/s
- 无涡流
- 适合：基础鲁棒性训练

```yaml
ocean:
  preset: moderate
```

### rough（粗糙）
- 平均海流：0.6 m/s
- 潮汐变化：±0.25 m/s
- 涡流场：3个涡
- 湍流：0.12 m/s
- 适合：完整环境测试

```yaml
ocean:
  preset: rough
```

---

## 使用示例

### 示例1：gym_auv兼容配置

**gym_auv代码**:
```python
from gym_auv.objects.current3d import Current
current = Current(
    mu=0.2,
    Vmin=0.5,
    Vmax=1.0,
    Vc_init=0.75,
    alpha_init=np.pi/4,
    beta_init=np.pi/6,
    t_step=0.1
)
```

**gym_ocean配置**:
```yaml
world:
  ocean:
    preset: calm
    mean_current:
      enabled: true
      strength: 0.75          # (Vmin + Vmax) / 2
      direction: 0.785        # π/4
      vertical_angle: 0.524   # π/6
      ou_enabled: true
      ou_time_scale: 50.0     # 1/mu = 1/0.2 = 5 (需要校准)
      ou_intensity: 0.25      # (Vmax - Vmin) / 2
```

### 示例2：从Python代码创建

```python
from gym_ocean.environment.ocean import OceanEnvironment
from gym_ocean.environment.ocean.configs import OceanConfig, MeanCurrentConfig

# 创建自定义海流
ocean = OceanEnvironment(
    config=OceanConfig(
        mean_current=MeanCurrentConfig(
            strength=0.75,
            direction=None,  # 随机
            tidal_enabled=True,
            ou_enabled=True
        )
    )
)

# 在仿真中使用
ocean.reset()
for step in range(100):
    ocean.simulate_step(dt=0.1)
    velocity = ocean.get_velocity(position=[10, 20, -15])
```

### 示例3：Preset + 覆盖

```yaml
world:
  ocean:
    preset: moderate  # 基于moderate
    mean_current:
      strength: 0.8   # 覆盖：增强海流
    turbulence:
      intensity: 0.1  # 覆盖：增加湍流
```

---

## 总结

### ✅ 正确理解

- `MeanCurrentConfig.strength` = 海流强度 = magnitude ✅
- 场景配置支持完整的多尺度海流系统 ✅
- 可以通过`mean_current`嵌套配置精细控制 ✅

### ⚠️ 之前的误解

- ❌ 认为只有简化版的`OceanConfig`
- ❌ 不知道`strength`参数就是`magnitude`
- ❌ 试图使用不存在的`magnitude`参数

### 推荐使用方式

**训练场景**（渐进式）:
```yaml
# Beginner
ocean:
  preset: calm

# Intermediate  
ocean:
  preset: moderate

# Expert
ocean:
  preset: rough
  mean_current:
    strength: 0.75  # 自定义强度
```

**测试场景**（可重复）:
```yaml
ocean:
  preset: calm
  mean_current:
    enabled: true
    strength: 0.75
    direction: 0.785       # 固定方向
    tidal_enabled: false   # 无变化
    ou_enabled: false      # 无变化
```

---

**关键要点**: `strength`参数就是海流的magnitude！🌊

