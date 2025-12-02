# 多尺度洋流环境系统重构设计文档

## 1. 概述

### 1.1 重构目标

将现有的简化洋流模型（SimpleCurrent 和 JONSWAPCurrent）重构为物理上更真实的**多尺度复合洋流系统**，支持课程学习和域随机化。

### 1.2 现有系统问题

| 问题类别 | 具体问题 | 影响 |
|---------|---------|------|
| **物理建模错误** | JONSWAP是波浪谱模型，被误用为洋流模型 | 物理意义不正确 |
| **缺少多尺度结构** | 只有单一洋流场，无大/中/小尺度分离 | 无法模拟真实海洋环境 |
| **缺少湍流** | 没有高频随机扰动 | 控制器鲁棒性测试不足 |
| **缺少潮汐** | 大尺度流无周期性变化 | 长时仿真不真实 |
| **课程学习支持不足** | 只有"全关"或"全开"，无渐进难度 | 无法构建有效的训练课程 |

### 1.3 真实海洋环境的多尺度结构

```
🌊 真实水下环境 = 大尺度背景流 + 中尺度涡旋 + 小尺度湍流

【层级 1】大尺度背景流 (Mean Current)
  - 例如：潮流、洋流（黑潮、湾流）
  - 变化慢（分钟到小时）
  - 强度：0.2-2 m/s
  - 影响：持续偏航，需要路径规划补偿

【层级 2】中尺度涡旋 (Eddy Current)
  - 例如：海洋涡（10-100 km），沿岸涡
  - 空间分布不均匀
  - 影响：局部路径偏移，导航误差累积

【层级 3】小尺度湍流 (Turbulence)
  - 例如：波浪破碎湍流、地形剪切湍流
  - 变化快（毫秒到秒级）
  - 随机性扰动
  - 影响：推进器负载抖动，控制器稳定性挑战
```

---

## 2. 系统架构设计

### 2.1 总体架构

```
gym_ocean/environment/ocean/
├── __init__.py                    # 导出主接口
├── ocean_environment.py           # 🔹 主入口：OceanEnvironment 复合类
├── components/
│   ├── __init__.py
│   ├── mean_current.py            # 🔹 大尺度背景流 + 潮汐
│   ├── eddy_field.py              # 🔹 中尺度涡旋场
│   └── turbulence.py              # 🔹 小尺度湍流 (Ornstein-Uhlenbeck)
├── configs/
│   ├── __init__.py
│   ├── ocean_config.py            # 🔹 配置数据类
│   └── presets.py                 # 🔹 预设难度配置 (calm/moderate/rough)
└── legacy/
    ├── __init__.py
    ├── simple_current.py          # 保留旧实现（向后兼容）
    └── jonswap_current.py         # 保留旧实现（向后兼容）
```

### 2.2 核心类关系

```python
OceanEnvironment (主接口)
├── mean_current: MeanCurrent          # 大尺度
├── eddy_field: EddyField              # 中尺度
├── turbulence: Turbulence             # 小尺度
├── config: OceanConfig                # 配置
└── rng: np.random.Generator           # 随机数生成器

# 统一接口
def get_velocity(position: np.ndarray, time: float) -> np.ndarray:
    """
    返回给定位置和时间的洋流速度 (NED坐标系)
    
    Args:
        position: [x, y, z] in NED (m), z为负值（向下为正）
        time: 当前仿真时间 (s)
        
    Returns:
        velocity: [u, v, w] in NED (m/s)
    """
    v_mean = self.mean_current.get_velocity(position, time)
    v_eddy = self.eddy_field.get_velocity(position, time)
    v_turb = self.turbulence.get_velocity(position, time)
    return v_mean + v_eddy + v_turb
```

---

## 3. 组件详细设计

### 3.1 大尺度背景流 (MeanCurrent)

#### 物理模型

```
V_mean(t, z) = [V_base + V_tidal(t)] × exp(-depth_decay_rate × |z|)

V_tidal(t) = A × cos(2π/T × t + φ)
```

#### 参数定义

```python
@dataclass
class MeanCurrentConfig:
    """大尺度背景流配置"""
    enabled: bool = True
    
    # 基础流参数
    strength: float = 0.3              # 基础流速 [m/s], 范围 [0.0 - 1.5]
    direction: float = 0.0             # 水平方向 [rad], 范围 [0 - 2π]
    vertical_angle: float = 0.0        # 垂直角度 [rad], 范围 [-π/6, π/6]
    
    # 潮汐参数
    tidal_enabled: bool = False        # 是否启用潮汐变化
    tidal_period: float = 44712.0      # 潮汐周期 [s], 默认12.42h (M2分潮)
    tidal_amplitude: float = 0.2       # 潮汐振幅 [m/s], 范围 [0 - 0.5]
    tidal_phase: float = 0.0           # 潮汐初相位 [rad]
    
    # 深度衰减
    depth_decay_rate: float = 0.01     # 深度衰减率 [1/m], 范围 [0 - 0.1]
                                       # 例如：0.01 表示每100m衰减到 e^(-1) ≈ 37%
```

#### 实现要点

- 使用 NED 坐标系（North-East-Down）
- 深度 z 为负值（z=-25 表示水下25米）
- 潮汐使用简单谐波模型（可扩展为多分潮叠加）
- 支持完全关闭（strength=0）用于课程学习初级阶段

---

### 3.2 中尺度涡旋场 (EddyField)

#### 物理模型：Rankine 涡

```
Rankine涡模型（分段解析解）:
  r < R:  V_θ = (Γ/2πR²) × r        (刚体旋转)
  r ≥ R:  V_θ = Γ/(2πr)             (势流)

其中：
  r = 距涡心距离
  R = 涡核半径
  Γ = 环量（涡强度）
  V_θ = 切向速度
```

#### 物理模型：Lamb-Oseen 涡（可选）

```
V_θ = (Γ/2πr) × [1 - exp(-r²/R²)]

特点：速度分布更平滑，有粘性衰减
```

#### 参数定义

```python
@dataclass
class EddyConfig:
    """单个涡旋配置"""
    center: np.ndarray                 # 涡心位置 [x, y] (m)
    strength: float                    # 涡强度 [m/s], 最大切向速度
    radius: float                      # 涡核半径 [m]
    rotation: int                      # 旋转方向: +1=逆时针, -1=顺时针
    depth_range: Tuple[float, float]   # 影响深度范围 [z_min, z_max] (m, 负值)

@dataclass
class EddyFieldConfig:
    """涡旋场配置"""
    enabled: bool = False
    model: str = "rankine"             # "rankine" | "lamb_oseen"
    
    # 涡旋生成参数
    count: int = 0                     # 涡旋数量, 范围 [0 - 10]
    strength_range: Tuple[float, float] = (0.15, 0.35)  # 强度范围 [m/s]
    radius_range: Tuple[float, float] = (150, 400)      # 半径范围 [m]
    
    # 固定涡旋（如果指定，则不随机生成）
    eddies: Optional[List[EddyConfig]] = None
    
    # 动态演化（可选，初期可不实现）
    dynamic: bool = False              # 涡旋是否移动/消散
    drift_speed: float = 0.05          # 漂移速度 [m/s]
```

#### 实现要点

- 支持多个涡旋叠加（线性叠加切向速度的矢量和）
- 涡旋在垂直方向可以有深度范围限制
- 位置随机生成时需要避免边界（至少距离边界一个半径）
- 初期实现静态涡旋，动态演化可后续扩展

---

### 3.3 小尺度湍流 (Turbulence)

#### 物理模型：Ornstein-Uhlenbeck 过程

```
OU过程（有时间相关性的随机过程）:
  dV = -θ(V - μ)dt + σ dW

离散化（Euler-Maruyama方法）:
  V[t+Δt] = V[t] + θ(μ - V[t])Δt + σ√Δt × N(0,1)

参数含义：
  θ = 1/τ (回复率，τ为相关时间)
  μ = 0 (均值，湍流平均为零)
  σ = 湍流强度
  dW = 维纳过程（白噪声）
```

#### 参数定义

```python
@dataclass
class TurbulenceConfig:
    """小尺度湍流配置"""
    enabled: bool = False
    
    intensity: float = 0.05            # 湍流强度 [m/s], 标准差, 范围 [0.0 - 0.3]
    time_scale: float = 2.0            # 相关时间 [s], 范围 [0.5 - 5.0]
                                       # 越小越接近白噪声，越大越平滑
    
    # 空间变化（可选，初期可不实现）
    spatial_correlation_length: float = 0.0  # [m], 0表示空间独立
    
    # 深度增强（可选）
    depth_enhancement: bool = False    # 近底增强（模拟地形剪切）
    seafloor_depth: float = -100.0     # 海底深度 [m]
    enhancement_height: float = 10.0   # 增强层高度 [m]
    enhancement_factor: float = 2.0    # 增强倍数
```

#### 实现要点

- 每个空间维度（u, v, w）独立运行一个 OU 过程
- 需要维护内部状态 `self.state: np.ndarray` (3,)
- 每次调用 `simulate_step(dt)` 更新状态
- 空间相关性和深度增强可作为后续扩展

---

## 4. 配置系统设计

### 4.1 主配置类

```python
@dataclass
class OceanConfig:
    """洋流环境完整配置"""
    # 子系统配置
    mean_current: MeanCurrentConfig = field(default_factory=MeanCurrentConfig)
    eddy_field: EddyFieldConfig = field(default_factory=EddyFieldConfig)
    turbulence: TurbulenceConfig = field(default_factory=TurbulenceConfig)
    
    # 全局参数
    seed: Optional[int] = None         # 随机种子（None表示随机）
    dt: float = 0.1                    # 时间步长 [s]
    bounds: Tuple[Tuple[float, float], Tuple[float, float]] = \
        ((0.0, 5000.0), (0.0, 5000.0)) # ((x_min, x_max), (y_min, y_max))
    
    # 域随机化（如果启用）
    domain_randomization: Optional[Dict[str, Dict]] = None
```

### 4.2 预设难度配置

```python
# presets.py

OCEAN_PRESETS = {
    "calm": OceanConfig(
        mean_current=MeanCurrentConfig(
            enabled=False,  # 完全关闭
            strength=0.0,
        ),
        eddy_field=EddyFieldConfig(enabled=False),
        turbulence=TurbulenceConfig(enabled=False),
    ),
    
    "moderate": OceanConfig(
        mean_current=MeanCurrentConfig(
            enabled=True,
            strength=0.3,               # 30% 巡航速度
            direction=None,             # 随机方向（reset时生成）
            tidal_enabled=False,
            depth_decay_rate=0.01,
        ),
        eddy_field=EddyFieldConfig(enabled=False),
        turbulence=TurbulenceConfig(
            enabled=True,
            intensity=0.05,             # 2.5% 巡航速度
            time_scale=2.0,
        ),
    ),
    
    "rough": OceanConfig(
        mean_current=MeanCurrentConfig(
            enabled=True,
            strength=0.6,               # 60% 巡航速度
            direction=None,             # 随机方向
            tidal_enabled=True,
            tidal_period=44712.0,       # M2 潮汐 (12.42h)
            tidal_amplitude=0.25,
            depth_decay_rate=0.02,
        ),
        eddy_field=EddyFieldConfig(
            enabled=True,
            count=3,
            strength_range=(0.15, 0.35),
            radius_range=(150, 400),
            model="rankine",
        ),
        turbulence=TurbulenceConfig(
            enabled=True,
            intensity=0.12,             # 6% 巡航速度
            time_scale=1.5,
        ),
    ),
}
```

### 4.3 域随机化配置

```python
DOMAIN_RANDOMIZATION_PRESETS = {
    "default": {
        # 格式: 'component.parameter': {'dist': 分布类型, 'range': 范围}
        'mean_current.strength': {
            'dist': 'uniform', 
            'range': (0.2, 0.8)
        },
        'mean_current.direction': {
            'dist': 'uniform', 
            'range': (0, 2 * np.pi)
        },
        'mean_current.vertical_angle': {
            'dist': 'uniform', 
            'range': (-0.1, 0.1)
        },
        'eddy_field.count': {
            'dist': 'randint', 
            'range': (1, 5)
        },
        'eddy_field.strength_range': {
            'dist': 'uniform_pair',  # 特殊：采样一个范围
            'range': ((0.1, 0.2), (0.3, 0.5))
        },
        'turbulence.intensity': {
            'dist': 'uniform', 
            'range': (0.03, 0.15)
        },
        'turbulence.time_scale': {
            'dist': 'uniform', 
            'range': (1.0, 3.0)
        },
    }
}
```

---

## 5. 课程学习集成

### 5.1 与现有 Scenario 系统集成

**当前系统结构**:
```
gym_ocean/envs/scenarios/training/
├── beginner.py      # 无洋流 (current_type: "none")
├── intermediate.py  # 无洋流 + 静态障碍物
└── expert.py        # JONSWAP洋流 + 障碍物
```

**重构后**:
```python
# beginner.py
BEGINNER_SCENARIO = {
    # ... 其他配置 ...
    "environment_config": {
        "ocean_preset": "calm",  # 或直接使用 OceanConfig 对象
    }
}

# intermediate.py
INTERMEDIATE_SCENARIO = {
    # ... 其他配置 ...
    "environment_config": {
        "ocean_preset": "moderate",
        # 可选：覆盖部分参数
        "ocean_overrides": {
            "mean_current": {"strength": 0.25},  # 自定义强度
        }
    }
}

# expert.py
EXPERT_SCENARIO = {
    # ... 其他配置 ...
    "environment_config": {
        "ocean_preset": "rough",
        # 可选：启用域随机化
        "domain_randomization": "default",  # 或自定义配置
    }
}
```

### 5.2 配置方式支持

#### 方式 A: 预设名称（推荐初学者）

```python
env = gym.make('gym_ocean/Ocean-PathFollowing-v0',
               ocean_preset='moderate')
```

#### 方式 B: 连续难度参数（自动课程学习）

```python
# 内部映射到预设或插值
env = gym.make('gym_ocean/Ocean-PathFollowing-v0',
               ocean_difficulty=0.5)  # 0.0=calm, 0.5=moderate, 1.0=rough
```

#### 方式 C: 细粒度配置（高级用户）

```python
from gym_ocean.environment.ocean import OceanConfig, MeanCurrentConfig

ocean_config = OceanConfig(
    mean_current=MeanCurrentConfig(
        enabled=True,
        strength=0.4,
        direction=np.pi/4,
        tidal_enabled=True,
    ),
    turbulence=TurbulenceConfig(
        enabled=True,
        intensity=0.08,
    ),
)

env = gym.make('gym_ocean/Ocean-PathFollowing-v0',
               ocean_config=ocean_config)
```

---

## 6. 接口设计

### 6.1 OceanEnvironment 主类

```python
class OceanEnvironment:
    """多尺度复合洋流环境"""
    
    def __init__(self, config: OceanConfig):
        """初始化洋流环境"""
        
    def reset(self, seed: Optional[int] = None) -> None:
        """重置环境（应用域随机化，重新生成涡旋等）"""
        
    def simulate_step(self, dt: float) -> None:
        """推进时间（更新湍流状态、潮汐等）"""
        
    def get_velocity(self, position: np.ndarray, time: float) -> np.ndarray:
        """
        获取指定位置和时间的洋流速度（NED坐标系）
        
        Args:
            position: [x, y, z] (m), z为负值
            time: 当前仿真时间 (s)
            
        Returns:
            [u, v, w] (m/s) in NED
        """
    
    def get_velocity_body(self, vehicle_state: np.ndarray) -> np.ndarray:
        """
        兼容旧接口：获取体坐标系下的洋流速度
        
        Args:
            vehicle_state: [x, y, z, phi, theta, psi, u, v, w, ...]
            
        Returns:
            [u_body, v_body, w_body] (m/s) in body frame
        """
```

### 6.2 向后兼容

保留 `SimpleCurrent` 和 `JONSWAPCurrent` 在 `legacy/` 目录下，但标记为 `Deprecated`：

```python
# legacy/__init__.py
import warnings

class SimpleCurrent:
    def __init__(self, *args, **kwargs):
        warnings.warn(
            "SimpleCurrent is deprecated. Use OceanEnvironment instead.",
            DeprecationWarning,
            stacklevel=2
        )
        # ... 原有实现 ...
```

---

## 7. 实现计划

### 阶段 1: 核心组件实现（优先级：高）

- [ ] `ocean_config.py`: 配置数据类
- [ ] `presets.py`: 预设难度配置
- [ ] `mean_current.py`: 大尺度背景流（含潮汐）
- [ ] `turbulence.py`: 小尺度湍流（OU过程）
- [ ] `ocean_environment.py`: 主接口类（暂不含涡旋）

**测试目标**:
- 验证 calm/moderate 预设可以正常工作
- 验证潮汐周期正确
- 验证 OU 湍流统计特性

### 阶段 2: 涡旋场实现（优先级：高）

- [ ] `eddy_field.py`: 中尺度涡旋场（Rankine涡）
- [ ] 多涡旋叠加逻辑
- [ ] 随机生成算法（避免重叠、边界约束）

**测试目标**:
- 验证 Rankine 涡速度场正确性
- 验证 rough 预设完整功能
- 可视化涡旋场

### 阶段 3: 高级功能（优先级：中）

- [ ] 域随机化实现
- [ ] 连续难度参数映射
- [ ] Lamb-Oseen 涡模型
- [ ] 深度增强湍流
- [ ] 空间相关湍流

### 阶段 4: 集成与优化（优先级：中）

- [ ] 与 Scenario 系统集成
- [ ] 更新 beginner/intermediate/expert 场景配置
- [ ] 性能优化（必要时）
- [ ] 完整测试套件
- [ ] 示例脚本和文档

### 阶段 5: 扩展功能（优先级：低，可选）

- [ ] 动态涡旋演化
- [ ] 多分潮叠加（M2, S2, K1等）
- [ ] 从真实数据导入（HYCOM/ROMS）
- [ ] 可视化工具增强

---

## 8. 物理参数参考表

### 8.1 系统参数

| 参数 | 数值 | 说明 |
|-----|------|------|
| AUV 型号 | REMUS 600 | 参考载具 |
| 巡航速度 | ~2.0 m/s | 典型工作速度 |
| 工作深度 | 0-600 m | 深度范围 |
| 仿真区域 | 2-5 km × 2-5 km | 水平范围 |
| 建议仿真时长 | 15-30 min | RL训练单episode |
| 建议 max_steps | 10,000-20,000 | dt=0.1s |

### 8.2 洋流参数范围

| 组件 | 参数 | 范围 | 物理意义 |
|-----|------|------|---------|
| **MeanCurrent** | strength | 0.0 - 1.5 m/s | <0.2无影响, 0.2-0.5轻微, 0.5-1.0显著, >1.0严重 |
| | direction | 0 - 2π rad | 任意方向 |
| | tidal_period | 6 - 24 h | M2分潮≈12.42h |
| | tidal_amplitude | 0 - 0.5 m/s | 潮汐变化幅度 |
| | depth_decay_rate | 0 - 0.1 /m | 0.01: 100m衰减到37% |
| **EddyField** | count | 0 - 10 | 涡旋数量 |
| | strength_range | 0.1 - 0.5 m/s | 涡旋最大切向速度 |
| | radius_range | 100 - 500 m | 适配2-5km区域 |
| **Turbulence** | intensity | 0.0 - 0.3 m/s | 标准差 |
| | time_scale | 0.5 - 5.0 s | OU过程相关时间 |

### 8.3 预设难度对比

| 参数 | calm | moderate | rough |
|-----|------|----------|-------|
| **洋流/AUV速度比** | 0% | 15% | 30% |
| MeanCurrent strength | 0.0 | 0.3 m/s | 0.6 m/s |
| Tidal enabled | ❌ | ❌ | ✅ (±0.25 m/s) |
| Eddy count | 0 | 0 | 3 |
| Turbulence intensity | 0 | 0.05 m/s | 0.12 m/s |
| **适用场景** | 调试/基础训练 | 初级鲁棒性训练 | 完整环境测试 |

---

## 9. 技术细节与注意事项

### 9.1 坐标系统

- **全局坐标**: NED (North-East-Down)
  - x: 北向 (m)
  - y: 东向 (m)
  - z: 向下为正，**水下为负值** (例如 z=-25 表示水下25米)

- **速度输出**: NED 坐标系
  - u: 北向速度 (m/s)
  - v: 东向速度 (m/s)
  - w: 垂直速度 (m/s, 向下为正)

### 9.2 时间系统

- 每个 `step()` 调用时需要调用 `ocean.simulate_step(dt)`
- 内部维护累积时间 `self.current_time`
- 潮汐、湍流等时间相关过程依赖此时间

### 9.3 随机数管理

- 使用 `np.random.Generator` (推荐 `np.random.default_rng(seed)`)
- `reset()` 时应用域随机化
- 湍流使用独立的 RNG 状态

### 9.4 性能考虑

- 涡旋场计算复杂度: O(N_eddies) 每次查询
- 对于 N_eddies ≤ 10，性能影响可忽略
- 如需优化，可考虑空间网格预计算（类似旧 JONSWAP）

### 9.5 边界处理

- 超出 `bounds` 的位置：返回边界处的洋流速度（外插）
- 涡旋生成时避免涡心过于靠近边界

---

## 10. 测试与验证

### 10.1 单元测试

```python
# test_mean_current.py
def test_tidal_period():
    """验证潮汐周期准确性"""
    
def test_depth_decay():
    """验证深度衰减公式"""

# test_turbulence.py
def test_ou_process_statistics():
    """验证OU过程的均值和方差"""
    
def test_time_correlation():
    """验证时间相关性符合time_scale"""

# test_eddy_field.py
def test_rankine_vortex_profile():
    """验证Rankine涡速度剖面"""
    
def test_multiple_eddies():
    """验证多涡旋叠加"""
```

### 10.2 集成测试

```python
# test_ocean_environment.py
def test_preset_calm():
    """验证calm预设（零流速）"""
    
def test_preset_rough():
    """验证rough预设（完整功能）"""
    
def test_domain_randomization():
    """验证域随机化采样正确"""
```

### 10.3 可视化验证

- 绘制洋流场矢量图
- 绘制涡旋速度剖面
- 绘制湍流时间序列
- 绘制潮汐周期变化

---

## 11. 文档与示例

### 11.1 需要更新的文档

- [ ] `OCEAN_ENVIRONMENT_USER_GUIDE.md`: 用户使用指南
- [ ] `CURRICULUM_LEARNING_GUIDE.md`: 课程学习配置指南
- [ ] `DOMAIN_RANDOMIZATION_GUIDE.md`: 域随机化详细说明

### 11.2 示例脚本

```python
# examples/ocean_environment_demo.py
"""演示新洋流系统的各种配置方式"""

# examples/curriculum_learning_demo.py
"""演示如何在训练中使用课程学习"""

# examples/visualize_ocean_field.py
"""可视化洋流场（含涡旋）"""
```

---

## 12. 迁移指南

### 12.1 从旧系统迁移

**旧代码 (SimpleCurrent)**:
```python
current = SimpleCurrent(...)
current.simulate_step(dt)
v_current = current.get_velocity_body(vehicle_state)
```

**新代码**:
```python
from gym_ocean.environment.ocean import OceanEnvironment
from gym_ocean.environment.ocean.configs import OCEAN_PRESETS

ocean = OceanEnvironment(OCEAN_PRESETS["moderate"])
ocean.simulate_step(dt)
v_current = ocean.get_velocity(position, time)
# 或使用兼容接口
v_current = ocean.get_velocity_body(vehicle_state)
```

### 12.2 Scenario 配置迁移

**旧配置**:
```python
"current_type": "jonswap"
```

**新配置**:
```python
"ocean_preset": "rough"
# 或
"ocean_config": OceanConfig(...)
```

---

## 13. 参考文献与资源

1. **海洋涡旋模型**:
   - Rankine Vortex: Classical fluid mechanics
   - Lamb-Oseen Vortex: J. Fluid Mech. (1932)

2. **湍流建模**:
   - Ornstein-Uhlenbeck Process: Stochastic Processes
   - Kolmogorov -5/3 Law: Turbulence theory

3. **潮汐理论**:
   - M2 Tidal Constituent: Ocean tidal analysis
   - Harmonic Analysis: Admiralty methods

4. **AUV 仿真参考**:
   - REMUS 600 Specifications
   - Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion Control*

---

## 附录 A: 完整配置示例

```python
# 示例：自定义复杂海洋环境
from gym_ocean.environment.ocean import (
    OceanEnvironment, OceanConfig,
    MeanCurrentConfig, EddyFieldConfig, TurbulenceConfig, EddyConfig
)

custom_config = OceanConfig(
    mean_current=MeanCurrentConfig(
        enabled=True,
        strength=0.5,
        direction=np.pi/3,  # 60度方向
        tidal_enabled=True,
        tidal_period=44712.0,
        tidal_amplitude=0.3,
        depth_decay_rate=0.015,
    ),
    eddy_field=EddyFieldConfig(
        enabled=True,
        model="rankine",
        eddies=[
            EddyConfig(
                center=np.array([1000, 1500]),
                strength=0.3,
                radius=250,
                rotation=1,  # 逆时针
                depth_range=(-100, 0),
            ),
            EddyConfig(
                center=np.array([3000, 2000]),
                strength=0.25,
                radius=300,
                rotation=-1,  # 顺时针
                depth_range=(-150, -20),
            ),
        ]
    ),
    turbulence=TurbulenceConfig(
        enabled=True,
        intensity=0.10,
        time_scale=1.8,
    ),
    seed=42,
    dt=0.1,
    bounds=((0, 5000), (0, 5000)),
)

ocean = OceanEnvironment(custom_config)
```

---

**文档版本**: v1.0  
**最后更新**: 2025-11-26  
**作者**: Claude + User  
**状态**: 设计阶段 - 待实现

