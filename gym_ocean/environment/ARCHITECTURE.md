---
title: 地形与洋流构建架构
version: 1.2.0
created: 2026-03-03
updated: 2026-04-19
author: Gym-Ocean Team
status: published
---

# 地形与洋流构建架构

## 1. 总体架构

`gym_ocean/environment/` 负责构建 AUV 模拟所需的物理环境，包含三个核心要素：**地形 (Terrain)**、**洋流 (Current)**、**边界 (Bounds)**。

### 1.1 模块结构

```
environment/
├── __init__.py                 # 顶层导出
├── environs_generator.py       # 编排器：协调地形与洋流生成
├── terrain/                    # 地形模块
│   ├── terrain.py              # Terrain 核心模型（纯数据 + 查询）
│   ├── generator.py            # TerrainGenerator（Builder 模式，地质特征叠加）
│   ├── preset.py               # TerrainPreset（预设配方 + 工厂）
│   ├── gebco_manager.py        # GEBCO 真实海底数据加载
│   └── gebco_regions.py        # GEBCO 区域采样
└── current/                    # 洋流模块
    ├── current.py              # Current 核心模型（多尺度复合洋流）
    ├── generator.py            # EddyGenerator（涡旋约束生成）
    ├── preset.py               # CurrentPreset（预设配方 + 工厂）
    └── components/             # 洋流子组件
        ├── mean_current.py     # MeanCurrent（大尺度背景流 + 潮汐）
        ├── eddy_field.py       # EddyField（中尺度涡旋场）
        └── turbulence.py       # Turbulence（小尺度湍流，O-U 过程）
```

### 1.2 两模块对称设计

| 职责层 | terrain/ | current/ |
|--------|----------|----------|
| **核心模型** | `terrain.py` → `Terrain` | `current.py` → `Current` |
| **生成器** | `generator.py` → `TerrainGenerator` | `generator.py` → `EddyGenerator` |
| **预设 + 工厂** | `preset.py` → `TerrainPreset` | `preset.py` → `CurrentPreset` |

两个模块遵循相同的分层原则：

- **核心模型**：纯数据/计算类，不依赖配置系统，从外部接收 bounds
- **生成器**：独立的生成逻辑，只依赖组件级配置（不依赖核心模型）
- **预设 + 工厂**：预设配方定义 + `from_config()` 工厂方法，桥接全局配置与核心模型

### 1.3 依赖方向

```
environs_config.py (全局配置)
        │
        ▼
environs_generator.py (编排器)
     ┌──┴──┐
     ▼     ▼
TerrainPreset   CurrentPreset     ← preset.py (工厂层)
     │              │
     ▼              ▼
TerrainGenerator  EddyGenerator   ← generator.py (生成层)
     │              │
     ▼              ▼
  Terrain        Current          ← 核心模型层
```

依赖严格单向：`preset → generator → model`，无循环引用。

---

## 2. 配置层

### 2.1 EnvironsConfig

`gym_ocean/config/_core/environs_config.py` 定义了三个环境配置 dataclass：

```python
@dataclass
class BoundsConfig:
    x_min: float = -100.0    # 默认 X 范围 [-100, 100]
    x_max: float = 100.0
    y_min: float = -50.0     # 默认 Y 范围 [-50, 50]
    y_max: float = 50.0
    z_min: float = -50.0     # 海底 (NED)
    z_max: float = 0.0       # 海面
    surface_margin: float = 2.0
    seafloor_margin: float = 3.0

@dataclass
class CurrentConfig:               # 全局级洋流配置
    preset: str = 'calm'            # 预设名：calm / moderate / rough / ...
    current_velocity: Optional[List[float]] = None
    enable_waves: bool = False
    # ... 波浪、时变参数、pass-through 参数

@dataclass
class TerrainConfig:                # 全局级地形配置
    preset: str = 'flat'            # 预设名：flat / slope / seamount / canyon / ...
    base_depth: Optional[float] = None  # 基准深度（NED 负值），None 时从 bounds.z_min 推导
    # ... 斜坡参数、程序化生成参数、数据源参数

@dataclass
class EnvironsConfig:
    current: CurrentConfig          # 洋流配置
    terrain: TerrainConfig          # 地形配置
    bounds: BoundsConfig            # 世界边界
    seed: Optional[int] = None
```

**注意**：`CurrentConfig`（在 `environs_config.py`）是全局级简化配置，只持有 `preset` 名称和一些高级开关。详细的物理参数配置是 `current/current.py` 中的同名 `CurrentConfig`（dataclass，含 `MeanCurrentConfig`、`EddyFieldConfig`、`TurbulenceConfig`）。两者位于不同的包层级，通过 `preset` 字符串桥接。

### 2.2 预设组合

`ENVIRONS_PRESETS` 提供五种预配置组合：

| 名称 | 洋流 | 地形 |
|------|------|------|
| `calm_flat` | calm | flat |
| `calm_slope` | calm | slope |
| `moderate_flat` | moderate | flat |
| `moderate_slope` | moderate | slope |
| `rough_complex` | rough | complex |

---

## 3. 编排层：EnvironsGenerator

`environs_generator.py` 是生成流程的入口。`BaseAUVEnv` 在 `__init__` 中创建一次 `EnvironsGenerator` 实例，每次 `reset()` 调用其 `generate()` 方法。

### 3.1 生成流程

```python
class EnvironsGenerator:
    def generate(self, environs_config: EnvironsConfig) -> GeneratedWorld:
        bounds = environs_config.bounds

        # 1. 先生成地形（洋流依赖地形信息）
        terrain = TerrainPreset.from_config(environs_config.terrain, bounds)

        # 2. 生成洋流（涡旋只考虑边界和障碍物约束，不考虑 AUV 位置）
        current = CurrentPreset.from_config(
            environs_config.current, bounds, terrain,
        )

        return GeneratedWorld(terrain=terrain, current=current, bounds=bounds)
```

**关键设计决策**：
- 地形**先于**洋流生成，因为洋流涡旋的深度范围需要参考地形的最低海底高程
- 两个 Preset 的 `from_config()` 均为 `@classmethod`，无需实例化
- 涡旋生成**不考虑 AUV 位置** — 航路点生成阶段通过 `Current.is_safe_from_eddies()` 确保路径远离涡旋中心

### 3.2 GeneratedWorld

```python
@dataclass
class GeneratedWorld:
    terrain: Any      # Terrain 对象（或 None）
    current: Any      # Current 对象
    bounds: BoundsConfig
```

`BaseAUVEnv.reset()` 接收到 `GeneratedWorld` 后，将其成员赋值到 `self.terrain`、`self.current`、`self.bounds`。

---

## 4. 地形模块详解

### 4.1 Terrain（核心模型）

`terrain/terrain.py` 提供地形数据存储与查询能力。

**内部数据**：
- `terrain_data`: `np.ndarray` 形状 `(ny, nx)`，存储海底 z 坐标（NED 负值）
- `x_min`, `x_max`, `y_min`, `y_max`: 空间边界
- `resolution`: 网格分辨率

**坐标约定**：NED（North-East-Down）
- z = 0 为海面
- z < 0 为水下（如 z = -50 表示水深 50m）
- `terrain_data[i,j] = -50.0` 表示该网格点海底在 50m 深处

**核心查询方法**：

| 方法 | 功能 | 返回示例 |
|------|------|----------|
| `get_seafloor_z(x, y)` | 查询海底 z 坐标 | `-50.0` |
| `get_water_depth(x, y)` | 查询正值水深 | `50.0` |
| `get_clearance(x, y, z)` | 计算 AUV 与海底间距 | `25.0`（AUV z=-25, 海底 z=-50） |
| `is_above_seafloor(x, y, z, margin)` | 判断是否在安全高度 | `True/False` |
| `get_safe_depth_range(x, y)` | 获取安全 z 范围 | `(-2.0, -47.0)` |

**网格索引映射** (`_get_grid_indices`)：
- 行(row) 对应 Y 方向，列(col) 对应 X 方向
- 坐标通过归一化 + 缩放映射到索引
- 超出边界时 clamp 到最近的网格点

**生成类方法**：

| 方法 | 功能 |
|------|------|
| `generate_flat(x_bounds, y_bounds, seafloor_z, resolution)` | 平坦海底 |
| `generate_slope(x_bounds, y_bounds, shallow_z, deep_z, direction, resolution)` | 斜坡海底（支持 north/south/east/west） |

**文件加载类方法**：

| 方法 | 支持格式 | 特殊处理 |
|------|----------|----------|
| `from_file(filename)` | `.npy` | 自动检测正值深度并转 NED |
| `from_csv(filepath)` | CSV (x,y,depth) | `scipy.griddata` 插值到规则网格 |
| `from_netcdf(filepath)` | NetCDF (GEBCO/ETOPO) | 经纬度→局部米制坐标转换 |
| `from_geotiff(filepath)` | GeoTIFF | rasterio 加载 + nodata 处理 |
| `from_gebco(filepath)` | GEBCO 专用 | `from_netcdf` 的便捷封装 |

**特殊处理**：

- 加载 `.npy` 文件时根据均值正负自动判断坐标系
- CSV 加载使用 cubic 插值，NaN 用均值填充
- NetCDF 的经纬度通过余弦修正转换为局部米制坐标
- GeoTIFF 的 nodata 值替换为均值

### 4.2 TerrainGenerator（Builder 模式）

`terrain/generator.py` 提供链式调用接口叠加地质特征。

**初始化方式**：

```python
# 方式 1：从原始数据创建
gen = TerrainGenerator(terrain_data, x_bounds, y_bounds)

# 方式 2：从 Terrain 对象创建
gen = TerrainGenerator.from_terrain(terrain)

# 方式 3：从特征列表一步创建（替代旧 Terrain.generate_with_features）
terrain = TerrainGenerator.from_features(
    x_bounds=(-100, 100), y_bounds=(-100, 100), base_z=-50.0,
    features=[{'type': 'seamount', 'center': (50, 0), 'height': 20, 'radius': 30}]
)
```

**可叠加的地质特征**：

| 方法 | 效果 | z 方向 | 参数 |
|------|------|--------|------|
| `add_seamount(center, height, radius, shape)` | 海山（火山型） | + (抬升) | shape: gaussian / cone / plateau |
| `add_canyon(start, end, depth, width)` | 海底峡谷 | − (下沉) | 沿线段切割，两端锥度渐变 |
| `add_ridge(start, end, height, width)` | 海脊 | + (抬升) | 高斯横截面，两端锥度渐变 |
| `add_continental_shelf(position, transition_width, shallow_z, deep_z, direction)` | 大陆架过渡 | 替换 | Sigmoid 平滑过渡 |
| `add_noise(amplitude, smoothness)` | 随机噪声 | ± | 可选高斯平滑 |
| `add_fractal(scale, octaves, persistence)` | 分形噪声 | ± | 多层三角函数叠加 |
| `add_rocks(n_rocks, height_range, radius_range)` | 随机岩石群 | + (抬升) | 随机形状（gaussian/cone/plateau） |
| `add_rock_field(center, field_radius, n_rocks)` | 局部岩石群 | + (抬升) | 密度从中心向外递减 |

**特殊处理**：

- `add_seamount` 的三种形状：
  - `gaussian`：`h × exp(-d²/2σ²)`，σ = radius/3
  - `cone`：`h × (1 - d/r)`，线性递减
  - `plateau`：内 60% 平坦，外缘线性递减（模拟桌状山）
- `add_canyon` / `add_ridge`：沿线段计算最近点距离，两端 `sin(t×π)` 锥度
- `add_continental_shelf`：Sigmoid `1/(1+exp(-4/w × (x-p)))`，steepness = 4/transition_width
- `add_noise`：依赖 `scipy.ndimage.gaussian_filter`，不可用时退化为原始噪声
- `add_rocks`：内部复用 `add_seamount`，形状概率分布 50% gaussian, 30% cone, 20% plateau
- `add_rock_field`：位置采样用 `|Normal(0, r/2)|`（截断到 field_radius），实现中心密集、外围稀疏

**`build()` 返回新的 `Terrain` 对象**（不修改原始对象）。

### 4.3 TerrainPreset（预设 + 工厂）

`terrain/preset.py` 包含两部分功能：

#### 独立预设配方（静态方法）

| 预设 | 基底 | 叠加特征 |
|------|------|----------|
| `flat` | `generate_flat` | 无 |
| `abyssal_plain` | `generate_flat(-100)` | fractal(5,3,0.4) + noise(2,3) |
| `continental_slope` | `generate_flat(-20)` | shelf(w=40, -20→-100) + noise(3,2) |
| `seamount_chain` | `generate_flat(-80)` | 5 个海山（高 22-40m，径 30-50m）+ fractal + noise |
| `submarine_canyon` | `generate_slope(-40→-80)` | 3 条峡谷 + noise(3,2) |
| `mid_ocean_ridge` | `generate_flat(-100)` | ridge(h=35,w=60) + rift canyon + 4 transform faults + 3 seamounts + fractal + noise |
| `coastal_waters` | `generate_slope(-5→-40)` | noise(1.5,2) |
| `complex` | `generate_flat(-50)` | 2 seamount + canyon + ridge + fractal(8,4) + noise(2,1.5) |

#### 工厂方法 `from_config(config, bounds)`

从全局 `TerrainConfig` + `BoundsConfig` 创建 `Terrain` 实例。

**分发逻辑**：

```
config.data_source 不为 None?
    ├── 有 lon_bounds/lat_bounds → Terrain.from_gebco()
    └── 否则 → Terrain.from_file()

config.preset → PRESET_HANDLERS 字典查找 → 调用对应 _create_xxx 方法

config.rock_features 不为 None 且 preset != 'rocky'?
    └── 额外叠加岩石特征
```

**PRESET_HANDLERS 映射**：

| preset 字符串 | 内部方法 |
|--------------|----------|
| `flat` | `_create_flat` |
| `slope` | `_create_slope` |
| `seamount` | `_create_seamount` → `seamount_chain()` |
| `canyon` | `_create_canyon` → `submarine_canyon()` |
| `ridge` | `_create_ridge` → `mid_ocean_ridge()` |
| `coastal` | `_create_coastal` → `coastal_waters()` |
| `abyssal` | `_create_abyssal` → `abyssal_plain()` |
| `hills` / `complex` | `_create_complex` → `complex()` |
| `rocky` | `_create_rocky`（flat + rocks + noise） |
| `custom` | `_create_custom` → `TerrainGenerator.from_features()` |

**base_depth 的决定逻辑** (`_get_common_params`)：
- 如果 `config.base_depth is not None`，使用 config 值
- 否则使用 `bounds.z_min`（边界的最低 z 值）

**特殊情况**：
- `preset=None` → 返回 `None`（无地形）
- 未知 preset → 回退到 `_create_flat`
- `rocky` preset → 不再额外叠加 `rock_features`（避免双重叠加）
- `custom` preset 但 `features=None` → 回退到 flat

---

## 5. 洋流模块详解

### 5.1 Current（核心模型）

`current/current.py` 实现多尺度复合洋流模型。

**物理模型**：

```
V_total(x, t) = V_mean(x, t) + V_eddy(x, t) + V_turbulence(x, t)
```

三个尺度的组件：

| 组件 | 类 | 物理模型 | 主要参数 |
|------|-----|----------|----------|
| 大尺度均流 | `MeanCurrent` | V_base(t) × exp(-decay×\|z\|) + V_tidal | strength, direction, tidal_period/amplitude, depth_decay_rate |
| 中尺度涡旋 | `EddyField` | Rankine / Lamb-Oseen / Gaussian 涡旋 | count, strength_range, radius_range, model |
| 小尺度湍流 | `Turbulence` | Ornstein-Uhlenbeck: dV = -θ(V-μ)dt + σdW | intensity, time_scale |

**CurrentConfig（详细物理配置）**：

```python
@dataclass
class CurrentConfig:
    mean_current: MeanCurrentConfig     # 均流参数
    eddy_field: EddyFieldConfig         # 涡旋场参数
    turbulence: TurbulenceConfig        # 湍流参数
    domain_randomization: Optional[Dict] = None
```

**构造方式**：

```python
# 方式 1：直接配置
current = Current(config=CurrentConfig(...), x_bounds=(-250, 250), y_bounds=(-250, 250))

# 方式 2：预设名
current = Current(preset='moderate')

# 方式 3：类方法
current = Current.from_preset('rough', overrides={'mean_current': {'strength': 0.8}})

# 方式 4：难度插值
current = Current.from_difficulty(0.7)  # 0.0=calm, 0.5=moderate, 1.0=rough
```

**仿真循环**：

```python
current.reset(seed=42)
for step in range(max_steps):
    current.simulate_step(dt=0.1)          # 推进均流、湍流状态
    v_ned = current.get_velocity(position)  # 获取 NED 帧速度
    v_body = current(vehicle_state)         # __call__: 获取体坐标帧速度
```

**`__call__` 接口**：接收 12 维 vehicle_state `[x,y,z,φ,θ,ψ,u,v,w,p,q,r]`，通过旋转矩阵 `R_zyx` 将 NED 速度转换到体坐标帧，返回 `[u_c, v_c, w_c, 0, 0, 0]`。

**RNG 管理**：
- `Current.__init__` 创建 `np.random.default_rng(seed)` 并传递给三个子组件
- `reset(seed=...)` 可重新播种并重置所有组件状态

### 5.2 EddyGenerator（涡旋约束生成）

`current/generator.py` 负责在空间约束下生成合法的涡旋配置。

**`generate_constrained()` 流程**：

1. 如果 `EddyFieldConfig.eddies` 不为 None（用户指定固定涡旋），调用 `validate_fixed()` 校验后返回
2. 根据区域面积计算最大涡旋密度：`max_count = area × 0.0001`
3. 取 `min(config.count, max_count)` 作为目标数量
4. 对每个涡旋尝试最多 100 次随机放置，检查约束：
   - **障碍物安全距离**：涡旋中心距每个障碍物 ≥ 20m + radius
   - **涡旋间最小间距**：`2.5 × (r₁ + r₂)`
   - **边界 margin**：涡旋中心距边界 ≥ `max_radius × 1.5`
5. 放置失败则跳过该涡旋（不会无限重试）

**`validate_fixed()` 流程**：

- 对用户指定的固定涡旋，只校验障碍物安全距离
- 不合格的涡旋被静默过滤
- 深度范围会被统一重新设置为当前环境的计算值

**涡旋安全校验**：涡旋生成时不考虑 AUV 位置。航路点生成阶段由 `Current.is_safe_from_eddies()` 查询方法确保路径远离涡旋中心（由 `PathGenerator` 和 `generate_terrain_following_waypoints` 自动调用）。

**特殊情况**：
- `target_count = 0` → 返回空列表
- 所有涡旋都放置失败 → 返回空列表（不报错）
- `EddyFieldConfig.eddies` 优先级高于随机生成

### 5.3 CurrentPreset（预设 + 工厂）

`current/preset.py` 包含两部分功能：

#### 预定义配置 (CURRENT_PRESETS)

| 预设 | 均流 | 涡旋 | 湍流 |
|------|------|------|------|
| `calm` | 禁用 | 禁用 | 禁用 |
| `moderate` | 0.3 m/s，无潮汐 | 禁用 | 0.05 m/s, τ=2.0s |
| `rough` | 0.6 m/s，有潮汐(M2) | 3 个 Rankine, r=150-400m | 0.12 m/s, τ=1.5s |
| `rough_dynamic` | 同 rough + O-U 低频波动 | 3 个 Gaussian | 同 rough |
| `eddy_rich` | 0.4 m/s，无潮汐 | 6 个 Lamb-Oseen, r=80-200m | 0.08 m/s |
| `extreme_eddy` | 0.5 m/s，有潮汐 | 10 个动态 Lamb-Oseen, r=60-150m, drift=0.1 | 0.15 m/s |

#### 工具函数

- `get_preset(name, overrides)` — 获取预设的深拷贝，可选字段级覆盖
- `interpolate_difficulty(difficulty)` — 连续难度插值 [0.0 → 1.0]

**difficulty 插值细节**：

| difficulty | mean strength | turbulence intensity | eddy | tidal |
|-----------|---------------|---------------------|------|-------|
| 0.0 | 0.0 | 0.0 | 否 | 否 |
| 0.5 | 0.3 | 0.05 | 否 | 否 |
| 0.6 | 0.36 | 0.064 | 否 | 是 |
| 0.7 | 0.42 | 0.078 | 是(0个) | 是 |
| 1.0 | 0.6 | 0.12 | 是(3个) | 是 |

#### 工厂方法 `CurrentPreset.from_config()`

从全局 `CurrentConfig`（config 层级）+ 环境上下文创建 `Current` 实例。

**流程**：

```
1. config.preset → get_preset() 获取详细 CurrentConfig

2. 涡旋未启用?
   └── 直接构造 Current（无约束逻辑）

3. 涡旋已启用 → 计算深度范围:
   ├── 有地形 → eddy_depth = (min_seafloor_z + 5.0, z_max - 2.0)
   └── 无地形 → eddy_depth = (z_min + 5.0, z_max - 2.0)

4. EddyGenerator().generate_constrained() → 约束生成涡旋列表

5. 用约束后的涡旋替换原始 EddyFieldConfig:
   - enabled = bool(constrained_eddies)  # 生成失败则禁用
   - count = 0                           # 已有固定涡旋，不再随机生成
   - eddies = constrained_eddies

6. 构造 Current 实例
```

**涡旋深度范围的特殊处理**：
- 有地形时：下限 = `min_seafloor_z + 5.0`（海底以上 5m），上限 = `z_max - 2.0`（海面以下 2m）
- 无地形时：下限 = `bounds.z_min + 5.0`，上限 = `bounds.z_max - 2.0`
- 如果约束生成返回空列表，`enabled` 自动设为 `False`

---

## 6. 边界系统

### 6.1 BoundsConfig 的传播路径

```
用户配置 (YAML/dict/代码)
    │
    ▼
EnvironsConfig.bounds: BoundsConfig
    │
    ├──→ TerrainPreset.from_config(config, bounds)
    │       └── 用 bounds.x_bounds/y_bounds 确定地形空间范围
    │       └── 用 bounds.z_min 作为 base_depth 的回退值（当 config.base_depth 为 None 时）
    │
    ├──→ CurrentPreset.from_config(config, bounds, terrain, ...)
    │       └── 用 bounds.x_bounds/y_bounds 作为 Current 空间范围
    │       └── 用 bounds.z_min/z_max 计算涡旋深度范围
    │       └── 用 bounds 约束涡旋放置区域
    │
    └──→ BaseAUVEnv.bounds
            └── 用于障碍物生成、渲染、路径约束等
```

### 6.2 BoundsConfig 的属性

| 属性 | 说明 |
|------|------|
| `x_bounds` / `y_bounds` / `z_bounds` | 各轴范围元组 |
| `x_range` / `y_range` / `z_range` | 各轴跨度（浮点数） |
| `center` | 世界中心 `(cx, cy, cz)` |
| `operational_z_range` | AUV 安全 z 范围：`(z_min + seafloor_margin, z_max - surface_margin)` |

---

## 7. 在 BaseAUVEnv 中的生命周期

```python
class BaseAUVEnv(gym.Env):
    def __init__(self, env_config=None):
        # 解析配置
        self._environs_config = env_config.env  # EnvironsConfig
        # 创建生成器（复用）
        self._environs_generator = EnvironsGenerator()
        # 初始化属性
        self.terrain = None
        self.current = None
        self.bounds = None

    def reset(self, seed=None):
        # Gymnasium 标准种子管理
        reset_seed = self._resolve_reset_seed(seed)
        super().reset(seed=reset_seed)
        self._episode_seed = self._resolve_episode_seed(reset_seed)

        # 生成环境；地形和洋流使用从 episode seed 派生的局部随机源
        self._environs = self._environs_generator.generate(
            self._environs_config,
            terrain_rng=np.random.default_rng(self._get_component_seed("terrain")),
            current_seed=self._get_component_seed("current"),
        )
        self.terrain = self._environs.terrain
        self.current = self._environs.current
        self.bounds = self._environs.bounds

        # ...后续：初始化物理、生成障碍物、路径等

    def step(self, action):
        # 每步推进洋流状态
        current_velocity = self._simulate_current()
        # 将洋流速度传给车辆动力学
        self.vehicle.step(full_action, dt, current_velocity)

    def _simulate_current(self):
        if self.current is not None:
            self.current.simulate_step()      # 推进均流/湍流 O-U 状态
            return self.current(self.vehicle.state)  # 返回体坐标帧速度
        return np.zeros(6)
```

**每次 `reset()` 都会重新生成地形和洋流**。这意味着：
- 如果使用随机性预设（如 `complex`），每次 reset 的地形噪声不同
- 如果洋流含涡旋（如 `rough`），涡旋位置每次重新约束生成
- 显式 `reset(seed=...)` 确保重复性：同一 seed 产生相同的地形和洋流
- 配置中的 seed 只用于首次无参 `reset()` 初始化主随机流，后续无参 `reset()` 会继续推进随机流

---

## 8. 特殊情况与边界条件汇总

### 8.1 地形相关

| 场景 | 行为 |
|------|------|
| `TerrainConfig.preset = None` | `from_config()` 返回 `None`，无地形 |
| 未知 preset 字符串 | 回退到 `_create_flat` |
| `base_depth` 为 `None`（默认） | 用 `bounds.z_min` 替代 |
| `custom` preset 但 `features=None` | 回退到 flat |
| `rocky` preset | 不再叠加额外的 `rock_features`（避免双重） |
| 非 `rocky` preset 但有 `rock_features` | 在原地形基础上额外叠加岩石 |
| `from_file` 检测到正值深度 | 自动取反转为 NED |
| CSV 插值出现 NaN | 用全局均值填充 |
| NetCDF 经纬度转米 | 使用 `111000 × cos(lat_center)` 近似 |
| GeoTIFF 有 nodata 值 | 替换为非 nodata 区域均值 |
| `get_safe_depth_range` 空间不足 | 返回中点 `(mid, mid)` |
| `add_noise` 无 scipy | 退化为未平滑的原始噪声 |

### 8.2 洋流相关

| 场景 | 行为 |
|------|------|
| `CurrentConfig.preset = 'calm'` | 三个组件全部禁用，`get_velocity()` 返回零向量 |
| 涡旋未启用 | 跳过整个 EddyGenerator 流程 |
| 涡旋已启用但生成全部失败 | `enabled` 设为 `False`，`eddies` 为 `None` |
| 无地形（`terrain=None`） | 涡旋深度范围回退到 `bounds.z_min/z_max` |
| 涡旋区域过小无法放置 | `max_count = area × 0.0001`，可能为 0 |
| `rough` 预设 + 默认 bounds | 涡旋 `radius_range=(150, 400)` 可能超出 bounds (200×100)，导致 margin 无法满足，生成 0 个涡旋 |
| 用户指定固定 eddies | 仅校验安全距离，不合格的静默过滤 |
| 均流 `direction=None` | 运行时随机选择方向 |
| `Current(preset=None, config=None)` | 使用默认 `CurrentConfig()`（全部禁用） |
| `from_difficulty(0.0)` | 等效 calm |
| `from_difficulty(1.0)` | 接近 rough，3 个涡旋 |

### 8.3 编排相关

| 场景 | 行为 |
|------|------|
| `obstacles=[]` 传给 CurrentPreset | 涡旋无障碍物约束（障碍物由任务层后续生成） |
| 涡旋生成不考虑 AUV 位置 | 航路点生成阶段通过 `Current.is_safe_from_eddies()` 确保路径远离涡旋 |
| 每次 `reset()` 重新生成 | 地形噪声和涡旋位置会变化 |
| `seed` 控制重复性 | `BaseAUVEnv` 使用 Gymnasium `np_random`，并为地形、洋流等组件派生局部 seed |
