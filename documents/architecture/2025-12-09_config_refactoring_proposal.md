# 配置系统重构方案

## 当前问题分析

### 1. 双重配置系统导致职责混乱

目前存在两套配置系统：

```
┌─────────────────────────────────────────────────────────────────────┐
│  YAML 配置系统 (gym_ocean/config/__init__.py)                        │
│  ├── defaults.yaml          → 全局默认配置                            │
│  ├── {task}/default.yaml    → 任务默认配置                            │
│  └── 预设配置文件            → 特定场景配置                            │
│                                                                      │
│  功能：compose_config() 组合多层配置，_flatten_config() 展平           │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  Dataclass 配置系统 (gym_ocean/envs/world/world_config.py)           │
│  ├── BoundsConfig           → 边界配置                               │
│  ├── PathConfig             → 路径配置                               │
│  ├── OceanConfig            → 海洋配置（简化版）                       │
│  ├── ObstacleConfig         → 障碍物配置                              │
│  ├── TerrainConfig          → 地形配置                               │
│  ├── WorldConfig            → 组合以上所有                            │
│  └── WORLD_PRESETS          → Python 预设字典                        │
│                                                                      │
│  功能：WorldGenerator.generate() 生成实际环境对象                      │
└─────────────────────────────────────────────────────────────────────┘
```

**问题表现**：
- YAML `world` 块 (defaults.yaml:164-170) 与 `WorldConfig` 重叠
- YAML `bounds` 块 与 `BoundsConfig` 重叠
- 两套预设系统：YAML 预设 vs `WORLD_PRESETS` 字典

### 2. 数据格式不一致

| 场景 | 格式 |
|------|------|
| YAML 加载后 | 嵌套字典 |
| `_flatten_config()` 输出 | 部分展平字典 |
| `BoundsConfig.from_config()` 输入 | 支持两种格式 |
| `WorldConfig.to_dict()` 输出 | 嵌套 dataclass 字典 |

**示例问题**：

```python
# config/__init__.py:387-388
if 'world' in composed and isinstance(composed['world'], dict):
    env_kwargs['world'] = WorldConfig.create(**composed['world'])
```

这里需要手动检测 `world` 是 dict 还是 `WorldConfig`，然后进行转换。

### 3. 职责边界模糊

| 函数 | 问题 |
|------|------|
| `_flatten_config()` | 只处理部分键，遗漏新增配置项 |
| `_merge_task_config_block()` | 注释说"保留 task_config 为二级嵌套"，但实际只做深拷贝 |
| `create_env_from_config()` | 手动提取 5+ 个配置项传给 AUVEnv |
| `BoundsConfig.from_config()` | 需要支持两种输入格式 |

### 4. 配置流向不清晰

```
当前混乱的配置流向：

                    ┌──────────────────┐
                    │   YAML 文件       │
                    └────────┬─────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
        compose_config()  load_config()  get_default_config()
              │              │              │
              └──────────────┼──────────────┘
                             ▼
                    ┌────────────────┐
                    │  Dict (混合格式) │
                    └───────┬────────┘
                            │
         ┌──────────────────┼──────────────────┐
         ▼                  ▼                  ▼
   _flatten_config()  WorldConfig.create()  BoundsConfig.from_config()
         │                  │                  │
         └──────────────────┼──────────────────┘
                            ▼
                    ┌───────────────────┐
                    │  AUVEnv.__init__() │
                    └───────────────────┘
```

---

## 重构方案

### 目标架构

```
清晰的三层配置架构：

┌─────────────────────────────────────────────────────────────────────┐
│  Layer 1: 配置来源 (YAML / Python / 运行时覆盖)                       │
└─────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Layer 2: 规范化配置 (EnvConfig dataclass)                           │
│  ├── SimulationConfig   → step_size, max_steps, min_reward          │
│  ├── NavigationConfig   → lookahead_distance, cruise_speed          │
│  ├── WorldConfig        → path, ocean, obstacles, terrain, bounds   │
│  ├── ObservationConfig  → n_states, n_errors, observe_current       │
│  ├── RewardConfig       → reward_weights, reward_configs            │
│  └── VehicleConfig      → type, thrust_mode                         │
└─────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Layer 3: 运行时对象 (由 Generator 创建)                              │
│  ├── Vehicle            → 载具实例                                   │
│  ├── QPMI Path          → 路径对象                                   │
│  ├── OceanEnvironment   → 海流环境                                   │
│  ├── Obstacles          → 障碍物列表                                  │
│  └── Terrain            → 地形对象                                   │
└─────────────────────────────────────────────────────────────────────┘
```

### 方案 A: 统一 Dataclass 配置（推荐）

**核心思想**：YAML 只是配置的一种来源，最终统一转换为 Dataclass。

#### 1. 新建统一配置入口

```python
# gym_ocean/config/env_config.py (新文件)

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

@dataclass
class SimulationConfig:
    """仿真参数配置"""
    step_size: float = 0.1
    max_steps: int = 4000
    min_reward: float = -1000.0

@dataclass  
class NavigationConfig:
    """导航参数配置"""
    lookahead_distance: float = 3.0
    cruise_speed: float = 1.5
    waypoint_acceptance: float = 1.0

@dataclass
class ObservationConfig:
    """观测空间配置"""
    n_states: int = 9
    n_errors: int = 2
    n_inputs: int = 3
    observe_current: bool = True

@dataclass
class EnvConfig:
    """统一环境配置（顶层）"""
    task: str = 'path_following'
    vehicle_type: str = 'ntnu'
    thrust_mode: str = 'manual'
    
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    navigation: NavigationConfig = field(default_factory=NavigationConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    world: WorldConfig = field(default_factory=WorldConfig)
    
    # 奖励配置保持字典形式（灵活性）
    reward_weights: Dict[str, float] = field(default_factory=dict)
    task_config: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def from_yaml(cls, name: str, **overrides) -> 'EnvConfig':
        """从 YAML 配置创建"""
        from . import compose_config
        raw = compose_config(name, **overrides)
        return cls.from_dict(raw)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EnvConfig':
        """从字典创建，自动解析嵌套配置"""
        # 解析各子配置...
        pass
    
    def generate_world(self) -> 'GeneratedWorld':
        """生成世界对象"""
        return self.world.generate({'bounds': ...})
```

#### 2. 简化 config/__init__.py

```python
# 保留 YAML 加载功能，但输出改为 EnvConfig

def load_env_config(name: str, **overrides) -> EnvConfig:
    """加载并组合配置，返回规范化的 EnvConfig"""
    raw = compose_config(name, **overrides)
    return EnvConfig.from_dict(raw)

# 废弃这些函数（保留但标记 deprecated）
# - _flatten_config()      → 不再需要展平
# - create_env_from_config() → 直接用 EnvConfig
```

#### 3. 统一 BaseAUVEnv 接口

```python
# gym_ocean/envs/base_env.py

class BaseAUVEnv:
    def __init__(
        self,
        config: Optional[EnvConfig] = None,  # 优先使用
        world: Optional[WorldConfig] = None,  # 兼容旧接口
        **kwargs
    ):
        if config is not None:
            self._config = config
        elif world is not None:
            # 从旧接口构建
            self._config = EnvConfig(world=world, **kwargs)
        else:
            self._config = EnvConfig(**kwargs)
```

### 方案 B: 保留双轨制但明确分工

如果重构成本过高，可以保留现有结构但明确职责：

| 系统 | 职责 | 使用场景 |
|------|------|----------|
| YAML 配置 | 存储/组合/预设管理 | 配置文件、实验管理 |
| Dataclass | 运行时配置对象 | 代码内传参、类型检查 |

**改进点**：

1. **BoundsConfig.from_config() 只支持一种格式**：
   - 移除 to_dict() 格式支持
   - YAML 格式作为唯一标准

2. **删除 _flatten_config()**：
   - 直接在 BaseAUVEnv 中按需读取嵌套配置
   - 使用 helper 函数如 `config.get('simulation', {}).get('step_size', 0.1)`

3. **统一 world 配置流向**：
   ```python
   # YAML world 块自动转为 WorldConfig
   if 'world' in config:
       world_dict = config['world']
       config['world'] = WorldConfig.from_dict(world_dict)
   ```

---

## 具体改动建议

### 立即可做的改进

#### 1. 删除冗余的 `_merge_task_config_block()`

```python
# 当前实现只做深拷贝，没有实际作用
def _merge_task_config_block(config: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(config, dict):
        return config
    return copy.deepcopy(config)

# 直接删除，调用处改用 copy.deepcopy()
```

#### 2. 简化 `BoundsConfig.from_config()`

```python
@classmethod
def from_config(cls, config: Dict[str, Any]) -> 'BoundsConfig':
    """从 YAML 配置创建（只支持标准格式）"""
    bounds_cfg = config.get('bounds', {})
    margin = bounds_cfg.get('margin', {})
    z_cfg = bounds_cfg.get('z', {})
    
    return cls(
        margin_x=margin.get('x', 100.0),
        margin_y=margin.get('y', 100.0),
        z_surface=z_cfg.get('surface', 0.0),
        z_seafloor=z_cfg.get('seafloor', -50.0),
        surface_margin=z_cfg.get('surface_margin', 2.0),
        seafloor_margin=z_cfg.get('seafloor_margin', 3.0),
    )
```

#### 3. 合并 WORLD_PRESETS 到 YAML

将 `world_config.py` 中的 `WORLD_PRESETS` 转为 YAML 文件：

```yaml
# config/world_presets/beginner.yaml
path:
  type: random_3d
ocean: calm
obstacles: none
terrain: flat

# config/world_presets/expert.yaml
path:
  type: random_3d
ocean: rough
obstacles: dense
terrain: complex
```

### 中期改进

#### 4. 创建 EnvConfig 统一配置类

参见方案 A 的 `EnvConfig` 设计。

#### 5. 重构 create_env_from_config()

```python
def create_env_from_config(name: str, **overrides):
    """简化版：直接返回配置好的环境"""
    from ..envs import AUVEnv
    
    config = EnvConfig.from_yaml(name, **overrides)
    return AUVEnv(config=config)
```

---

## 配置流向对比

### 当前流向（混乱）

```
YAML → compose_config() → Dict(混合) → _flatten_config() → Dict(展平)
                                     ↘ WorldConfig.create() → WorldConfig
                                     ↘ BoundsConfig.from_config() → BoundsConfig
                                             ↓
                              AUVEnv(config=Dict, world=WorldConfig, ...)
```

### 目标流向（清晰）

```
YAML → compose_config() → Dict → EnvConfig.from_dict() → EnvConfig
Python 代码 → EnvConfig(...)                              ↓
运行时覆盖 → EnvConfig.merge(...)               AUVEnv(config=EnvConfig)
```

---

## 迁移计划

### Phase 1: 清理冗余（已完成 ✓）
- [x] 删除 `_merge_task_config_block()`
- [x] 简化 `BoundsConfig.from_config()` 只支持一种格式
- [x] 添加废弃警告到 `_flatten_config()`

### Phase 2: 统一 WorldConfig 来源（待定）
- [ ] 将 `WORLD_PRESETS` 转为 YAML 文件
- [ ] 在 `compose_config()` 中自动将 `world` dict 转为 `WorldConfig`

### Phase 3: 创建 EnvConfig（已完成 ✓）
- [x] 实现 `EnvConfig` dataclass（gym_ocean/config/env_config.py）
- [x] 添加 `from_yaml()`, `from_dict()`, `to_flat_dict()` 方法
- [x] 更新 `BaseAUVEnv` 接口支持 `env_config` 参数
- [x] 添加 `load_env_config()` 函数

### Phase 4: 迁移和测试（已完成 ✓）
- [x] 更新 `create_env_from_config()` 使用 `EnvConfig`
- [x] 所有 196 个单元测试通过
- [x] 修复 `AreaCoverageEnv` bounds 配置兼容性问题

---

## 总结

当前配置系统的核心问题是**双轨制导致职责不清**：
1. YAML 系统处理持久化和组合
2. Dataclass 系统处理类型安全和生成

推荐采用**方案 A**，统一为 Dataclass 配置，YAML 只作为输入来源之一。这样可以：
- 消除格式转换的复杂性
- 提供完整的类型检查
- 简化 AUVEnv 构造函数
- 便于 IDE 自动补全和文档生成
