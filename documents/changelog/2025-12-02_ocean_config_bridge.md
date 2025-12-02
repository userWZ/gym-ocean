# 海流配置桥接修复

生成时间：2025-12-02

---

## 问题

gym_ocean有两套`OceanConfig`类：

1. **简化版** (`core/world_config.py`)：用于WorldConfig
   - 只有`preset`, `current_velocity`等简单参数
   
2. **完整版** (`environment/ocean/configs/ocean_config.py`)：用于OceanEnvironment
   - 有完整的`mean_current`, `eddy_field`, `turbulence`配置

**Bug**: `WorldGenerator._generate_current()`只使用简化版的`preset`，忽略了场景配置中的额外参数（如`mean_current.strength`）。

---

## 解决方案

修改`WorldGenerator._generate_current()`以支持参数传递：

### 修改前

```python
def _generate_current(self, config: OceanConfig) -> Any:
    """Generate ocean current from configuration."""
    from ..environment.ocean import OceanEnvironment
    
    preset = config.preset
    current = OceanEnvironment.from_preset(preset)  # ❌ 只用preset
    return current
```

### 修改后

```python
def _generate_current(self, config: OceanConfig) -> Any:
    """Generate ocean current from configuration."""
    from ..environment.ocean import OceanEnvironment
    
    preset = config.preset
    
    # 提取额外的配置参数
    overrides = {}
    if hasattr(config, '__dict__'):
        config_dict = vars(config)
        for key in ['mean_current', 'eddy_field', 'turbulence', 'seed', 'dt', 'bounds']:
            if key in config_dict and config_dict[key] is not None:
                overrides[key] = config_dict[key]
    
    # 使用preset + overrides创建
    if overrides:
        current = OceanEnvironment.from_preset(preset, overrides=overrides)  # ✅
    else:
        current = OceanEnvironment.from_preset(preset)
    
    return current
```

---

## 工作原理

### 1. 配置解析流程

```
场景YAML配置
    ↓
compose_config()  # gym_ocean/config/__init__.py
    ↓
创建 WorldConfig
    ↓
WorldConfig.ocean (简化版OceanConfig，可能包含额外属性)
    ↓
WorldGenerator._generate_current()
    ↓
提取overrides参数
    ↓
OceanEnvironment.from_preset(preset, overrides)
    ↓
完整的OceanEnvironment实例
```

### 2. 配置合并

`OceanEnvironment.from_preset()`内部会：

```python
def from_preset(cls, preset: str, overrides: Dict = None):
    # 1. 获取preset基础配置
    config = get_ocean_preset(preset)
    
    # 2. 应用overrides（深度合并）
    if overrides:
        for component, params in overrides.items():
            if component == 'mean_current':
                for param, value in params.items():
                    setattr(config.mean_current, param, value)
            # ... 其他组件
    
    # 3. 创建环境
    return cls(config=config)
```

---

## 使用示例

### 示例1：只用preset（简单）

```yaml
world:
  ocean:
    preset: moderate  # ✅ 直接使用预设
```

### 示例2：preset + 覆盖（推荐）

```yaml
world:
  ocean:
    preset: rough       # 基础配置
    mean_current:       # 覆盖参数
      strength: 0.75    # ✅ 现在可以正确传递！
      direction: null
      tidal_enabled: true
```

### 示例3：完全自定义

```yaml
world:
  ocean:
    preset: calm        # 使用calm作为base
    mean_current:
      enabled: true     # 覆盖：启用海流
      strength: 0.5
      direction: 0.785
      ou_enabled: true
    turbulence:
      enabled: true
      intensity: 0.08
```

---

## 测试验证

### 测试1：参数是否传递

```python
from gym_ocean import create_env_from_config

# 创建环境
env = create_env_from_config('path_following/curriculum/expert')

# 检查海流配置
ocean = env.ocean
print(f"Mean current strength: {ocean.config.mean_current.strength}")
# 应该输出：0.75（来自配置）而不是0.6（rough preset默认）
```

### 测试2：固定海流

```python
env = create_env_from_config('path_following/tests/test_path_current')

# 检查海流
ocean = env.ocean
print(f"Direction: {ocean.config.mean_current.direction}")  # 0.785 (45°)
print(f"Tidal enabled: {ocean.config.mean_current.tidal_enabled}")  # False
```

---

## 修复的场景配置

### expert.yaml ✅

```yaml
world:
  ocean:
    preset: rough
    mean_current:
      strength: 0.75        # ✅ 现在会生效
      direction: null
      tidal_enabled: true
      ou_enabled: true
      ou_time_scale: 50.0
```

### test_path_current.yaml ✅

```yaml
world:
  ocean:
    preset: calm
    mean_current:
      enabled: true
      strength: 0.75        # ✅ 现在会生效
      direction: 0.785
      vertical_angle: 0.524
      tidal_enabled: false
      ou_enabled: false
```

---

## 兼容性

### 向后兼容 ✅

旧的配置仍然有效：

```yaml
world:
  ocean:
    preset: moderate  # ✅ 仍然正常工作
```

### 新功能 ✅

现在支持精细控制：

```yaml
world:
  ocean:
    preset: moderate
    mean_current:
      strength: 0.8  # ✅ 新功能：覆盖preset
```

---

## 总结

### ✅ 修复完成

1. `WorldGenerator._generate_current()`现在支持参数传递
2. 场景配置中的`mean_current`等参数会正确应用
3. `strength`参数（magnitude）可以在配置中设置

### 🎯 效果

- ✅ `expert.yaml`可以设置自定义海流强度
- ✅ `test_path_current.yaml`可以设置固定海流参数
- ✅ 完全兼容完整的多尺度海流系统
- ✅ 保持向后兼容性

### 📝 使用建议

**推荐配置方式**:
```yaml
world:
  ocean:
    preset: <base_preset>  # 选择基础预设
    mean_current:          # 覆盖特定参数
      strength: <value>    # 海流强度
      # ... 其他参数
```

---

**结论**: 海流配置系统现在完全打通！可以在场景配置中自由使用`mean_current.strength`等参数！🌊✅

