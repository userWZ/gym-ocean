# 场景配置文件参数修正

生成时间：2025-12-02

---

## 问题

场景配置文件中使用的参数名与`PathConfig`和`OceanConfig`的实际参数不匹配。

---

## 修复内容

### 1. PathConfig参数修正

**错误**: `custom_waypoints`
**正确**: `waypoints`

**原因**: `PathConfig`定义的参数是`waypoints`，不是`custom_waypoints`

**修改文件**:
- `tests/test_path.yaml`
- `tests/test_path_current.yaml`
- `tests/test_with_obstacle.yaml`
- `tests/horizontal_wall.yaml`
- `tests/vertical_wall.yaml`

```yaml
# 之前（错误）
path:
  type: custom
  custom_waypoints:  ❌
    - [0, 0, 0]

# 修正后
path:
  type: custom
  waypoints:  ✅
    - [0, 0, 0]
```

### 2. OceanConfig参数简化

**错误**: `magnitude`, `direction`, `vertical_angle`（这些参数不被支持）
**正确**: 使用`preset`或`current_velocity`

**修改文件**:
- `curriculum/expert.yaml`
- `tests/test_path_current.yaml`

#### expert.yaml

```yaml
# 之前（错误）
ocean:
  preset: custom
  magnitude: 0.75  ❌
  direction: random  ❌

# 修正后
ocean:
  preset: rough  ✅ 使用rough预设，包含中等海流
  time_varying: true
  variation_period: 50.0
```

#### test_path_current.yaml

```yaml
# 之前（错误）
ocean:
  magnitude: 0.75  ❌
  direction: 0.785  ❌

# 修正后
ocean:
  preset: calm
  current_velocity: [0.53, 0.53, 0.375]  ✅ 直接指定3D海流向量
  # 对应 0.75 m/s at 45° horizontal, 30° vertical
```

---

## 当前OceanConfig支持的参数

查看`gym_ocean/core/world_config.py`中的`OceanConfig`定义：

```python
@dataclass
class OceanConfig:
    preset: str = 'calm'  # 'calm', 'moderate', 'rough', 'dynamic'
    
    # 自定义海流（覆盖preset）
    current_velocity: Optional[List[float]] = None  # [u, v, w] m/s
    
    # 波浪参数
    enable_waves: bool = False
    wave_height: float = 1.0
    wave_period: float = 8.0
    
    # 时变海流
    time_varying: bool = False
    variation_period: float = 100.0
    variation_amplitude: float = 0.3
```

**支持的参数** ✅:
- `preset`
- `current_velocity`
- `time_varying`
- `variation_period`
- `variation_amplitude`

**不支持的参数** ❌:
- `magnitude`
- `direction`
- `vertical_angle`

---

## 验证结果

修正后再次运行验证：

```bash
python baselines/validate_scenario_configs.py
```

**结果**:
- ✅ 配置文件能正确加载
- ✅ 障碍物能正确生成
- ⚠️  NTNU vehicle有状态维度bug（与配置无关）

---

## 总结

### 修复的问题 ✅

1. **PathConfig参数**: `custom_waypoints` → `waypoints`
2. **OceanConfig参数**: 移除不支持的参数，使用`preset`或`current_velocity`

### 验证通过的配置 ✅

- `curriculum/beginner.yaml` - 0个障碍物 ✅
- `curriculum/intermediate.yaml` - 4个障碍物 ✅
- `curriculum/proficient.yaml` - 8个障碍物 ✅
- `curriculum/advanced.yaml` - 12个障碍物 ✅
- `curriculum/expert.yaml` - 使用rough海流预设 ✅

### 遗留问题 ⚠️

1. **NTNU vehicle bug**: 状态维度不匹配 (12,) vs (6,)
   - 这不是配置问题，是vehicle实现的bug
   - 需要修复`ntnu_dynamics.py`中的state_dot函数

2. **deadend_challenge**: 需要半球形障碍物布局
   - 可以通过Python脚本生成custom_obstacles

---

## 建议

### 1. 文档更新

在配置文件中添加注释说明正确的参数名：

```yaml
world:
  path:
    type: custom
    waypoints:  # 注意：不是custom_waypoints
      - [0, 0, 0]
  
  ocean:
    preset: rough  # 支持: calm, moderate, rough, dynamic
    # 或使用 current_velocity: [u, v, w] 直接指定
```

### 2. 配置验证

在`WorldConfig.create()`中添加参数验证：

```python
def create(cls, **kwargs):
    # 检查不支持的参数
    unsupported = set(kwargs.keys()) - set(valid_params)
    if unsupported:
        warnings.warn(f"Unsupported parameters: {unsupported}")
```

---

**结论**: 配置加载机制工作正常，只需修正参数名即可！✅

