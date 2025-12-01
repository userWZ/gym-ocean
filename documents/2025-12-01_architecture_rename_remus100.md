# 架构重命名：AUV → Remus100

**日期**: 2025-12-01  
**任务**: 彻底重命名，去除别名和向后兼容

---

## 🎯 **重构目标**

将 `AUV` 重命名为 `Remus100`，明确表示使用的是 Remus100 AUV 模型（基于 Fossen 的实现），不保留任何向后兼容的别名。

---

## 📊 **重命名范围**

### 文件系统变更

| 类型 | 旧名称 | 新名称 |
|------|--------|--------|
| **目录** | `gym_ocean/vehicles/auv/` | `gym_ocean/vehicles/remus100/` |
| **文件** | `auv_base.py` | `remus100.py` |
| **主类** | `class AUV` | `class Remus100` |
| **属性** | `auv.config`, `auv.auv_config` | `auv.remus_config` |

### 代码变更

#### 1. 类名重命名

**之前**:
```python
from gym_ocean.vehicles.auv import AUV, AUVConfig

class AUV(Vehicle):
    def __init__(self, config: Optional[Remus100Config] = None):
        self.auv_config = config
        ...
```

**之后**:
```python
from gym_ocean.vehicles import Remus100, Remus100Config

class Remus100(Vehicle):
    def __init__(self, config: Optional[Remus100Config] = None):
        self.remus_config = config
        ...
```

#### 2. 导出更新

**`gym_ocean/vehicles/__init__.py`**:
```python
# 之前
from .auv import AUV, AUVConfig

# 之后
from .remus100 import (
    Remus100,
    Remus100Config,
    Remus100Dynamics,
    Remus100Actuators,
)
```

**`gym_ocean/vehicles/remus100/__init__.py`**:
```python
# 之前（保留别名）
from .remus100 import Remus100
AUV = Remus100  # 别名

# 之后（无别名）
from .remus100 import Remus100
# 不再有别名
```

#### 3. 环境使用

**`gym_ocean/envs/auv_env.py`**（保持 `AUVEnv` 名字）:
```python
# 之前
from ..vehicles import AUV, AUVConfig
self.vehicle = AUV(auv_config)

# 之后
from ..vehicles import Remus100, Remus100Config
self.vehicle = Remus100(remus_config)
```

---

## 🔧 **修复的 Bug**

### Bug 1: 属性命名问题

**问题**: 
```python
def __init__(self):
    self.config = config  # 在父类中被转换为 dict
    super().__init__(config.to_dict(), initial_state)  # 调用父类

def get_default_state(self):
    cfg = self.config  # ❌ 现在是 dict，没有 initial_position 属性
    return np.hstack([cfg.initial_position, ...])
```

**修复**:
```python
def __init__(self):
    self.remus_config = config  # 保留原始对象
    super().__init__(config.to_dict(), initial_state)
    
def get_default_state(self):
    cfg = self.remus_config  # ✅ 使用保留的对象
    return np.hstack([cfg.initial_position, ...])
```

---

## 📁 **文件变更清单**

### 核心模块

| 文件 | 变更类型 | 描述 |
|------|----------|------|
| `gym_ocean/vehicles/remus100/remus100.py` | ✅ 重命名 | `auv_base.py` → `remus100.py`<br>`class AUV` → `class Remus100`<br>`self.auv_config` → `self.remus_config` |
| `gym_ocean/vehicles/remus100/__init__.py` | ✅ 更新 | 移除所有别名 |
| `gym_ocean/vehicles/__init__.py` | ✅ 更新 | 导出 `Remus100`, `Remus100Config`, `Remus100Dynamics`, `Remus100Actuators` |
| `gym_ocean/__init__.py` | ✅ 更新 | `AUV` → `Remus100` |
| `gym_ocean/envs/auv_env.py` | ✅ 更新 | 使用 `Remus100` 而非 `AUV` |

### 测试文件

| 文件 | 变更类型 | 描述 |
|------|----------|------|
| `tests/conftest.py` | ✅ 更新 | 从 `Remus100Config` 创建 fixture |
| `tests/unit/test_auv.py` | ✅ 更新 | 改名测试类，使用 `Remus100` |
| `tests/unit/test_remus100.py` | ✅ 更新 | 从 `gym_ocean.vehicles` 导入 |
| `tests/unit/test_ocean_current_coupling.py` | ✅ 更新 | 使用 `Remus100` |
| `tests/integration/test_remus100_env.py` | ✅ 无变更 | 只使用 `AUVEnv` |

### 示例文件

| 文件 | 变更类型 | 描述 |
|------|----------|------|
| `examples/basic_usage.py` | ✅ 更新 | `AUV` → `Remus100` |

---

## ✅ **测试结果**

### 测试覆盖

```bash
# 核心测试（58个）
pytest tests/unit/test_auv.py \
       tests/unit/test_remus100.py \
       tests/unit/test_ocean_current_coupling.py \
       tests/integration/test_remus100_env.py

✅ 58/58 passed (100%)
```

### 测试分类

| 测试类别 | 数量 | 结果 |
|----------|------|------|
| **Remus100 配置** | 3 | ✅ 3/3 |
| **运动学** | 3 | ✅ 3/3 |
| **Remus100 单元测试** | 27 | ✅ 27/27 |
| **海洋流耦合** | 11 | ✅ 11/11 |
| **环境集成** | 9 | ✅ 9/9 |
| **Remus100 集成** | 5 | ✅ 5/5 |
| **总计** | **58** | **✅ 58/58** |

### 功能验证

```python
# ✅ 导入
from gym_ocean.vehicles import Remus100, Remus100Config

# ✅ 创建
remus = Remus100()
print(f"Mass: {remus.remus_config.mass:.1f}kg")  # 31.0kg

# ✅ 环境
from gym_ocean import AUVEnv
env = AUVEnv(task='path_following')
obs, info = env.reset()
obs, reward, done, trunc, info = env.step(env.action_space.sample())
```

---

## 📐 **架构改进**

### 1. **明确的命名**

**之前**:
- ❌ `AUV` - 太通用，不清楚是哪个模型
- ❌ 别名 `AUVConfig = Remus100Config` - 混淆
- ❌ `self.auv_config` - 不清楚是什么类型

**之后**:
- ✅ `Remus100` - 明确是 Remus100 模型
- ✅ 无别名 - 清晰一致
- ✅ `self.remus_config` - 明确类型

### 2. **可扩展性**

为未来添加其他 AUV 模型铺平道路：

```python
# 当前
from gym_ocean.vehicles import Remus100

# 未来可以添加
from gym_ocean.vehicles import Remus100, Orca, Bluefin21
from gym_ocean.vehicles import create_auv  # 工厂函数

# 配置选择模型
env = AUVEnv(
    task='path_following',
    vehicle='remus100',  # 或 'orca', 'bluefin21'
)
```

### 3. **保持环境通用性**

`AUVEnv` 保持通用名称，因为：
- ✅ 环境是通用的 AUV 环境框架
- ✅ 内部可以使用不同的 AUV 模型
- ✅ 用户接口保持稳定

```python
class AUVEnv(BaseOceanEnv):
    """通用 AUV 环境"""
    
    def _initialize_vehicle(self):
        # 内部使用 Remus100（当前）
        self.vehicle = Remus100(config)
        
        # 未来可以支持配置
        # vehicle_type = self.config.get('vehicle_type', 'remus100')
        # self.vehicle = create_auv(vehicle_type, config)
```

---

## 🎯 **重构检查清单**

- [x] 重命名目录 `auv/` → `remus100/`
- [x] 重命名文件 `auv_base.py` → `remus100.py`
- [x] 重命名类 `AUV` → `Remus100`
- [x] 更新属性 `auv_config` → `remus_config`
- [x] 更新 `vehicles/__init__.py` 导出
- [x] 更新 `gym_ocean/__init__.py`
- [x] 更新 `AUVEnv` 使用 `Remus100`
- [x] 移除所有别名
- [x] 更新所有测试文件
- [x] 更新示例文件
- [x] 修复 `remus_config` 属性访问 bug
- [x] 运行测试验证（58/58 通过）
- [x] 验证环境创建和运行

---

## 📚 **API 迁移指南**

### 对于库用户

如果你的代码使用了旧的 `AUV` 类，请按以下方式迁移：

#### 导入

```python
# 旧代码 ❌
from gym_ocean.vehicles.auv import AUV, AUVConfig
from gym_ocean.vehicles import AUV

# 新代码 ✅
from gym_ocean.vehicles import Remus100, Remus100Config
```

#### 实例化

```python
# 旧代码 ❌
config = AUVConfig(step_size=0.1)
vehicle = AUV(config)

# 新代码 ✅
config = Remus100Config(step_size=0.1)
vehicle = Remus100(config)
```

#### 属性访问

```python
# 旧代码 ❌
mass = vehicle.auv_config.mass

# 新代码 ✅
mass = vehicle.remus_config.mass
```

#### 环境使用

```python
# 环境名称保持不变 ✅
from gym_ocean import AUVEnv

env = AUVEnv(task='path_following')  # 内部自动使用 Remus100
```

---

## 🔍 **代码质量指标**

### 命名一致性

| 指标 | 之前 | 之后 | 改进 |
|------|------|------|------|
| **类名清晰度** | ⚠️ `AUV` (通用) | ✅ `Remus100` (明确) | ↑ 提升 |
| **属性命名** | ⚠️ 多种名称 | ✅ 统一 `remus_config` | ↑ 统一 |
| **别名数量** | ❌ 3个别名 | ✅ 0个别名 | ↑ 简化 |
| **导入路径** | ⚠️ 多种路径 | ✅ 统一路径 | ↑ 一致 |

### 可维护性

| 指标 | 之前 | 之后 | 改进 |
|------|------|------|------|
| **向后兼容** | ⚠️ 需要维护别名 | ✅ 无需维护 | ↑ 简化 |
| **扩展性** | ⚠️ 名称冲突风险 | ✅ 清晰的模型命名 | ↑ 提升 |
| **文档清晰度** | ⚠️ 需要解释别名 | ✅ 直观明了 | ↑ 改进 |

---

## 🚀 **未来扩展路线**

### 支持多 AUV 模型

```python
# 1. 添加新模型
gym_ocean/
└── vehicles/
    ├── remus100/
    │   ├── remus100.py
    │   ├── remus100_config.py
    │   └── ...
    ├── orca/
    │   ├── orca.py
    │   ├── orca_config.py
    │   └── ...
    └── __init__.py

# 2. 工厂函数
def create_auv(vehicle_type: str, config: dict) -> Vehicle:
    if vehicle_type == 'remus100':
        return Remus100(Remus100Config.from_dict(config))
    elif vehicle_type == 'orca':
        return Orca(OrcaConfig.from_dict(config))
    else:
        raise ValueError(f"Unknown vehicle type: {vehicle_type}")

# 3. 环境配置
env = AUVEnv(
    task='path_following',
    vehicle_config={
        'type': 'remus100',  # 或 'orca'
        'step_size': 0.1,
        ...
    }
)
```

---

## 📊 **总结**

### ✅ **完成的工作**

1. ✅ **目录重命名**: `auv/` → `remus100/`
2. ✅ **文件重命名**: `auv_base.py` → `remus100.py`
3. ✅ **类重命名**: `AUV` → `Remus100`
4. ✅ **移除别名**: 清理所有向后兼容代码
5. ✅ **更新引用**: 所有导入和实例化
6. ✅ **修复 Bug**: `remus_config` 属性访问
7. ✅ **测试验证**: 58/58 通过
8. ✅ **环境验证**: 正常创建和运行

### 🎯 **关键改进**

- ✅ **明确性**: `Remus100` 清楚表示使用的模型
- ✅ **一致性**: 统一的命名和导入路径
- ✅ **可维护性**: 无别名，代码更简洁
- ✅ **可扩展性**: 为未来添加其他模型铺平道路
- ✅ **测试覆盖**: 所有功能经过验证

### 🔄 **变更影响**

- **破坏性变更**: ⚠️ 是（需要更新导入）
- **功能变更**: ✅ 否（功能完全相同）
- **性能影响**: ✅ 无
- **测试通过率**: ✅ 100% (58/58)

---

## 🎉 **重构完成**

✅ **成功将 AUV 重命名为 Remus100，代码更加清晰、一致、易于维护！**

**下一步建议**:
1. 更新用户文档和 README
2. 添加迁移指南到文档
3. 考虑实现多模型支持的工厂模式
4. 添加模型选择的配置接口

