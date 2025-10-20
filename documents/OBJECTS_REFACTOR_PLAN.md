# Objects/ 目录重构计划

## 📊 分析结果总结

### 使用情况（从高到低）
1. **obstacle3d.py** - 31处使用 ⭐⭐⭐ 核心组件
2. **QPMI.py** - 12处使用 ⭐⭐⭐ 路径规划算法
3. **current3d.py** - 7处使用 ⭐⭐ 海流模拟
4. **auv3d.py** - 3处使用 ⚠️ 已有替代（vehicles/auv/）
5. **path3d.py** - 2处使用 ⭐⭐ 路径模型
6. **terrain.py** - 1处使用（分析脚本自身）
7. **jonswap_wave_current.py** - 1处使用（分析脚本自身）
8. **usv_usbl.py** - 1处使用（分析脚本自身）

### 关键发现

✅ **所有文件都在使用中** - 没有完全未使用的文件
⚠️ **auv3d.py 有重复** - vehicles/auv/ 是新实现
⭐ **obstacle3d.py 使用最广** - 31处引用

---

## 🎯 重构策略

### 策略A：渐进式迁移（推荐）⭐

**原则**: 
- 保持向后兼容
- 逐步重构到新架构
- 添加deprecation警告
- 双轨并行一段时间

**优点**:
- ✅ 现有代码继续工作
- ✅ 降低风险
- ✅ 可以分阶段完成

**缺点**:
- ⏳ 需要时间
- 📦 短期内代码量增加

### 策略B：快速替换（激进）

**原则**:
- 直接用新架构替换
- 一次性迁移所有引用
- 删除旧代码

**优点**:
- ⚡ 快速清理
- 📉 代码量减少

**缺点**:
- ⚠️ 高风险
- 🐛 可能引入bug
- ❌ 破坏向后兼容

**建议**: 采用策略A（渐进式迁移）

---

## 📋 详细重构计划

### 阶段1：标记和准备（今天，1小时）

#### 1.1 为auv3d.py添加deprecation警告
```python
# objects/auv3d.py 文件顶部添加
import warnings

class AUV3D:
    def __init__(self, *args, **kwargs):
        warnings.warn(
            "AUV3D is deprecated and will be removed in v0.2.0. "
            "Please use gym_ocean.vehicles.AUV instead.",
            DeprecationWarning,
            stacklevel=2
        )
        # ... 原有代码
```

#### 1.2 创建兼容性包装器（备用方案）
```python
# objects/auv3d_compat.py
"""
Compatibility wrapper for AUV3D → vehicles.auv.AUV
"""
from vehicles.auv import AUV, AUVConfig
import numpy as np

class AUV3D:
    """Deprecated: Use vehicles.auv.AUV instead"""
    def __init__(self, step_size, init_eta, safety_radius=1):
        import warnings
        warnings.warn(...)
        
        # 将旧接口映射到新接口
        config = AUVConfig(step_size=step_size, safety_radius=safety_radius)
        self._auv = AUV(config)
        self._auv.reset(init_eta)
    
    # 代理所有方法到新AUV
    def __getattr__(self, name):
        return getattr(self._auv, name)
```

#### 1.3 移动未活跃使用的文件
```bash
# 创建备份目录
mkdir -p objects/legacy
mkdir -p objects/未来功能

# 移动很少使用的文件
# terrain, jonswap, usv_usbl (待确认)
```

---

### 阶段2：创建新模块（本周，3-4小时）

#### 2.1 创建environment/目录结构
```bash
mkdir -p environment/ocean
mkdir -p environment/obstacles  
mkdir -p environment/terrain
```

#### 2.2 迁移current3d.py
**目标**: `environment/ocean/currents.py`

**改进**:
- 移除 `sys.path.append` hack
- 添加类型注解
- 完善文档
- 保持API兼容

**向后兼容**:
```python
# objects/current3d.py 改为wrapper
from environment.ocean.currents import Current
__all__ = ['Current']
```

#### 2.3 迁移obstacle3d.py（重要！）
**目标**: 
- `environment/obstacles/static_obstacle.py`
- `environment/obstacles/dynamic_obstacle.py`
- `environment/obstacles/obstacle_manager.py`

**原因**: 31处使用，需要谨慎迁移

**步骤**:
1. 创建新模块（保持API兼容）
2. 在objects/obstacle3d.py中导入新模块
3. 逐步更新引用
4. 最后废弃旧文件

---

### 阶段3：重构路径相关（下周，2-3小时）

#### 3.1 迁移path3d.py
**目标**: `navigation/path.py`

**保持**:
- Path3D类名
- 所有公共方法
- API完全兼容

#### 3.2 迁移QPMI.py
**目标**: `navigation/path_planner.py`

**改进**:
- 添加类封装
- 改进接口
- 添加文档

---

### 阶段4：高级功能迁移（2-3周）

#### 4.1 jonswap_wave_current.py
**目标**: `environment/ocean/waves.py`

**集成**: 与physics engine集成

#### 4.2 terrain
**目标**: `environment/terrain/seafloor.py`

#### 4.3 usv_usbl
**目标**: `vehicles/usv/` 或 删除（如果不需要）

---

## 🔧 立即可执行的清理

### 清理1：添加deprecation警告（安全）

**文件**: `objects/auv3d.py`

**操作**: 在类初始化中添加警告
```python
def __init__(self, step_size, init_eta, safety_radius=1):
    import warnings
    warnings.warn(
        "AUV3D is deprecated. Use gym_ocean.vehicles.AUV instead.",
        DeprecationWarning,
        stacklevel=2
    )
    # ... 继续原有代码
```

**影响**: ✅ 无破坏性，只是警告

---

### 清理2：移除sys.path.append（安全）

**文件**: 所有objects/中的文件

**从**:
```python
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```

**改为**:
```python
# 移除这些行，依赖正确的包结构
```

**影响**: ✅ 代码更清洁

---

### 清理3：检查并处理未使用文件

#### terrain.py/npy
```bash
# 检查实际使用
grep -r "terrain" --include="*.py" . | grep -v analyze_objects

# 如果未使用，移到backup
mkdir -p objects/future_features
mv objects/terrain.* objects/future_features/
```

#### jonswap_wave_current.py
```bash
# 同样检查
grep -r "jonswap\|JONSWAP" --include="*.py" . | grep -v analyze_objects
```

#### usv_usbl.py
```bash
# 同样检查
grep -r "usv_usbl\|USBL\|USV" --include="*.py" . | grep -v analyze_objects
```

---

## 📊 重构优先级

### P0 - 立即（今天）
- [x] 分析使用情况（完成）
- [ ] 检查terrain, jonswap, usv_usbl实际使用
- [ ] 移动未使用文件到backup/
- [ ] 为auv3d.py添加deprecation警告

### P1 - 高优先级（本周）
- [ ] 迁移current3d.py到environment/ocean/
- [ ] 迁移obstacle3d.py到environment/obstacles/
- [ ] 创建兼容性导入

### P2 - 中优先级（2周内）
- [ ] 迁移path3d.py到navigation/
- [ ] 迁移QPMI.py到navigation/
- [ ] 更新所有导入路径

### P3 - 低优先级（1个月内）
- [ ] 迁移jonswap到environment/ocean/waves.py
- [ ] 迁移terrain到environment/terrain/
- [ ] 处理usv_usbl（如果需要）

---

## 🎯 预期结果

### 短期（1周后）
```
objects/
├── auv3d.py (deprecated, 有警告)
├── current3d.py (wrapper → environment/ocean/)
├── obstacle3d.py (wrapper → environment/obstacles/)  
├── path3d.py (保留)
├── QPMI.py (保留)
└── backup/ (未使用的文件)

environment/
├── ocean/
│   ├── currents.py (新)
│   └── waves.py (新)
└── obstacles/
    ├── static_obstacle.py (新)
    └── dynamic_obstacle.py (新)
```

### 中期（1个月后）
```
objects/
└── __init__.py (只保留兼容性导入)

environment/
├── ocean/
│   ├── currents.py
│   └── waves.py
├── obstacles/
│   ├── static_obstacle.py
│   ├── dynamic_obstacle.py
│   └── obstacle_manager.py
└── terrain/
    └── seafloor.py

navigation/
├── path.py (from path3d.py)
└── path_planner.py (from QPMI.py)
```

---

## ⚠️ 注意事项

1. **保持向后兼容**
   - 所有现有代码必须继续工作
   - 使用wrapper和导入映射

2. **渐进式迁移**
   - 一次迁移一个文件
   - 每次迁移后运行测试

3. **文档同步**
   - 记录每个迁移
   - 更新API文档
   - 维护迁移指南

---

## 💻 立即可执行命令

### 检查未使用文件
```bash
cd /Users/wangzihao/Projects/gym_ocean

# 检查terrain
grep -r "from.*terrain import\|import terrain" --include="*.py" envs/ utils/

# 检查jonswap  
grep -r "jonswap\|JONSWAP" --include="*.py" envs/ utils/

# 检查usv_usbl
grep -r "from.*usv_usbl\|import.*USV\|import.*USBL" --include="*.py" envs/ utils/
```

### 创建备份目录
```bash
mkdir -p objects/legacy_backup
mkdir -p objects/future_features
```

### 添加deprecation（示例）
编辑 `objects/auv3d.py`，在`AUV3D.__init__`中添加警告。

---

## 🚀 建议的执行顺序

### 今天（1小时）
1. ✅ 运行分析脚本（完成）
2. 🔍 手动检查terrain, jonswap, usv_usbl使用情况
3. 📁 创建backup目录
4. 🏷️ 为auv3d.py添加deprecation标记

### 本周（3-5小时）
5. 🔄 迁移current3d.py
6. 🔄 迁移obstacle3d.py（最重要）
7. ✅ 测试向后兼容性

### 下周（3-5小时）
8. 🔄 迁移path3d.py
9. 🔄 迁移QPMI.py
10. 📝 更新文档

### 后续（按需）
11. 🔄 迁移jonswap, terrain等
12. 🧹 最终清理objects/

---

## 📝 详细文件处理

### auv3d.py - Deprecated ⚠️
**状态**: 已被vehicles/auv/替代，但envs/pathcolav3d.py还在使用

**行动**:
```python
# 方案1: 添加警告（保守）
class AUV3D:
    def __init__(self, step_size, init_eta, safety_radius=1):
        import warnings
        warnings.warn(
            "AUV3D is deprecated. Use gym_ocean.vehicles.AUV",
            DeprecationWarning,
            stacklevel=2
        )
        # ... 原代码

# 方案2: 创建wrapper（激进）
from vehicles.auv import AUV, AUVConfig
class AUV3D:
    """Compatibility wrapper"""
    def __init__(self, step_size, init_eta, safety_radius=1):
        warnings.warn(...)
        config = AUVConfig(step_size=step_size)
        self._new_auv = AUV(config)
        # 映射所有属性...
```

---

### current3d.py - 需要迁移 ⭐⭐
**状态**: 7处使用，核心组件

**迁移目标**: `environment/ocean/currents.py`

**迁移步骤**:
1. 复制到新位置
2. 清理代码（移除sys.path.append）
3. 添加类型注解
4. 在objects/current3d.py中导入新版本（兼容）
5. 逐步更新引用

**代码示例**:
```python
# environment/ocean/currents.py (新)
from typing import Optional
import numpy as np

class OceanCurrent:
    """重构的海流模型"""
    def __init__(self, ...):
        # 清理后的代码
        
# objects/current3d.py (兼容层)
from environment.ocean.currents import OceanCurrent as Current
import warnings
warnings.warn("Use environment.ocean.currents.OceanCurrent", DeprecationWarning)
```

---

### obstacle3d.py - 需要迁移 ⭐⭐⭐ **最重要**
**状态**: 31处使用！最广泛使用的组件

**迁移目标**: `environment/obstacles/`

**文件结构**:
```python
# environment/obstacles/base.py
class ObstacleBase:
    """障碍物基类"""
    
# environment/obstacles/static_obstacle.py
class StaticObstacle(ObstacleBase):
    """静态障碍物"""
    
# environment/obstacles/dynamic_obstacle.py  
class DynamicObstacle(ObstacleBase):
    """动态障碍物"""
    movement_pattern: MovementPattern
    
# environment/obstacles/__init__.py
from .static_obstacle import StaticObstacle
from .dynamic_obstacle import DynamicObstacle, MovementPattern

# 兼容性导入
Obstacle = DynamicObstacle  # 向后兼容
```

**向后兼容**:
```python
# objects/obstacle3d.py (改为wrapper)
from environment.obstacles import Obstacle, MovementPattern
import warnings
warnings.warn("Use environment.obstacles", DeprecationWarning)
```

---

### path3d.py - 需要迁移 ⭐⭐
**状态**: 2处直接使用，但很重要

**迁移目标**: `navigation/path.py`

**改进**:
- 清理代码
- 添加类型注解
- 改进文档

---

### QPMI.py - 需要迁移 ⭐⭐⭐
**状态**: 12处使用，路径规划核心算法

**迁移目标**: `navigation/path_planner.py`

**改进**:
- 封装为类
- 清理接口
- 添加文档

---

### terrain, jonswap, usv_usbl - 待确认 ⚠️
**状态**: 分析脚本显示1处使用（可能是误报）

**行动**: 运行详细检查
```bash
# 排除分析脚本自身的匹配
grep -r "from.*terrain import\|^import terrain" --include="*.py" envs/ utils/ 2>/dev/null
grep -r "from.*jonswap" --include="*.py" envs/ utils/ 2>/dev/null
grep -r "from.*usv_usbl" --include="*.py" envs/ utils/ 2>/dev/null
```

如果真的未使用：
- 移到 `objects/future_features/`
- 添加README说明
- 保留用于未来实验

---

## 🎯 推荐的立即行动

运行以下命令确认未使用文件：

```bash
cd /Users/wangzihao/Projects/gym_ocean

echo "检查 terrain 使用情况:"
grep -r "from.*terrain import\|^import terrain" --include="*.py" envs/ utils/ || echo "  未使用"

echo "\n检查 jonswap 使用情况:"
grep -r "from.*jonswap\|JONSWAP" --include="*.py" envs/ utils/ || echo "  未使用"

echo "\n检查 usv_usbl 使用情况:"
grep -r "from.*usv_usbl\|class.*USV\|class.*USBL" --include="*.py" envs/ utils/ || echo "  未使用"
```

根据结果，我们可以：
1. 移动未使用的文件
2. 为auv3d.py添加deprecation
3. 开始规划核心组件的迁移

---

## 📈 时间估算

| 任务 | 时间 | 优先级 |
|------|------|--------|
| 分析和标记 | 1小时 | P0 ✅完成 |
| 移动未使用文件 | 30分钟 | P0 |
| 添加deprecation | 30分钟 | P1 |
| 迁移current3d | 2小时 | P1 |
| 迁移obstacle3d | 3-4小时 | P1 |
| 迁移path3d | 2小时 | P2 |
| 迁移QPMI | 2小时 | P2 |
| 其他迁移 | 3-5小时 | P3 |

**总计**: 14-18小时（2-3个工作日）

---

**下一步**: 运行检查命令，然后告诉我结果，我会帮你制定精确的清理策略。

---

*创建时间: 2024-10-17*
*基于分析脚本结果*

