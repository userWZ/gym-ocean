# Objects/ 目录清理计划

## 📊 当前状态分析

### objects/ 目录内容
```
objects/
├── auv3d.py (277行)           # 旧AUV模型
├── current3d.py (143行)       # 海流模拟
├── path3d.py (424行)          # 3D路径
├── obstacle3d.py (155行)      # 障碍物
├── QPMI.py (265行)            # 路径规划
├── terrain.py (12行)          # 地形
├── terrain.npy (70KB)         # 地形数据
├── jonswap_wave_current.py (121行)  # 波浪模型
└── usv_usbl.py (197行)        # USV和USBL
```

**总计**: 9个文件，~1594行代码

---

## 🔍 重复代码分析

### 1. auv3d.py ⚠️ **重复 - 可标记为deprecated**

**功能**: 旧的AUV 6-DOF动力学模型

**重复情况**:
- ✅ 已被 `vehicles/auv/` 完全替代
  - `auv3d.py` 的dynamics → `vehicles/auv/auv_dynamics.py`
  - `auv3d.py` 的kinematics → `vehicles/auv/auv_kinematics.py`
  - `auv3d.py` 的actuators → `vehicles/auv/auv_actuators.py`
  - 集成版本 → `vehicles/auv/auv_base.py`

**依赖情况**:
- ❌ 只有 `envs/pathcolav3d.py` 在使用（向后兼容）

**建议**:
- 🟡 **短期**: 保留，添加deprecation警告
- 🔴 **中期**: 创建兼容包装器，将AUV3D映射到新AUV
- 🔴 **长期**: 删除（当pathcolav3d.py迁移后）

---

### 2. odesolver45() 函数 ⚠️ **重复 - 已有替代**

**位置**: `objects/auv3d.py` 第15-34行

**重复情况**:
- ✅ 已在 `simulation/integrators.py` 中实现为RK45Integrator类
- 更规范、更模块化

**建议**:
- ✅ **可以删除**（当auv3d.py废弃后）

---

### 3. current3d.py ✅ **需要保留 - 还在使用**

**功能**: 海洋洋流模拟

**使用情况**:
- ✅ 被 `envs/pathcolav3d.py` 使用
- ✅ 被场景系统使用

**重复情况**:
- ❌ 没有重复，新架构中还未实现

**建议**:
- 🟢 **短期**: 保留原样
- 🟡 **中期**: 重构到 `environment/ocean/currents.py`
- 🟡 **改进**: 移除 `sys.path.append` hack

---

### 4. path3d.py ✅ **需要保留 - 核心组件**

**功能**: 3D路径表示和插值

**使用情况**:
- ✅ 被 `envs/pathcolav3d.py` 广泛使用
- ✅ 被场景系统使用
- ✅ 被QPMI使用

**重复情况**:
- ❌ 没有重复，这是核心路径模型

**建议**:
- 🟢 **短期**: 保留原样
- 🟡 **中期**: 重构到 `navigation/path.py` 或 `environment/path/path3d.py`
- 🟡 **改进**: 清理代码，移除hack

---

### 5. obstacle3d.py ✅ **需要保留 - 核心组件**

**功能**: 障碍物模型（静态和动态）

**使用情况**:
- ✅ 被 `envs/pathcolav3d.py` 使用
- ✅ 被场景系统使用

**重复情况**:
- ❌ 没有重复，新架构中还未实现

**建议**:
- 🟢 **短期**: 保留原样
- 🟡 **中期**: 重构到 `environment/obstacles/`
  - `static_obstacle.py`
  - `dynamic_obstacle.py`
  - `obstacle_manager.py`

---

### 6. QPMI.py ✅ **需要保留 - 路径规划算法**

**功能**: Quadratic Programming with Multiple Inputs - 路径规划

**使用情况**:
- ✅ 被场景系统使用生成平滑路径
- ✅ 包含generate_random_waypoints函数

**重复情况**:
- ❌ 没有重复

**建议**:
- 🟢 **短期**: 保留原样
- 🟡 **中期**: 重构到 `navigation/path_planner.py`
- 🟢 **改进**: 清理代码，添加文档

---

### 7. terrain.py + terrain.npy ✅ **需要保留**

**功能**: 海底地形模拟

**使用情况**:
- 🟡 可能被可视化使用
- 🟡 未来功能需要

**建议**:
- 🟢 **短期**: 保留
- 🟡 **中期**: 重构到 `environment/terrain/seafloor.py`

---

### 8. jonswap_wave_current.py ✅ **需要保留 - 高级物理模型**

**功能**: JONSWAP波浪谱模型

**使用情况**:
- 🟡 可能未使用，但是重要的物理模型
- ✅ 未来实验需要

**建议**:
- 🟢 **短期**: 保留
- 🟡 **中期**: 重构到 `environment/ocean/waves.py`
- 🟢 **改进**: 与physics engine集成

---

### 9. usv_usbl.py ⚠️ **可能不需要**

**功能**: 水面船(USV)和USBL定位系统

**使用情况**:
- 🔴 未在主要代码中使用
- 🟡 可能是独立功能模块

**建议**:
- 🟡 **检查**: 确认是否使用
- 🟢 **如果未使用**: 移到 `vehicles/usv/`（未来扩展）
- 🔴 **如果不需要**: 删除或移到examples/

---

## 📋 清理行动计划

### 阶段1：立即清理（今天，30分钟）

#### 可以安全删除的
```bash
# 检查usv_usbl.py是否被使用
grep -r "usv_usbl" --include="*.py" .

# 如果未使用，移到备份
mkdir -p backup/future_features
mv objects/usv_usbl.py backup/future_features/
```

#### 标记deprecated
在 `objects/auv3d.py` 顶部添加：
```python
import warnings
warnings.warn(
    "auv3d.AUV3D is deprecated and will be removed in version 0.2.0. "
    "Use vehicles.auv.AUV instead.",
    DeprecationWarning,
    stacklevel=2
)
```

---

### 阶段2：代码迁移（1-2周）

#### 创建新模块结构
```
environment/
├── ocean/
│   ├── currents.py      # 从current3d.py迁移
│   └── waves.py         # 从jonswap_wave_current.py迁移
├── obstacles/
│   ├── static_obstacle.py    # 从obstacle3d.py提取
│   ├── dynamic_obstacle.py   # 从obstacle3d.py提取
│   └── obstacle_manager.py   # 新增
└── terrain/
    └── seafloor.py      # 从terrain.py迁移
```

```
navigation/
├── path.py             # 从path3d.py迁移
└── path_planner.py     # 从QPMI.py迁移
```

#### 迁移优先级
1. **高优先级** (下周)
   - current3d.py → environment/ocean/currents.py
   - path3d.py → navigation/path.py
   - obstacle3d.py → environment/obstacles/

2. **中优先级** (2周内)
   - QPMI.py → navigation/path_planner.py
   - jonswap_wave_current.py → environment/ocean/waves.py

3. **低优先级** (1个月内)
   - terrain.py → environment/terrain/
   - usv_usbl.py → vehicles/usv/ (如果需要)

---

### 阶段3：清理objects/（1-2个月后）

当所有迁移完成后：

```bash
# 保留向后兼容的wrapper
mv objects objects_legacy

# 创建兼容性导入
# objects/__init__.py:
from vehicles.auv import AUV as AUV3D
from environment.ocean.currents import Current
from navigation.path import Path3D
from environment.obstacles import Obstacle
from navigation.path_planner import QPMI, generate_random_waypoints

# 添加deprecation警告
```

---

## 🎯 立即行动（今天）

### 1. 检查未使用的文件
```bash
cd /Users/wangzihao/Projects/gym_ocean

# 检查usv_usbl.py使用情况
grep -r "usv_usbl\|USBL\|USV" --include="*.py" . | grep -v "^objects/"

# 检查terrain使用情况
grep -r "terrain" --include="*.py" . | grep -v "^objects/"

# 检查jonswap使用情况
grep -r "jonswap" --include="*.py" . | grep -v "^objects/"
```

### 2. 创建deprecated标记
为 `objects/auv3d.py` 添加deprecation警告

### 3. 移动未使用的文件
将不常用的文件移到备份目录

---

## 📊 清理效果预期

### 清理前
- 9个文件在objects/
- 部分代码重复（auv3d.py）
- 部分代码未使用（usv_usbl.py?）
- 组织不清晰

### 清理后（中期）
- 核心文件保留在objects/（向后兼容）
- 新代码在对应模块（environment/, navigation/）
- 添加deprecation警告
- 清晰的迁移路径

### 最终状态（长期）
- objects/目录作为兼容层
- 所有实现在新架构
- 清晰的模块组织
- 无重复代码

---

## 🔧 具体迁移步骤

### Step 1: 分析依赖（今天）
```bash
# 运行分析脚本
cd /Users/wangzihao/Projects/gym_ocean
python3 analyze_objects_usage.py  # 需要创建
```

### Step 2: 标记deprecated（今天）
```python
# objects/auv3d.py 顶部添加
import warnings
warnings.warn("Deprecated: use vehicles.auv.AUV", DeprecationWarning)
```

### Step 3: 创建新模块（下周）
```bash
# 创建environment/目录结构
mkdir -p environment/ocean
mkdir -p environment/obstacles
mkdir -p environment/terrain
```

### Step 4: 迁移代码（1-2周）
- 复制并重构current3d.py
- 复制并重构path3d.py
- 复制并重构obstacle3d.py
- 等等...

### Step 5: 更新导入（2-3周）
- 更新envs/pathcolav3d.py使用新模块
- 保持向后兼容

### Step 6: 清理（1-2个月）
- 移除objects/中已迁移的文件
- 只保留兼容包装器

---

## 💡 建议

### 立即做（今天30分钟）
1. 检查未使用的文件
2. 移动/删除明确不需要的文件
3. 为auv3d.py添加deprecation标记

### 短期（本周）
4. 创建environment/目录结构
5. 开始迁移current3d.py

### 中期（2-4周）
6. 完成所有objects/文件的迁移
7. 更新所有导入路径
8. 测试向后兼容性

### 长期（2个月）
9. 清理objects/目录
10. 只保留兼容包装器

---

## ⚠️ 注意事项

1. **保持向后兼容**
   - envs/pathcolav3d.py 必须继续工作
   - 场景系统需要这些对象

2. **渐进式迁移**
   - 一次迁移一个文件
   - 每次迁移后测试
   - 保留原文件直到完全验证

3. **文档同步**
   - 记录每个迁移
   - 更新import说明
   - 维护兼容性指南

---

## 📝 迁移清单

### 可以删除（重复）
- [ ] auv3d.py中的odesolver45函数（已在integrators.py）
- [ ] 待检查：usv_usbl.py（如果未使用）

### 需要迁移（活跃使用）
- [ ] current3d.py → environment/ocean/currents.py
- [ ] path3d.py → navigation/path.py
- [ ] obstacle3d.py → environment/obstacles/
- [ ] QPMI.py → navigation/path_planner.py
- [ ] jonswap_wave_current.py → environment/ocean/waves.py
- [ ] terrain.py → environment/terrain/seafloor.py

### 需要重构（作为兼容层）
- [ ] auv3d.py → wrapper到vehicles.auv.AUV

---

## 🎯 预期效果

### 代码组织
```
新架构后:
vehicles/auv/          # AUV实现
environment/ocean/     # 海流和波浪
environment/obstacles/ # 障碍物
environment/terrain/   # 地形
navigation/path.py     # 路径
navigation/path_planner.py  # 路径规划

向后兼容:
objects/              # 只保留兼容包装器
  __init__.py        # 导入映射
  (deprecated files)  # 带警告的旧文件
```

### 代码质量
- ✅ 无重复代码
- ✅ 清晰的模块组织
- ✅ 保持向后兼容
- ✅ 现代化的代码结构

---

## 下一步

**立即创建分析脚本查看依赖情况**，然后根据结果制定详细的清理计划。

---

*创建时间: 2024-10-17*
*状态: 分析完成，等待执行*

