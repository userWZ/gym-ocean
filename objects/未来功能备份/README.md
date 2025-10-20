# 未来功能备份

这些文件当前未在主代码中使用，但保留用于未来功能扩展。

## 📁 文件说明

### terrain.py + terrain.npy
- **功能**: 海底地形模拟
- **用途**: 地形交互、复杂环境建模、地形感知导航
- **何时需要**: 
  - 实现地形避障
  - 地形耦合的洋流模拟
  - 复杂海底环境实验
- **新实现**: 已迁移到 `environment/terrain/seafloor.py`
- **状态**: 数据文件保留，代码已有新版本

### jonswap_wave_current.py
- **功能**: JONSWAP波浪谱模型
- **用途**: 高级海洋物理模拟、波浪扰动、真实海况模拟
- **何时需要**: 添加波浪扰动实验、高级物理仿真
- **新实现**: 已迁移到 `environment/ocean/jonswap_current.py`
- **状态**: 已有重构的类封装版本

### usv_usbl.py
- **功能**: 水面船(USV)和USBL定位系统
- **用途**: 
  - 多车辆协作（USV-AUV）
  - 水下定位系统模拟
  - USBL（超短基线）定位研究
- **何时需要**: 
  - 多AUV协作实验
  - 定位精度研究
  - USV-AUV协同任务
- **新实现**: 待实现到 `vehicles/usv/` 模块
- **状态**: 功能完整，等待未来集成

## 🔄 恢复方法

### 恢复单个文件
```bash
# 复制回objects/目录
cp objects/未来功能备份/<文件名> objects/

# 或移动
mv objects/未来功能备份/<文件名> objects/
```

### 查看文件内容
```bash
# 查看代码
cat objects/未来功能备份/<文件名>

# 查看地形数据
python3 -c "import numpy as np; data = np.load('objects/未来功能备份/terrain.npy'); print(data.shape)"
```

### 在新架构中使用

如果需要这些功能，推荐使用新实现：

```python
# 地形 - 使用新版本
from environment.terrain import Terrain
terrain = Terrain.from_objects_legacy()  # 会自动加载terrain.npy

# JONSWAP洋流 - 使用新版本
from environment.ocean import JONSWAPCurrent
current = JONSWAPCurrent(current_strength=1.0)

# USV/USBL - 暂时使用旧版本
from objects.未来功能备份.usv_usbl import USV, USBL
```

## 📋 迁移状态

| 原文件 | 新位置 | 状态 | 推荐使用 |
|--------|--------|------|----------|
| terrain.py | environment/terrain/seafloor.py | ✅ 已迁移 | 新版本 |
| terrain.npy | 保留在备份，新版本可读取 | ✅ 数据保留 | 任一版本 |
| jonswap_wave_current.py | environment/ocean/jonswap_current.py | ✅ 已迁移 | 新版本 |
| usv_usbl.py | (未来) vehicles/usv/ | 📋 计划中 | 旧版本 |

## ⚠️ 重要提示

1. **数据文件保留**: terrain.npy已备份，新Terrain类可以读取
2. **代码已重构**: terrain和jonswap有更好的新实现
3. **向后兼容**: 可以随时恢复这些文件
4. **无功能损失**: 所有功能在新架构中都有对应实现

## 📅 备份信息

- **备份日期**: 2024-10-17
- **原因**: 当前未在主代码中使用
- **保留理由**: 未来功能可能需要
- **数据完整性**: ✅ 所有文件完整保存

## 🔗 相关文档

- `documents/OBJECTS_CLEANUP_PLAN.md` - 清理计划
- `documents/OBJECTS_REFACTOR_PLAN.md` - 重构计划
- `documents/JONSWAP_INTEGRATION_GUIDE.md` - JONSWAP使用指南
- `environment/terrain/seafloor.py` - 新地形实现
- `environment/ocean/jonswap_current.py` - 新JONSWAP实现

---

*备份完成时间: 2024-10-17*  
*清理负责人: 自动化重构*  
*状态: ✅ 安全备份，可随时恢复*

