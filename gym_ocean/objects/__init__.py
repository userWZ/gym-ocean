"""
Objects 模块 - 保留资源文件

注意：旧的组件实现已迁移到新架构：
- auv3d.py → vehicles/auv/
- current3d.py → environment/ocean/
- path3d.py → navigation/
- obstacle3d.py → 环境系统集成
- QPMI.py → navigation/

请使用新架构中的实现。
"""

# 资源文件路径
import os
RESOURCES_DIR = os.path.join(os.path.dirname(__file__), 'resources')

__all__ = ['RESOURCES_DIR']

