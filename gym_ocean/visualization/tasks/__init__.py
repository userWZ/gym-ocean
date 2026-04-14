"""
任务可视化器注册表。

提供任务可视化器的注册和获取机制。
"""

from typing import Dict, Type, Optional
from .base import TaskVisualizer

# 任务可视化器注册表
TASK_VISUALIZERS: Dict[str, Type[TaskVisualizer]] = {}


def register(task_name: str):
    """
    装饰器：注册任务可视化器。
    
    Usage:
        @register('hover')
        class HoverVisualizer(TaskVisualizer):
            ...
    """
    def decorator(cls: Type[TaskVisualizer]):
        TASK_VISUALIZERS[task_name] = cls
        return cls
    return decorator


def get_visualizer(task_name: str) -> Optional[TaskVisualizer]:
    """
    获取任务可视化器实例。
    
    Args:
        task_name: 任务名称
        
    Returns:
        TaskVisualizer 实例，如果未注册则返回 None
    """
    cls = TASK_VISUALIZERS.get(task_name)
    if cls is not None:
        return cls()
    return None


def list_visualizers() -> Dict[str, Type[TaskVisualizer]]:
    """
    列出所有已注册的可视化器。
    
    Returns:
        任务名称到可视化器类的映射
    """
    return TASK_VISUALIZERS.copy()


# 导入所有任务可视化器以触发注册
# 注意：这些导入必须在 register 函数定义之后
from .path_following import PathFollowingVisualizer
from .hover import HoverVisualizer
from .docking import DockingVisualizer
from .data_collection import DataCollectionVisualizer
from .trajectory_tracking import TrajectoryTrackingVisualizer
from .terrain_following import TerrainFollowingVisualizer
from .waypoint_nav import WaypointNavVisualizer
from .depth_tracking import DepthTrackingVisualizer


__all__ = [
    'TaskVisualizer',
    'register',
    'get_visualizer',
    'list_visualizers',
    'PathFollowingVisualizer',
    'HoverVisualizer',
    'DockingVisualizer',
    'DataCollectionVisualizer',
    'TrajectoryTrackingVisualizer',
    'TerrainFollowingVisualizer',
    'WaypointNavVisualizer',
    'DepthTrackingVisualizer',
]
