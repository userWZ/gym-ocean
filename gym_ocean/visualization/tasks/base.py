"""
任务可视化基类模块。

定义 TaskVisualizer 抽象基类，所有任务特定可视化器都继承此类。
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from mpl_toolkits.mplot3d import Axes3D

    try:
        import pyvista as pv
    except ImportError:
        pv = None


class TaskVisualizer(ABC):
    """
    任务可视化组件抽象基类。
    
    每个任务环境实现自己的可视化器，负责：
    1. 绘制任务特定的静态元素（目标、路径等）
    2. 收集任务特定的数据（误差、进度等）
    3. 提供任务特有的分析图表
    
    Usage:
        @register('hover')
        class HoverVisualizer(TaskVisualizer):
            @property
            def task_name(self) -> str:
                return 'hover'
            
            def draw_3d_elements(self, ax, env, colors):
                # 绘制目标点
                target = env._target_position
                ax.scatter(*target, ...)
    """
    
    @property
    @abstractmethod
    def task_name(self) -> str:
        """返回任务名称（用于注册和匹配）"""
        pass
    
    # =========================================================================
    # 静态元素绘制 (用于 plot_initial_state)
    # =========================================================================
    
    def draw_3d_elements(
        self, 
        ax: 'Axes3D', 
        env, 
        colors: Dict[str, str]
    ) -> None:
        """
        在 3D 视图中绘制任务特定元素。
        
        Args:
            ax: Matplotlib 3D 坐标轴
            env: 环境实例
            colors: 颜色配置字典
        """
        pass
    
    def draw_2d_elements(
        self, 
        ax: 'Axes', 
        env, 
        colors: Dict[str, str], 
        view: str = 'xy'
    ) -> None:
        """
        在 2D 视图中绘制任务特定元素。
        
        Args:
            ax: Matplotlib 2D 坐标轴
            env: 环境实例
            colors: 颜色配置字典
            view: 视图类型，'xy' (俯视) 或 'xz' (侧视)
        """
        pass
    
    def get_info_lines(self, env) -> List[str]:
        """
        返回任务特定的信息面板文本行。
        
        Args:
            env: 环境实例
            
        Returns:
            要添加到信息面板的文本行列表
        """
        return []
    
    # =========================================================================
    # 动态数据收集 (用于 DataHistory)
    # =========================================================================
    
    def collect_step_data(
        self, 
        env, 
        action: np.ndarray
    ) -> Dict[str, Any]:
        """
        收集每步的任务特定数据。
        
        Args:
            env: 环境实例
            action: 当前动作
            
        Returns:
            任务特定数据字典，将存储在 DataHistory 中
        """
        return {}
    
    def get_error_data(self, env) -> List[float]:
        """
        获取任务的误差数据（用于标准 error_history 图表）。
        
        默认返回 [0, 0, 0]，子类应覆盖以返回实际误差。
        
        Args:
            env: 环境实例
            
        Returns:
            误差数据列表，格式取决于任务类型：
            - 路径跟踪: [cross_track_error, heading_error, pitch_error]
            - 悬停: [position_error, velocity_magnitude, attitude_error]
            - 对接: [distance_error, angle_error, velocity_error]
            等等
        """
        return [0.0, 0.0, 0.0]
    
    def get_error_labels(self) -> List[str]:
        """
        返回误差数据的标签（用于图表标注）。
        
        Returns:
            标签列表，与 get_error_data 返回值对应
        """
        return ['Error 1', 'Error 2', 'Error 3']
    
    # =========================================================================
    # Rollout 结果图表
    # =========================================================================
    
    def get_custom_plot_names(self) -> List[str]:
        """
        返回任务特有图表的名称列表。
        
        Returns:
            图表名称列表，如 ['terrain_clearance', 'sensor_coverage']
        """
        return []
    
    def plot_custom_figure(
        self, 
        name: str, 
        data: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> 'plt.Figure':
        """
        绘制任务特有的图表。
        
        Args:
            name: 图表名称（来自 get_custom_plot_names）
            data: 包含历史数据的字典
            save_path: 可选的保存路径
            
        Returns:
            Matplotlib Figure 对象
        """
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, f"Custom plot '{name}' not implemented", 
                ha='center', va='center', transform=ax.transAxes)
        return fig
    
    def customize_trajectory_plot(
        self, 
        ax: 'Axes3D', 
        data: Dict[str, Any],
        colors: Dict[str, str]
    ) -> None:
        """
        自定义 3D 轨迹图表（添加任务特定元素）。
        
        Args:
            ax: 3D 坐标轴
            data: 历史数据字典
            colors: 颜色配置
        """
        pass
    
    def customize_error_plot(
        self, 
        axes: List['Axes'], 
        data: Dict[str, Any]
    ) -> None:
        """
        自定义误差图表（修改标签、添加参考线等）。
        
        Args:
            axes: 误差图表的坐标轴列表
            data: 历史数据字典
        """
        pass
    
    def get_summary_stats(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        计算任务特定的汇总统计。

        Args:
            data: 历史数据字典

        Returns:
            统计数据字典，如 {'mean_clearance': 5.2, 'min_clearance': 2.1}
        """
        return {}

    # =========================================================================
    # PyVista 3D 渲染 (用于 PyVistaRenderer)
    # =========================================================================

    def add_pyvista_actors(
        self,
        plotter: 'pv.Plotter',
        env,
        colors: Dict[str, str]
    ) -> None:
        """
        在 PyVista 场景中添加任务特定的 3D 元素。

        Args:
            plotter: PyVista Plotter 实例
            env: 环境实例
            colors: 颜色配置字典
        """
        pass

    def update_pyvista_actors(
        self,
        plotter: 'pv.Plotter',
        env,
        actors: Dict[str, Any],
        colors: Dict[str, str]
    ) -> Dict[str, Any]:
        """
        更新 PyVista 场景中的动态元素。

        Args:
            plotter: PyVista Plotter 实例
            env: 环境实例
            actors: 当前演员字典，包含已添加的 actor 引用
            colors: 颜色配置字典

        Returns:
            更新后的演员字典
        """
        return actors

    def get_pyvista_actor_names(self) -> List[str]:
        """
        返回此任务可视化器管理的 PyVista actor 名称列表。

        Returns:
            Actor 名称列表，用于动态更新时识别和管理
        """
        return []
