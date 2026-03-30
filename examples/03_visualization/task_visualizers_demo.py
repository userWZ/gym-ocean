"""
任务可视化器插件系统示例

展示 gym-ocean 可视化模块的插件化架构：
1. TaskVisualizer 基类和注册机制
2. 各任务特定可视化器的功能
3. 如何扩展自定义任务可视化器

Usage:
    python task_visualizers_demo.py
"""

from pathlib import Path
import numpy as np


def demo_list_visualizers():
    """列出所有已注册的任务可视化器"""
    from gym_ocean.visualization.tasks import list_visualizers
    
    print("\n[1] 已注册的任务可视化器")
    print("-" * 50)
    
    visualizers = list_visualizers()
    
    for name, cls in visualizers.items():
        print(f"  • {name:20s} -> {cls.__name__}")
    
    print(f"\n  共 {len(visualizers)} 个可视化器")
    return visualizers


def demo_visualizer_interface():
    """展示 TaskVisualizer 接口"""
    from gym_ocean.visualization.tasks import get_visualizer
    
    print("\n[2] TaskVisualizer 接口")
    print("-" * 50)
    
    # 获取路径跟踪可视化器
    viz = get_visualizer('path_following')
    
    print(f"  可视化器: {type(viz).__name__}")
    print(f"  task_name: {viz.task_name}")
    print(f"  error_labels: {viz.get_error_labels()}")
    print(f"  custom_plots: {viz.get_custom_plot_names()}")
    
    # 获取地形跟踪可视化器
    viz = get_visualizer('terrain_following')
    
    print(f"\n  可视化器: {type(viz).__name__}")
    print(f"  task_name: {viz.task_name}")
    print(f"  error_labels: {viz.get_error_labels()}")
    print(f"  custom_plots: {viz.get_custom_plot_names()}")


def demo_error_data_collection():
    """展示任务特定误差数据收集"""
    from gym_ocean.envs import PathFollowingEnv
    from gym_ocean.config import Config
    from gym_ocean.visualization.tasks import get_visualizer
    
    print("\n[3] 任务特定误差数据收集")
    print("-" * 50)
    
    config = Config.from_yaml('path_following/default')
    env = PathFollowingEnv(env_config=config, render_mode=None)
    env.reset(seed=42)
    
    # 获取对应的可视化器
    viz = get_visualizer(env.task_name)
    print(f"  环境任务: {env.task_name}")
    print(f"  可视化器: {type(viz).__name__}")
    
    # 收集几步数据
    print(f"\n  误差数据样本 (labels: {viz.get_error_labels()}):")
    for step in range(5):
        action = np.zeros(env.action_space.shape)
        env.step(action)
        
        errors = viz.get_error_data(env)
        print(f"    step {step}: {[f'{e:.4f}' for e in errors]}")
    
    env.close()


def demo_info_lines():
    """展示任务特定信息面板"""
    from gym_ocean.envs import TerrainFollowingEnv
    from gym_ocean.config import Config
    from gym_ocean.visualization.tasks import get_visualizer
    
    print("\n[4] 任务特定信息面板")
    print("-" * 50)
    
    config = Config.from_yaml('terrain_following/default')
    env = TerrainFollowingEnv(env_config=config, render_mode=None)
    env.reset(seed=42)
    
    viz = get_visualizer(env.task_name)
    info_lines = viz.get_info_lines(env)
    
    print(f"  任务: {env.task_name}")
    print(f"  信息面板内容:")
    for line in info_lines:
        print(f"    {line}")
    
    env.close()


def demo_custom_visualizer():
    """展示如何创建自定义任务可视化器"""
    from gym_ocean.visualization.tasks import TaskVisualizer, register
    
    print("\n[5] 自定义任务可视化器")
    print("-" * 50)
    
    print("  示例代码:")
    print("""
    from gym_ocean.visualization.tasks import TaskVisualizer, register
    
    @register('my_custom_task')
    class MyTaskVisualizer(TaskVisualizer):
        @property
        def task_name(self) -> str:
            return 'my_custom_task'
        
        def draw_3d_elements(self, ax, env, colors):
            # 绘制自定义 3D 元素
            target = env.target_position
            ax.scatter(*target, c='red', s=200, marker='*', label='Target')
        
        def get_error_data(self, env):
            # 返回任务特定误差
            return [env.distance_error, env.angle_error, 0.0]
        
        def get_error_labels(self):
            return ['Distance [m]', 'Angle [rad]', 'N/A']
    """)


def demo_terrain_following_custom_plot():
    """展示地形跟踪任务的自定义图表"""
    from gym_ocean.envs import TerrainFollowingEnv
    from gym_ocean.config import Config
    from gym_ocean.visualization import AUVVisualizer
    import matplotlib.pyplot as plt
    
    print("\n[6] 地形跟踪自定义图表")
    print("-" * 50)
    
    config = Config.from_yaml('terrain_following/default')
    env = TerrainFollowingEnv(env_config=config, render_mode=None)
    env.reset(seed=42)
    
    viz = AUVVisualizer()
    
    # 运行几步收集数据
    for step in range(50):
        action = np.zeros(env.action_space.shape)
        obs, reward, done, truncated, info = env.step(action)
        viz.update(env, action)
        if done or truncated:
            break
    
    print(f"  收集了 {len(viz.history)} 个数据点")
    print(f"  自定义图表: {viz._task_visualizer.get_custom_plot_names()}")
    
    # 绘制自定义图表
    data = viz.history.to_arrays()
    fig = viz._task_visualizer.plot_custom_figure('terrain_clearance_history', data)
    
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    save_path = output_dir / "terrain_clearance_history.png"
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  保存到: {save_path}")
    
    env.close()
    return fig


def main():
    import matplotlib.pyplot as plt
    
    print("=" * 60)
    print("任务可视化器插件系统示例")
    print("=" * 60)
    
    # 1. 列出所有可视化器
    demo_list_visualizers()
    
    # 2. 展示接口
    demo_visualizer_interface()
    
    # 3. 误差数据收集
    demo_error_data_collection()
    
    # 4. 信息面板
    demo_info_lines()
    
    # 5. 自定义可视化器示例代码
    demo_custom_visualizer()
    
    # 6. 自定义图表
    fig = demo_terrain_following_custom_plot()
    
    print("\n" + "=" * 60)
    print("✓ 任务可视化器示例完成!")
    print("=" * 60)
    
    print("\n>>> 显示自定义图表...")
    # plt.show()


if __name__ == "__main__":
    main()
