"""
可视化模块单元测试。

测试 gym_ocean/visualization/ 下的渲染器：
- AUVVisualizer
- MatplotlibRenderer
- VisualizationConfig
"""

import numpy as np
import pytest
import warnings


class _DummyVehicle:
    def __init__(self):
        self.position = np.array([0.0, 0.0, -10.0])
        self.velocity = np.zeros(3)
        self.attitude = np.zeros(3)


class _DummySonarObstacle:
    def __init__(self):
        self.position = np.array([5.0, 0.0, -10.0])
        self.radius = 1.0

    def ray_intersect(self, origin, direction):
        if np.dot(direction, np.array([1.0, 0.0, 0.0])) > 0.99:
            return 4.0
        return None


class _DummyFLSEnv:
    def __init__(self):
        from gym_ocean.envs.components.observation import FLS, FLSConfig

        cfg = FLSConfig(
            n_beams_h=1,
            n_beams_v=1,
            h_fov=0.0,
            v_fov_min=0.0,
            v_fov_max=0.0,
            max_range=10.0,
            min_range=0.1,
            noise_std=0.0,
            n_ray_samples=8,
        )
        self.vehicle = _DummyVehicle()
        self.fls = FLS(cfg)
        self.terrain = None
        self.current = None
        self.obstacles = [_DummySonarObstacle()]
        self.task_name = None


class _DummyWaypointEnv:
    def __init__(self):
        self.vehicle = _DummyVehicle()
        self.task_name = 'waypoint_nav'
        self.waypoints = [
            np.array([0.0, 0.0, -10.0]),
            np.array([120.0, 80.0, -35.0]),
            np.array([160.0, 110.0, -30.0]),
        ]
        self._current_wp_idx = 1


class TestVisualizationConfig:
    """VisualizationConfig 测试。"""

    @pytest.mark.unit
    def test_default_config(self):
        """测试默认可视化配置。"""
        from gym_ocean.visualization.renderers.matplotlib_renderer import VisualizationConfig
        
        config = VisualizationConfig()
        
        assert config.figsize is not None
        assert config.history_length > 0

    @pytest.mark.unit
    def test_custom_config(self):
        """测试自定义可视化配置。"""
        from gym_ocean.visualization.renderers.matplotlib_renderer import VisualizationConfig
        
        config = VisualizationConfig(
            figsize=(20, 15),
            history_length=1000,
        )
        
        assert config.figsize == (20, 15)
        assert config.history_length == 1000


class TestAUVVisualizer:
    """AUVVisualizer 测试。"""

    @pytest.mark.unit
    def test_creation(self):
        """测试可视化器创建。"""
        from gym_ocean.visualization import AUVVisualizer
        
        visualizer = AUVVisualizer()
        
        assert visualizer is not None
        assert visualizer.config is not None

    @pytest.mark.unit
    def test_creation_with_custom_config(self):
        """测试带自定义配置的可视化器创建。"""
        from gym_ocean.visualization import AUVVisualizer
        from gym_ocean.visualization.renderers.matplotlib_renderer import VisualizationConfig
        
        config = VisualizationConfig(figsize=(16, 12), history_length=500)
        visualizer = AUVVisualizer(config=config)
        
        assert visualizer.config.figsize == (16, 12)
        assert visualizer.config.history_length == 500


class TestRendererImports:
    """渲染器导入测试。"""

    @pytest.mark.unit
    def test_matplotlib_renderer_import(self):
        """测试 Matplotlib 渲染器导入。"""
        from gym_ocean.visualization.renderers.matplotlib_renderer import (
            AUVVisualizer,
            VisualizationConfig,
        )
        
        assert AUVVisualizer is not None
        assert VisualizationConfig is not None

    @pytest.mark.unit
    def test_visualization_module_import(self):
        """测试可视化模块导入。"""
        from gym_ocean.visualization import AUVVisualizer
        
        assert AUVVisualizer is not None


class TestVisualizationIntegration:
    """可视化集成测试。"""

    @pytest.mark.integration
    def test_render_with_env(self):
        """测试与环境集成的渲染。"""
        from gym_ocean.envs import PathFollowingEnv
        
        # 注意：这个测试需要显示设备
        try:
            env = PathFollowingEnv(render_mode='rgb_array')
            obs, info = env.reset(seed=42)
            
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            frame = env.render()
            
            if frame is not None:
                assert isinstance(frame, np.ndarray)
                assert frame.ndim == 3
                assert frame.shape[2] == 3  # RGB
            
            env.close()
        except Exception as e:
            # 在无头系统上可能失败
            if 'DISPLAY' in str(e) or 'display' in str(e).lower():
                pytest.skip("Headless system - skipping render test")
            else:
                raise


class TestFLSVisualization:
    """FLS 可视化回归测试。"""

    @pytest.mark.unit
    def test_matplotlib_fls_beams_draw_hits(self):
        """Matplotlib FLS 波束应使用当前 fls 模块并画出命中点。"""
        import matplotlib.pyplot as plt
        from gym_ocean.visualization.plots.scene import draw_fls_beams_3d

        env = _DummyFLSEnv()
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        draw_fls_beams_3d(ax, env)

        assert len(ax.collections) > 0
        plt.close(fig)

    @pytest.mark.unit
    def test_pyvista_fls_actors_are_added(self):
        """PyVista off-screen 渲染应创建 FLS actor。"""
        from gym_ocean.visualization.renderers.pyvista_renderer import HAS_PYVISTA, PyVistaRenderer

        if not HAS_PYVISTA:
            pytest.skip("PyVista 未安装")

        env = _DummyFLSEnv()
        renderer = PyVistaRenderer(
            render_mode='rgb_array',
            off_screen=True,
            show_current=False,
            show_vortex=False,
            show_trajectory=False,
        )

        try:
            renderer.update(env)
            frame = renderer.render(env)

            assert isinstance(frame, np.ndarray)
            assert frame.ndim == 3
            assert len(renderer.fls_actors) > 0
        finally:
            renderer.close()


class TestVisualizationRegressions:
    """可视化注意点回归测试。"""

    @pytest.mark.unit
    def test_control_history_without_aux_inputs_has_no_empty_legend_warning(self):
        """三维以内动作不应触发空 legend warning。"""
        import matplotlib.pyplot as plt
        from gym_ocean.visualization.plots.state_plots import plot_control_history

        data = {
            'time': np.arange(5, dtype=float),
            'action': np.zeros((5, 3)),
        }

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fig = plot_control_history(data)

        assert not any('No artists with labels found' in str(w.message) for w in caught)
        plt.close(fig)

    @pytest.mark.unit
    def test_trajectory_frame_includes_path_waypoints(self):
        """3D 轨迹图取景应包含 waypoint，不只按实际轨迹缩放。"""
        import matplotlib.pyplot as plt
        from gym_ocean.visualization.plots.trajectory import plot_trajectory_3d

        data = {
            'position': np.array(
                [
                    [0.0, 0.0, -10.0],
                    [1.0, 1.0, -10.5],
                ]
            ),
            'path_waypoints': np.array(
                [
                    [0.0, 0.0, -10.0],
                    [120.0, 80.0, -35.0],
                ]
            ),
        }

        fig = plot_trajectory_3d(data)
        ax = fig.axes[0]

        assert ax.get_xlim()[1] >= 120.0
        assert ax.get_ylim()[1] >= 80.0
        zlim = ax.get_zlim()
        assert min(zlim) <= -35.0 <= max(zlim)
        plt.close(fig)

    @pytest.mark.unit
    def test_waypoint_nav_visualizer_uses_public_waypoints(self):
        """WaypointNavEnv 当前使用 waypoints 字段，可视化不能只查旧私有名。"""
        from gym_ocean.visualization.data_history import DataHistory
        from gym_ocean.visualization.tasks.waypoint_nav import WaypointNavVisualizer

        env = _DummyWaypointEnv()
        visualizer = WaypointNavVisualizer()
        history = DataHistory()
        history.set_task_visualizer(visualizer)
        history.update(env, np.zeros(3))

        assert history.path_waypoints is not None
        assert history.path_waypoints.shape == (3, 3)
        assert visualizer.collect_step_data(env, np.zeros(3)) == {
            'current_wp_idx': 1,
            'total_wps': 3,
        }
        assert visualizer.get_info_lines(env) == ['Waypoints: 3', 'Current WP: 1/3']

    @pytest.mark.unit
    def test_pyvista_dynamic_actors_are_reused(self):
        """连续渲染应复用动态 actor，而不是每帧删除重建。"""
        from gym_ocean.visualization.renderers.pyvista_renderer import HAS_PYVISTA, PyVistaRenderer

        if not HAS_PYVISTA:
            pytest.skip("PyVista 未安装")

        env = _DummyFLSEnv()
        renderer = PyVistaRenderer(
            render_mode='rgb_array',
            off_screen=True,
            show_current=False,
            show_vortex=False,
            show_trajectory=True,
        )

        try:
            renderer.update(env)
            renderer.render(env)
            first_auv_actor = renderer.auv_actor
            first_fls_actors = tuple(renderer.fls_actors)

            for i in range(1, 4):
                env.vehicle.position = np.array([float(i), 0.0, -10.0])
                renderer.update(env)
                renderer.render(env)

            first_trajectory_actor = renderer.trajectory_actor

            env.vehicle.position = np.array([4.0, 0.0, -10.0])
            renderer.update(env)
            renderer.render(env)

            assert renderer.auv_actor is first_auv_actor
            assert tuple(renderer.fls_actors) == first_fls_actors
            assert renderer.trajectory_actor is first_trajectory_actor
        finally:
            renderer.close()
