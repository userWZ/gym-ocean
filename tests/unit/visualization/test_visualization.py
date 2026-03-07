"""
可视化模块单元测试。

测试 gym_ocean/visualization/ 下的渲染器：
- AUVVisualizer
- MatplotlibRenderer
- VisualizationConfig
"""

import numpy as np
import pytest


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
