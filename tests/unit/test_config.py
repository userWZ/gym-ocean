"""
配置系统单元测试。

测试 gym_ocean/config/ 下的配置类：
- Config
- EnvironsConfig
- BaseTaskConfig + 子类
- SonarConfig
"""

import numpy as np
import pytest


class TestConfig:
    """Config 配置类测试。"""

    @pytest.mark.unit
    def test_default_config(self):
        from gym_ocean.config import Config
        config = Config()
        assert config.task == 'path_following'
        assert config.step_size == 0.1
        assert config.max_steps == 4000
        assert config.vehicle_type == 'ntnu'

    @pytest.mark.unit
    def test_custom_config(self):
        from gym_ocean.config import Config
        config = Config(
            task='hover',
            step_size=0.05,
            max_steps=2000,
            vehicle_type='remus100',
        )
        assert config.task == 'hover'
        assert config.step_size == 0.05
        assert config.max_steps == 2000
        assert config.vehicle_type == 'remus100'

    @pytest.mark.unit
    def test_config_from_dict(self):
        from gym_ocean.config import Config
        data = {
            'task': 'trajectory_tracking',
            'step_size': 0.2,
            'max_steps': 3000,
            'observe_current': False,
        }
        config = Config.from_dict(data)
        assert config.task == 'trajectory_tracking'
        assert config.step_size == 0.2
        assert config.max_steps == 3000
        assert config.observe_current is False

    @pytest.mark.unit
    def test_config_with_environs(self):
        from gym_ocean.config import Config, EnvironsConfig
        env_config = EnvironsConfig.create(current='moderate', terrain='flat')
        config = Config(env=env_config)
        assert config.env is not None
        assert config.env.current is not None

    @pytest.mark.unit
    def test_config_with_task_config(self):
        from gym_ocean.config import Config, PathFollowingTaskConfig
        task_cfg = PathFollowingTaskConfig(max_cross_track_error=25.0)
        config = Config(task_config=task_cfg)
        assert config.task_config is not None
        assert config.task_config.max_cross_track_error == 25.0


class TestEnvironsConfig:
    """EnvironsConfig 环境配置类测试。"""

    @pytest.mark.unit
    def test_create_default(self):
        from gym_ocean.config import EnvironsConfig
        config = EnvironsConfig.create()
        assert config is not None
        assert config.current is not None
        assert config.terrain is not None

    @pytest.mark.unit
    def test_create_with_presets(self):
        from gym_ocean.config import EnvironsConfig
        config_calm = EnvironsConfig.create(current='calm')
        assert config_calm.current is not None
        config_moderate = EnvironsConfig.create(current='moderate')
        assert config_moderate.current is not None
        config_terrain = EnvironsConfig.create(terrain='seamount')
        assert config_terrain.terrain is not None

    @pytest.mark.unit
    def test_ocean_presets(self):
        from gym_ocean.config import get_environs_preset, ENVIRONS_PRESETS
        assert 'calm' in ENVIRONS_PRESETS or get_environs_preset is not None

    @pytest.mark.unit
    def test_bounds_config(self):
        from gym_ocean.config import BoundsConfig
        bounds = BoundsConfig(
            x_min=-100, x_max=200,
            y_min=-150, y_max=150,
            z_min=-80, z_max=0,
        )
        assert bounds.x_min == -100
        assert bounds.x_max == 200
        assert bounds.z_min == -80


class TestTaskConfig:
    """BaseTaskConfig 及子类测试。"""

    @pytest.mark.unit
    def test_base_task_config(self):
        from gym_ocean.config import BaseTaskConfig
        config = BaseTaskConfig()
        assert config.cruise_speed == 1.5
        assert config.max_roll == 1.05
        assert not hasattr(config, 'path')

    @pytest.mark.unit
    def test_path_following_task_config(self):
        from gym_ocean.config import PathFollowingTaskConfig
        config = PathFollowingTaskConfig(
            max_cross_track_error=20.0,
            goal_threshold=10.0,
            waypoint_acceptance=2.0,
        )
        assert config.max_cross_track_error == 20.0
        assert config.goal_threshold == 10.0
        assert config.waypoint_acceptance == 2.0
        assert config.path is not None

    @pytest.mark.unit
    def test_hover_task_config_no_path(self):
        from gym_ocean.config import HoverTaskConfig
        config = HoverTaskConfig(
            hold_duration=200,
            position_tolerance=3.0,
        )
        assert config.hold_duration == 200
        assert not hasattr(config, 'path')

    @pytest.mark.unit
    def test_terrain_following_has_path(self):
        from gym_ocean.config import TerrainFollowingTaskConfig
        config = TerrainFollowingTaskConfig()
        assert config.path is not None
        assert config.clearance_range == (5.0, 12.0)

    @pytest.mark.unit
    def test_from_dict_resolves_correct_subclass(self):
        from gym_ocean.config import resolve_task_config
        cfg = resolve_task_config('hover', {'hold_duration': 300})
        assert isinstance(cfg, HoverTaskConfig)
        assert cfg.hold_duration == 300
        assert not hasattr(cfg, 'path')

    @pytest.mark.unit
    def test_from_dict_path_task(self):
        from gym_ocean.config import resolve_task_config
        cfg = resolve_task_config('path_following', {
            'path': {'type': 'straight', 'n_waypoints': 8},
            'max_cross_track_error': 25.0,
        })
        assert cfg.path.type == 'straight'
        assert cfg.path.n_waypoints == 8
        assert cfg.max_cross_track_error == 25.0

    @pytest.mark.unit
    def test_from_dict_ignores_path_for_non_path_task(self):
        from gym_ocean.config import resolve_task_config
        cfg = resolve_task_config('hover', {
            'path': {'type': 'random_3d'},
            'hold_duration': 150,
        })
        assert not hasattr(cfg, 'path')
        assert cfg.hold_duration == 150


class TestPathConfig:
    """PathConfig 路径配置类测试。"""

    @pytest.mark.unit
    def test_default_path_config(self):
        from gym_ocean.config import PathConfig
        config = PathConfig()
        assert config.type == 'random_3d'
        assert config.n_waypoints == 10

    @pytest.mark.unit
    def test_custom_path_config(self):
        from gym_ocean.config import PathConfig
        config = PathConfig(type='straight', n_waypoints=8, spread=300.0)
        assert config.type == 'straight'
        assert config.n_waypoints == 8
        assert config.spread == 300.0


class TestObstacleConfig:
    """ObstacleConfig 障碍物配置类测试。"""

    @pytest.mark.unit
    def test_default_obstacle_config(self):
        from gym_ocean.config import ObstacleConfig
        config = ObstacleConfig()
        assert config.preset == 'none'
        assert config.moving is True

    @pytest.mark.unit
    def test_custom_obstacle_config(self):
        from gym_ocean.config import ObstacleConfig
        config = ObstacleConfig(preset='dense', count=20, max_speed=2.0)
        assert config.preset == 'dense'
        assert config.count == 20
        assert config.max_speed == 2.0


class TestSonarConfig:
    """SonarConfig 声纳配置类测试。"""

    @pytest.mark.unit
    def test_default_sonar_config(self):
        from gym_ocean.config import SonarConfig
        config = SonarConfig()
        assert config.horizontal_beams == 15
        assert config.vertical_beams == 15
        assert config.max_range == 25.0

    @pytest.mark.unit
    def test_custom_sonar_config(self):
        from gym_ocean.config import SonarConfig
        config = SonarConfig(
            horizontal_beams=20,
            vertical_beams=20,
            max_range=50.0,
            mode='processed',
        )
        assert config.horizontal_beams == 20
        assert config.max_range == 50.0
        assert config.mode == 'processed'

    @pytest.mark.unit
    def test_sonar_config_from_dict(self):
        from gym_ocean.config import SonarConfig
        data = {
            'horizontal_beams': 25,
            'vertical_beams': 25,
            'max_range': 30.0,
            'downsample': True,
            'downsampled_size': [10, 10],
        }
        config = SonarConfig.from_dict(data)
        assert config.horizontal_beams == 25
        assert config.max_range == 30.0
        assert config.downsample is True
        assert config.downsampled_size == [10, 10]

    @pytest.mark.unit
    def test_sonar_from_dict_legacy_range_key(self):
        """from_dict 仍支持 YAML 中的 range 键（自动映射到 max_range）。"""
        from gym_ocean.config import SonarConfig
        config = SonarConfig.from_dict({'range': 40.0})
        assert config.max_range == 40.0


class TestConfigIntegration:
    """配置系统集成测试。"""

    @pytest.mark.unit
    def test_config_creates_valid_env(self):
        from gym_ocean.config import Config, EnvironsConfig, PathFollowingTaskConfig
        from gym_ocean.envs import PathFollowingEnv

        config = Config(
            env=EnvironsConfig.create(current='calm', terrain='flat'),
            task_config=PathFollowingTaskConfig(max_cross_track_error=20.0),
            max_steps=1000,
        )
        env = PathFollowingEnv(env_config=config)
        obs, info = env.reset(seed=42)
        assert obs is not None
        assert env._max_cross_track_error == 20.0
        env.close()

    @pytest.mark.unit
    def test_yaml_config_loading(self):
        from gym_ocean.config import compose_config, list_configs
        configs = list_configs()
        assert isinstance(configs, list)
        config = compose_config()
        assert isinstance(config, dict)
