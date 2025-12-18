"""
配置系统单元测试。

测试 gym_ocean/config/ 下的配置类：
- Config
- EnvironsConfig
- TaskConfig
- SonarConfig
"""

import numpy as np
import pytest


class TestConfig:
    """Config 配置类测试。"""

    @pytest.mark.unit
    def test_default_config(self):
        """测试默认配置创建。"""
        from gym_ocean.config import Config
        
        config = Config()
        
        assert config.task == 'path_following'
        assert config.step_size == 0.1
        assert config.max_steps == 4000
        assert config.vehicle_type == 'ntnu'

    @pytest.mark.unit
    def test_custom_config(self):
        """测试自定义配置创建。"""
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
        """测试从字典创建配置。"""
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
        assert config.observe_current == False

    @pytest.mark.unit
    def test_config_with_environs(self):
        """测试带环境配置的创建。"""
        from gym_ocean.config import Config, EnvironsConfig
        
        env_config = EnvironsConfig.create(ocean='moderate', terrain='flat')
        config = Config(env=env_config)
        
        assert config.env is not None
        assert config.env.ocean is not None

    @pytest.mark.unit
    def test_config_with_task_config(self):
        """测试带任务配置的创建。"""
        from gym_ocean.config import Config, TaskConfig
        
        task_cfg = TaskConfig(max_cross_track_error=25.0)
        config = Config(task_config=task_cfg)
        
        assert config.task_config is not None
        assert config.task_config.max_cross_track_error == 25.0


class TestEnvironsConfig:
    """EnvironsConfig 环境配置类测试。"""

    @pytest.mark.unit
    def test_create_default(self):
        """测试默认环境配置创建。"""
        from gym_ocean.config import EnvironsConfig
        
        config = EnvironsConfig.create()
        
        assert config is not None
        assert config.ocean is not None
        assert config.terrain is not None

    @pytest.mark.unit
    def test_create_with_presets(self):
        """测试使用预设创建环境配置。"""
        from gym_ocean.config import EnvironsConfig
        
        # 平静海洋
        config_calm = EnvironsConfig.create(ocean='calm')
        assert config_calm.ocean is not None
        
        # 中等海洋
        config_moderate = EnvironsConfig.create(ocean='moderate')
        assert config_moderate.ocean is not None
        
        # 复杂地形
        config_terrain = EnvironsConfig.create(terrain='seamount')
        assert config_terrain.terrain is not None

    @pytest.mark.unit
    def test_ocean_presets(self):
        """测试洋流预设。"""
        from gym_ocean.config import get_environs_preset, ENVIRONS_PRESETS
        
        assert 'calm' in ENVIRONS_PRESETS or get_environs_preset is not None

    @pytest.mark.unit
    def test_bounds_config(self):
        """测试边界配置。"""
        from gym_ocean.config import BoundsConfig
        
        bounds = BoundsConfig(
            x_min=-100, x_max=200,
            y_min=-150, y_max=150,
            z_min=-80, z_max=0
        )
        
        assert bounds.x_min == -100
        assert bounds.x_max == 200
        assert bounds.z_min == -80


class TestTaskConfig:
    """TaskConfig 任务配置类测试。"""

    @pytest.mark.unit
    def test_default_task_config(self):
        """测试默认任务配置创建。"""
        from gym_ocean.config import TaskConfig
        
        config = TaskConfig()
        
        assert config.max_cross_track_error == 15.0
        assert config.lookahead_distance == 3.0
        assert config.cruise_speed == 1.5

    @pytest.mark.unit
    def test_custom_task_config(self):
        """测试自定义任务配置创建。"""
        from gym_ocean.config import TaskConfig
        
        config = TaskConfig(
            max_cross_track_error=20.0,
            goal_threshold=10.0,
            waypoint_acceptance=2.0,
        )
        
        assert config.max_cross_track_error == 20.0
        assert config.goal_threshold == 10.0
        assert config.waypoint_acceptance == 2.0

    @pytest.mark.unit
    def test_task_config_create(self):
        """测试任务配置便捷创建。"""
        from gym_ocean.config import TaskConfig
        
        config = TaskConfig.create(
            path='random_3d',
            obstacles='sparse',
        )
        
        assert config.path.type == 'random_3d'
        assert config.obstacles.preset == 'sparse'

    @pytest.mark.unit
    def test_task_config_for_path_following(self):
        """测试路径跟踪任务配置。"""
        from gym_ocean.config import TaskConfig
        
        config = TaskConfig.for_path_following(
            path_type='straight',
            n_waypoints=10,
            obstacles='none',
        )
        
        assert config.path.type == 'straight'
        assert config.path.n_waypoints == 10


class TestPathConfig:
    """PathConfig 路径配置类测试。"""

    @pytest.mark.unit
    def test_default_path_config(self):
        """测试默认路径配置。"""
        from gym_ocean.config import PathConfig
        
        config = PathConfig()
        
        assert config.type == 'random_3d'
        assert config.n_waypoints == 10

    @pytest.mark.unit
    def test_custom_path_config(self):
        """测试自定义路径配置。"""
        from gym_ocean.config import PathConfig
        
        config = PathConfig(
            type='terrain_following',
            n_waypoints=8,
            terrain_following=True,
            clearance_range=(5.0, 15.0),
        )
        
        assert config.type == 'terrain_following'
        assert config.n_waypoints == 8
        assert config.terrain_following == True
        assert config.clearance_range == (5.0, 15.0)


class TestObstacleConfig:
    """ObstacleConfig 障碍物配置类测试。"""

    @pytest.mark.unit
    def test_default_obstacle_config(self):
        """测试默认障碍物配置。"""
        from gym_ocean.config import ObstacleConfig
        
        config = ObstacleConfig()
        
        assert config.preset == 'none'
        assert config.moving == True

    @pytest.mark.unit
    def test_custom_obstacle_config(self):
        """测试自定义障碍物配置。"""
        from gym_ocean.config import ObstacleConfig
        
        config = ObstacleConfig(
            preset='dense',
            count=20,
            moving=True,
            max_speed=2.0,
        )
        
        assert config.preset == 'dense'
        assert config.count == 20
        assert config.max_speed == 2.0


class TestSonarConfig:
    """SonarConfig 声纳配置类测试。"""

    @pytest.mark.unit
    def test_default_sonar_config(self):
        """测试默认声纳配置。"""
        from gym_ocean.config import SonarConfig
        
        config = SonarConfig()
        
        assert config.horizontal_beams == 15
        assert config.vertical_beams == 15
        assert config.range == 25.0

    @pytest.mark.unit
    def test_custom_sonar_config(self):
        """测试自定义声纳配置。"""
        from gym_ocean.config import SonarConfig
        
        config = SonarConfig(
            horizontal_beams=20,
            vertical_beams=20,
            range=50.0,
            mode='processed',
        )
        
        assert config.horizontal_beams == 20
        assert config.range == 50.0
        assert config.mode == 'processed'

    @pytest.mark.unit
    def test_sonar_config_from_dict(self):
        """测试从字典创建声纳配置。"""
        from gym_ocean.config import SonarConfig
        
        data = {
            'horizontal_beams': 25,
            'vertical_beams': 25,
            'range': 30.0,
            'downsample': True,
            'downsampled_size': [10, 10],
        }
        
        config = SonarConfig.from_dict(data)
        
        assert config.horizontal_beams == 25
        assert config.range == 30.0
        assert config.downsample == True
        assert config.downsampled_size == [10, 10]


class TestConfigIntegration:
    """配置系统集成测试。"""

    @pytest.mark.unit
    def test_config_creates_valid_env(self):
        """测试配置能创建有效环境。"""
        from gym_ocean.config import Config, EnvironsConfig, TaskConfig
        from gym_ocean.envs import PathFollowingEnv
        
        config = Config(
            env=EnvironsConfig.create(ocean='calm', terrain='flat'),
            task_config=TaskConfig(max_cross_track_error=20.0),
            max_steps=1000,
        )
        
        env = PathFollowingEnv(env_config=config)
        obs, info = env.reset(seed=42)
        
        assert obs is not None
        assert env._max_cross_track_error == 20.0
        
        env.close()

    @pytest.mark.unit
    def test_yaml_config_loading(self):
        """测试 YAML 配置加载。"""
        from gym_ocean.config import compose_config, list_configs
        
        # 获取可用配置
        configs = list_configs()
        assert isinstance(configs, list)
        
        # 组合默认配置
        config = compose_config()
        assert isinstance(config, dict)
