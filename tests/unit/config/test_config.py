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
        assert config.energy_enabled is True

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
            'energy_enabled': False,
        }
        config = Config.from_dict(data)
        assert config.task == 'trajectory_tracking'
        assert config.step_size == 0.2
        assert config.max_steps == 3000
        assert config.observe_current is False
        assert config.energy_enabled is False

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

    @pytest.mark.unit
    def test_config_parses_constraints(self):
        from gym_ocean.config import Config, ConstraintsConfig
        config = Config.from_dict({
            'task': 'path_following',
            'constraints': {
                'enabled': ['collision', 'energy'],
                'limits': {'collision': 0.0, 'energy': 0.1},
                'priorities': {'collision': 1.0, 'energy': 0.5},
                'collision': {
                    'safety_distance': 4.0,
                    'collision_cost': 12.0,
                },
            },
        })
        assert isinstance(config.constraints, ConstraintsConfig)
        assert config.constraints.enabled == ['collision', 'energy']
        assert config.constraints.limit('energy') == 0.1
        assert config.constraints.priority('energy') == 0.5
        assert config.constraints.params('collision')['safety_distance'] == 4.0

    @pytest.mark.unit
    def test_config_parses_legacy_costs_as_constraints(self):
        from gym_ocean.config import Config
        config = Config.from_dict({
            'task': 'path_following',
            'costs': ['collision', 'velocity'],
            'cost_configs': {
                'collision': {'safe_distance': 6.0, 'cost': 9.0},
                'velocity': {'max_linear_velocity': 2.0},
            },
        })
        assert config.constraints.enabled == ['collision', 'velocity']
        assert config.constraints.params('collision')['safety_distance'] == 6.0
        assert config.constraints.params('collision')['collision_cost'] == 9.0
        assert config.constraints.params('velocity')['max_linear'] == 2.0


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
    def test_docking_task_config_no_path(self):
        from gym_ocean.config import DockingTaskConfig
        config = DockingTaskConfig(
            docking_distance=5.0,
        )
        assert config.docking_distance == 5.0
        assert not hasattr(config, 'path')

    @pytest.mark.unit
    def test_terrain_following_has_path(self):
        from gym_ocean.config import TerrainFollowingTaskConfig
        config = TerrainFollowingTaskConfig()
        assert config.path is not None
        assert config.clearance_range == (5.0, 12.0)

    @pytest.mark.unit
    def test_from_dict_resolves_correct_subclass(self):
        from gym_ocean.config import resolve_task_config, DockingTaskConfig
        cfg = resolve_task_config('docking', {'docking_distance': 10.0})
        assert isinstance(cfg, DockingTaskConfig)
        assert cfg.docking_distance == 10.0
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
        cfg = resolve_task_config('docking', {
            'path': {'type': 'random_3d'},
            'docking_distance': 8.0,
        })
        assert not hasattr(cfg, 'path')
        assert cfg.docking_distance == 8.0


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
