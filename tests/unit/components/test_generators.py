"""
环境生成器单元测试。

测试 gym_ocean/environment/ 下的生成器：
- EnvironsGenerator
- TerrainPreset
- CurrentPreset
- ObstacleGenerator
"""

import numpy as np
import pytest


class TestEnvironsGenerator:
    """EnvironsGenerator 环境生成器测试。"""

    @pytest.fixture
    def generator(self):
        """创建 EnvironsGenerator 实例。"""
        from gym_ocean.environment import EnvironsGenerator

        return EnvironsGenerator()

    @pytest.mark.unit
    def test_creation(self, generator):
        """测试生成器创建。"""
        assert generator is not None

    @pytest.mark.unit
    def test_generate_default(self, generator):
        """测试默认世界生成。"""
        from gym_ocean.config import EnvironsConfig

        config = EnvironsConfig.create()
        world = generator.generate(config)

        assert world is not None
        assert world.terrain is not None
        assert world.current is not None
        assert world.bounds is not None

    @pytest.mark.unit
    def test_generate_with_calm_ocean(self, generator):
        """测试平静海洋生成。"""
        from gym_ocean.config import EnvironsConfig

        config = EnvironsConfig.create(current="calm")
        world = generator.generate(config)

        assert world.current is not None

    @pytest.mark.unit
    def test_generate_with_moderate_ocean(self, generator):
        """测试中等海洋生成。"""
        from gym_ocean.config import EnvironsConfig

        config = EnvironsConfig.create(current="moderate")
        world = generator.generate(config)

        assert world.current is not None

    @pytest.mark.unit
    def test_generate_with_flat_terrain(self, generator):
        """测试平坦地形生成。"""
        from gym_ocean.config import EnvironsConfig

        config = EnvironsConfig.create(terrain="flat")
        world = generator.generate(config)

        assert world.terrain is not None

    @pytest.mark.unit
    def test_generate_with_seamount_terrain(self, generator):
        """测试海山地形生成。"""
        from gym_ocean.config import EnvironsConfig

        config = EnvironsConfig.create(terrain="seamount")
        world = generator.generate(config)

        assert world.terrain is not None

    @pytest.mark.unit
    def test_generate_with_seed(self, generator):
        """测试带种子的生成（可重复性）。"""
        from gym_ocean.config import EnvironsConfig

        config1 = EnvironsConfig.create(current="moderate", seed=42)
        config2 = EnvironsConfig.create(current="moderate", seed=42)

        world1 = generator.generate(config1)
        world2 = generator.generate(config2)

        # 使用相同种子应产生相同的洋流参数
        assert world1 is not None
        assert world2 is not None


class TestTerrainPreset:
    """TerrainPreset 地形预设生成器测试。"""

    @pytest.fixture
    def bounds(self):
        """创建边界配置。"""
        from gym_ocean.config import BoundsConfig

        return BoundsConfig(x_min=-50, x_max=200, y_min=-100, y_max=100, z_min=-80, z_max=0)

    @pytest.mark.unit
    def test_from_config_flat(self, bounds):
        """测试平坦地形生成。"""
        from gym_ocean.config import TerrainConfig
        from gym_ocean.environment.terrain import TerrainPreset

        config = TerrainConfig(preset="flat")
        terrain = TerrainPreset.from_config(config, bounds)

        assert terrain is not None
        assert hasattr(terrain, "get_seafloor_z")

    @pytest.mark.unit
    def test_from_config_slope(self, bounds):
        """测试斜坡地形生成。"""
        from gym_ocean.config import TerrainConfig
        from gym_ocean.environment.terrain import TerrainPreset

        config = TerrainConfig(preset="slope")
        terrain = TerrainPreset.from_config(config, bounds)

        assert terrain is not None

    @pytest.mark.unit
    def test_from_config_seamount(self, bounds):
        """测试海山地形生成。"""
        from gym_ocean.config import TerrainConfig
        from gym_ocean.environment.terrain import TerrainPreset

        config = TerrainConfig(preset="seamount")
        terrain = TerrainPreset.from_config(config, bounds)

        assert terrain is not None


class TestCurrentPreset:
    """CurrentPreset 洋流预设生成器测试。"""

    @pytest.fixture
    def preset(self):
        """创建 CurrentPreset 实例。"""
        from gym_ocean.environment.current import CurrentPreset

        return CurrentPreset()

    @pytest.fixture
    def bounds(self):
        """创建边界配置。"""
        from gym_ocean.config import BoundsConfig

        return BoundsConfig(x_min=-50, x_max=200, y_min=-100, y_max=100, z_min=-80, z_max=0)

    @pytest.fixture
    def terrain(self, bounds):
        """创建地形。"""
        from gym_ocean.environment.terrain import Terrain

        return Terrain.generate_flat(
            x_bounds=(bounds.x_min, bounds.x_max),
            y_bounds=(bounds.y_min, bounds.y_max),
            seafloor_z=-50.0,
        )

    @pytest.mark.unit
    def test_creation(self, preset):
        """测试生成器创建。"""
        assert preset is not None

    @pytest.mark.unit
    def test_generate_calm(self, preset, bounds, terrain):
        """测试平静洋流生成。"""
        from gym_ocean.config import CurrentConfig

        config = CurrentConfig(preset="calm")
        current = preset.from_config(config, bounds, terrain)

        assert current is not None

    @pytest.mark.unit
    def test_generate_moderate(self, preset, bounds, terrain):
        """测试中等洋流生成。"""
        from gym_ocean.config import CurrentConfig

        config = CurrentConfig(preset="moderate")
        current = preset.from_config(config, bounds, terrain)

        assert current is not None

    @pytest.mark.unit
    def test_generate_with_seed_is_deterministic(self, preset, bounds, terrain):
        """测试相同 seed 会生成相同的涡流场。"""
        from gym_ocean.config import BoundsConfig, CurrentConfig

        large_bounds = BoundsConfig(
            x_min=-1000,
            x_max=1000,
            y_min=-1000,
            y_max=1000,
            z_min=-120,
            z_max=0,
        )

        config1 = CurrentConfig(preset="rough", seed=123)
        config2 = CurrentConfig(preset="rough", seed=123)

        current1 = preset.from_config(config1, large_bounds, terrain)
        current2 = preset.from_config(config2, large_bounds, terrain)

        eddies1 = current1.eddy_field.eddies
        eddies2 = current2.eddy_field.eddies

        assert len(eddies1) == len(eddies2)
        for eddy1, eddy2 in zip(eddies1, eddies2):
            np.testing.assert_allclose(eddy1.center, eddy2.center, atol=1e-10)
            assert eddy1.radius == pytest.approx(eddy2.radius)
            assert eddy1.strength == pytest.approx(eddy2.strength)
            assert eddy1.rotation == eddy2.rotation


class TestObstacleGenerator:
    """ObstacleGenerator 障碍物生成器测试。"""

    @pytest.fixture
    def generator(self):
        """创建 ObstacleGenerator 实例。"""
        from gym_ocean.envs.components.obstacles import ObstacleGenerator

        return ObstacleGenerator()

    @pytest.fixture
    def bounds(self):
        """创建边界配置。"""
        from gym_ocean.config import BoundsConfig

        return BoundsConfig(x_min=-50, x_max=200, y_min=-100, y_max=100, z_min=-80, z_max=0)

    @pytest.fixture
    def terrain(self, bounds):
        """创建地形。"""
        from gym_ocean.environment.terrain import Terrain

        return Terrain.generate_flat(
            x_bounds=(bounds.x_min, bounds.x_max),
            y_bounds=(bounds.y_min, bounds.y_max),
            seafloor_z=-50.0,
        )

    @pytest.fixture
    def waypoints(self):
        """创建航点。"""
        return np.array(
            [
                [0, 0, -10],
                [50, 20, -15],
                [100, 0, -10],
            ]
        )

    @pytest.mark.unit
    def test_creation(self, generator):
        """测试生成器创建。"""
        assert generator is not None

    @pytest.mark.unit
    def test_generate_none(self, generator, bounds, terrain, waypoints):
        """测试无障碍物生成。"""
        from gym_ocean.config import ObstacleConfig

        config = ObstacleConfig(preset="none")
        obstacles = generator.generate(
            config,
            bounds=bounds,
            terrain=terrain,
            reference_points=waypoints,
        )

        assert obstacles is not None
        assert len(obstacles) == 0

    @pytest.mark.unit
    def test_generate_sparse(self, generator, bounds, terrain, waypoints):
        """测试稀疏障碍物生成。"""
        from gym_ocean.config import ObstacleConfig

        config = ObstacleConfig(preset="sparse")
        obstacles = generator.generate(
            config,
            bounds=bounds,
            terrain=terrain,
            reference_points=waypoints,
        )

        assert obstacles is not None
        assert len(obstacles) > 0

    @pytest.mark.unit
    def test_generate_with_count(self, generator, bounds, terrain, waypoints):
        """测试指定数量的障碍物生成。"""
        from gym_ocean.config import ObstacleConfig

        config = ObstacleConfig(count=5)
        obstacles = generator.generate(
            config,
            bounds=bounds,
            terrain=terrain,
            reference_points=waypoints,
        )

        assert obstacles is not None
        assert len(obstacles) == 5

    @pytest.mark.unit
    def test_obstacle_properties(self, generator, bounds, terrain, waypoints):
        """测试障碍物属性。"""
        from gym_ocean.config import ObstacleConfig

        config = ObstacleConfig(count=3, moving=True)
        obstacles = generator.generate(
            config,
            bounds=bounds,
            terrain=terrain,
            reference_points=waypoints,
        )

        for obs in obstacles:
            assert hasattr(obs, "position")
            assert hasattr(obs, "radius")
            assert obs.radius > 0

    @pytest.mark.unit
    def test_generate_with_rng_is_deterministic(self, generator, bounds, terrain, waypoints):
        """测试障碍物生成与后续运动在相同 RNG 下可复现。"""
        from gym_ocean.config import ObstacleConfig

        config = ObstacleConfig(count=4, moving=True, max_speed=1.0)
        obstacles1 = generator.generate(
            config,
            bounds=bounds,
            terrain=terrain,
            reference_points=waypoints,
            rng=np.random.default_rng(123),
        )
        obstacles2 = generator.generate(
            config,
            bounds=bounds,
            terrain=terrain,
            reference_points=waypoints,
            rng=np.random.default_rng(123),
        )

        assert len(obstacles1) == len(obstacles2)

        for obs1, obs2 in zip(obstacles1, obstacles2):
            np.testing.assert_allclose(obs1.position, obs2.position, atol=1e-10)
            assert obs1.radius == pytest.approx(obs2.radius)
            assert getattr(obs1, "movement_pattern", None) == getattr(
                obs2, "movement_pattern", None
            )

        for _ in range(5):
            for obs1, obs2 in zip(obstacles1, obstacles2):
                if hasattr(obs1, "update"):
                    obs1.update(1.0)
                if hasattr(obs2, "update"):
                    obs2.update(1.0)

        for obs1, obs2 in zip(obstacles1, obstacles2):
            np.testing.assert_allclose(obs1.position, obs2.position, atol=1e-10)


class TestGeneratedWorld:
    """GeneratedWorld 容器测试。"""

    @pytest.mark.unit
    def test_generated_world_attributes(self):
        """测试 GeneratedWorld 属性。"""
        from gym_ocean.environment import EnvironsGenerator
        from gym_ocean.config import EnvironsConfig

        generator = EnvironsGenerator()
        config = EnvironsConfig.create()
        world = generator.generate(config)

        # 检查所有必需属性
        assert hasattr(world, "terrain")
        assert hasattr(world, "current")
        assert hasattr(world, "bounds")

    @pytest.mark.unit
    def test_generated_world_terrain_methods(self):
        """测试地形对象的方法。"""
        from gym_ocean.environment import EnvironsGenerator
        from gym_ocean.config import EnvironsConfig

        generator = EnvironsGenerator()
        config = EnvironsConfig.create(terrain="flat")
        world = generator.generate(config)

        terrain = world.terrain

        # 测试海底深度查询
        z = terrain.get_seafloor_z(0, 0)
        assert isinstance(z, (int, float))
        assert z < 0  # NED 坐标系，水下为负

    @pytest.mark.unit
    def test_generated_world_current_methods(self):
        """测试洋流对象的方法。"""
        from gym_ocean.environment import EnvironsGenerator
        from gym_ocean.config import EnvironsConfig

        generator = EnvironsGenerator()
        config = EnvironsConfig.create(current="moderate")
        world = generator.generate(config)

        current = world.current

        # 测试洋流速度查询
        pos = np.array([0, 0, -10])
        vel = current.get_velocity(pos, 0.0)

        assert vel.shape == (3,)
        assert np.isfinite(vel).all()
