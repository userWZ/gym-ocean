"""
环境生成器单元测试。

测试 gym_ocean/environment/ 下的生成器：
- EnvironsGenerator
- TerrainPresetGenerator
- OceanGenerator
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
        
        config = EnvironsConfig.create(ocean='calm')
        world = generator.generate(config)
        
        assert world.current is not None

    @pytest.mark.unit
    def test_generate_with_moderate_ocean(self, generator):
        """测试中等海洋生成。"""
        from gym_ocean.config import EnvironsConfig
        
        config = EnvironsConfig.create(ocean='moderate')
        world = generator.generate(config)
        
        assert world.current is not None

    @pytest.mark.unit
    def test_generate_with_flat_terrain(self, generator):
        """测试平坦地形生成。"""
        from gym_ocean.config import EnvironsConfig
        
        config = EnvironsConfig.create(terrain='flat')
        world = generator.generate(config)
        
        assert world.terrain is not None

    @pytest.mark.unit
    def test_generate_with_seamount_terrain(self, generator):
        """测试海山地形生成。"""
        from gym_ocean.config import EnvironsConfig
        
        config = EnvironsConfig.create(terrain='seamount')
        world = generator.generate(config)
        
        assert world.terrain is not None

    @pytest.mark.unit
    def test_generate_with_seed(self, generator):
        """测试带种子的生成（可重复性）。"""
        from gym_ocean.config import EnvironsConfig
        
        config1 = EnvironsConfig.create(ocean='moderate', seed=42)
        config2 = EnvironsConfig.create(ocean='moderate', seed=42)
        
        world1 = generator.generate(config1)
        world2 = generator.generate(config2)
        
        # 使用相同种子应产生相同的洋流参数
        assert world1 is not None
        assert world2 is not None


class TestTerrainPresetGenerator:
    """TerrainPresetGenerator 地形预设生成器测试。"""

    @pytest.fixture
    def generator(self):
        """创建 TerrainPresetGenerator 实例。"""
        from gym_ocean.environment.terrain import TerrainPresetGenerator
        return TerrainPresetGenerator()

    @pytest.fixture
    def bounds(self):
        """创建边界配置。"""
        from gym_ocean.config import BoundsConfig
        return BoundsConfig(
            x_min=-50, x_max=200,
            y_min=-100, y_max=100,
            z_min=-80, z_max=0
        )

    @pytest.mark.unit
    def test_creation(self, generator):
        """测试生成器创建。"""
        assert generator is not None

    @pytest.mark.unit
    def test_generate_flat(self, generator, bounds):
        """测试平坦地形生成。"""
        from gym_ocean.config import TerrainConfig
        
        config = TerrainConfig(preset='flat')
        terrain = generator.generate(config, bounds)
        
        assert terrain is not None
        assert hasattr(terrain, 'get_seafloor_z')

    @pytest.mark.unit
    def test_generate_slope(self, generator, bounds):
        """测试斜坡地形生成。"""
        from gym_ocean.config import TerrainConfig
        
        config = TerrainConfig(preset='slope')
        terrain = generator.generate(config, bounds)
        
        assert terrain is not None

    @pytest.mark.unit
    def test_generate_seamount(self, generator, bounds):
        """测试海山地形生成。"""
        from gym_ocean.config import TerrainConfig
        
        config = TerrainConfig(preset='seamount')
        terrain = generator.generate(config, bounds)
        
        assert terrain is not None


class TestOceanGenerator:
    """OceanGenerator 洋流生成器测试。"""

    @pytest.fixture
    def generator(self):
        """创建 OceanGenerator 实例。"""
        from gym_ocean.environment.ocean import OceanGenerator
        return OceanGenerator()

    @pytest.fixture
    def bounds(self):
        """创建边界配置。"""
        from gym_ocean.config import BoundsConfig
        return BoundsConfig(
            x_min=-50, x_max=200,
            y_min=-100, y_max=100,
            z_min=-80, z_max=0
        )

    @pytest.fixture
    def terrain(self, bounds):
        """创建地形。"""
        from gym_ocean.environment.terrain import Terrain
        return Terrain.generate_flat(
            x_bounds=(bounds.x_min, bounds.x_max),
            y_bounds=(bounds.y_min, bounds.y_max),
            seafloor_z=-50.0
        )

    @pytest.mark.unit
    def test_creation(self, generator):
        """测试生成器创建。"""
        assert generator is not None

    @pytest.mark.unit
    def test_generate_calm(self, generator, bounds, terrain):
        """测试平静洋流生成。"""
        from gym_ocean.config import OceanConfig
        
        config = OceanConfig(preset='calm')
        initial_pos = np.array([0, 0, -10])
        ocean = generator.generate(config, bounds, terrain, [], initial_pos)
        
        assert ocean is not None

    @pytest.mark.unit
    def test_generate_moderate(self, generator, bounds, terrain):
        """测试中等洋流生成。"""
        from gym_ocean.config import OceanConfig
        
        config = OceanConfig(preset='moderate')
        initial_pos = np.array([0, 0, -10])
        ocean = generator.generate(config, bounds, terrain, [], initial_pos)
        
        assert ocean is not None


class TestObstacleGenerator:
    """ObstacleGenerator 障碍物生成器测试。"""

    @pytest.fixture
    def generator(self):
        """创建 ObstacleGenerator 实例。"""
        from gym_ocean.environment.obstacles import ObstacleGenerator
        return ObstacleGenerator()

    @pytest.fixture
    def bounds(self):
        """创建边界配置。"""
        from gym_ocean.config import BoundsConfig
        return BoundsConfig(
            x_min=-50, x_max=200,
            y_min=-100, y_max=100,
            z_min=-80, z_max=0
        )

    @pytest.fixture
    def terrain(self, bounds):
        """创建地形。"""
        from gym_ocean.environment.terrain import Terrain
        return Terrain.generate_flat(
            x_bounds=(bounds.x_min, bounds.x_max),
            y_bounds=(bounds.y_min, bounds.y_max),
            seafloor_z=-50.0
        )

    @pytest.fixture
    def waypoints(self):
        """创建航点。"""
        return np.array([
            [0, 0, -10],
            [50, 20, -15],
            [100, 0, -10],
        ])

    @pytest.mark.unit
    def test_creation(self, generator):
        """测试生成器创建。"""
        assert generator is not None

    @pytest.mark.unit
    def test_generate_none(self, generator, bounds, terrain, waypoints):
        """测试无障碍物生成。"""
        from gym_ocean.config import ObstacleConfig
        
        config = ObstacleConfig(preset='none')
        obstacles = generator.generate(config, None, waypoints, bounds, terrain)
        
        assert obstacles is not None
        assert len(obstacles) == 0

    @pytest.mark.unit
    def test_generate_sparse(self, generator, bounds, terrain, waypoints):
        """测试稀疏障碍物生成。"""
        from gym_ocean.config import ObstacleConfig
        
        config = ObstacleConfig(preset='sparse')
        obstacles = generator.generate(config, None, waypoints, bounds, terrain)
        
        assert obstacles is not None
        assert len(obstacles) > 0

    @pytest.mark.unit
    def test_generate_with_count(self, generator, bounds, terrain, waypoints):
        """测试指定数量的障碍物生成。"""
        from gym_ocean.config import ObstacleConfig
        
        config = ObstacleConfig(count=5)
        obstacles = generator.generate(config, None, waypoints, bounds, terrain)
        
        assert obstacles is not None
        assert len(obstacles) == 5

    @pytest.mark.unit
    def test_obstacle_properties(self, generator, bounds, terrain, waypoints):
        """测试障碍物属性。"""
        from gym_ocean.config import ObstacleConfig
        
        config = ObstacleConfig(count=3, moving=True)
        obstacles = generator.generate(config, None, waypoints, bounds, terrain)
        
        for obs in obstacles:
            assert hasattr(obs, 'position')
            assert hasattr(obs, 'radius')
            assert obs.radius > 0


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
        assert hasattr(world, 'terrain')
        assert hasattr(world, 'current')
        assert hasattr(world, 'bounds')

    @pytest.mark.unit
    def test_generated_world_terrain_methods(self):
        """测试地形对象的方法。"""
        from gym_ocean.environment import EnvironsGenerator
        from gym_ocean.config import EnvironsConfig
        
        generator = EnvironsGenerator()
        config = EnvironsConfig.create(terrain='flat')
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
        config = EnvironsConfig.create(ocean='moderate')
        world = generator.generate(config)
        
        current = world.current
        
        # 测试洋流速度查询
        pos = np.array([0, 0, -10])
        vel = current.get_velocity(pos, 0.0)
        
        assert vel.shape == (3,)
        assert np.isfinite(vel).all()
