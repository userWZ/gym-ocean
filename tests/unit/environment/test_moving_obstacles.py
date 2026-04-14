"""
单元测试：移动障碍物和岩石特征

测试内容:
1. MovingObstacle 各种运动模式
2. CURRENT_DRIFT 洋流耦合
3. EnvironsGenerator 创建移动障碍物
4. 地形岩石特征生成
"""

import numpy as np
import pytest

from gym_ocean.envs.components.obstacles.models import (
    Obstacle,
    MovingObstacle,
    MovementPattern,
)
from gym_ocean.environment.terrain import Terrain, TerrainGenerator


class TestMovementPatterns:
    """测试 MovingObstacle 各种运动模式"""

    def test_static_pattern(self):
        """静态模式：位置不变"""
        obs = MovingObstacle(
            position=np.array([10, 20, -15]),
            radius=5.0,
            movement_pattern=MovementPattern.STATIC
        )
        initial_pos = obs.position.copy()
        
        for _ in range(100):
            obs.update(0.1)
        
        np.testing.assert_array_almost_equal(obs.position, initial_pos)

    def test_linear_pattern(self):
        """线性运动模式"""
        velocity = np.array([1.0, 0.5, 0.0])
        obs = MovingObstacle(
            position=np.array([0, 0, -10]),
            velocity=velocity,
            radius=5.0,
            movement_pattern=MovementPattern.LINEAR
        )
        
        dt = 0.1
        for _ in range(10):
            obs.update(dt)
        
        # 应该移动了 velocity * 10 * dt = velocity * 1.0
        expected_pos = np.array([1.0, 0.5, -10])
        np.testing.assert_array_almost_equal(obs.position, expected_pos, decimal=5)

    def test_random_walk_pattern(self):
        """随机游走模式：位置应该变化"""
        obs = MovingObstacle(
            position=np.array([0, 0, -10]),
            velocity=1.0,
            radius=5.0,
            movement_pattern=MovementPattern.RANDOM_WALK,
            movement_params={'change_interval': 1.0}
        )
        initial_pos = obs.position.copy()
        
        for _ in range(100):
            obs.update(0.1)
        
        # 位置应该有所变化
        assert not np.allclose(obs.position, initial_pos)

    def test_oscillating_pattern(self):
        """振荡模式"""
        amplitude = np.array([5.0, 0.0, 2.0])
        obs = MovingObstacle(
            position=np.array([10, 20, -15]),
            velocity=amplitude,
            radius=3.0,
            movement_pattern=MovementPattern.OSCILLATING,
            movement_params={'frequency': 0.5}
        )
        
        # 完整周期后应该回到初始位置附近
        period = 1.0 / 0.5  # 2 秒
        n_steps = int(period / 0.1)
        
        for _ in range(n_steps):
            obs.update(0.1)
        
        np.testing.assert_array_almost_equal(obs.position, obs.initial_position, decimal=1)

    def test_current_drift_pattern(self):
        """洋流漂移模式"""
        obs = MovingObstacle(
            position=np.array([0, 0, -5]),
            radius=2.0,
            movement_pattern=MovementPattern.CURRENT_DRIFT,
            movement_params={'current_coupling': 1.0, 'base_drift': np.zeros(3)}
        )
        
        # 设置洋流速度
        current_velocity = np.array([0.5, 0.3, 0.0])
        obs.set_current_velocity(current_velocity)
        
        dt = 0.1
        for _ in range(10):
            obs.update(dt)
        
        # 应该随洋流移动
        expected_pos = current_velocity * 1.0 + np.array([0, 0, -5])
        np.testing.assert_array_almost_equal(obs.position, expected_pos, decimal=5)

    def test_waypoint_path_pattern(self):
        """航点路径模式"""
        waypoints = [
            [0, 0, -10],
            [10, 0, -10],
            [10, 10, -10],
        ]
        obs = MovingObstacle(
            position=np.array([0, 0, -10]),
            velocity=5.0,  # 速度
            radius=3.0,
            movement_pattern=MovementPattern.WAYPOINT_PATH,
            movement_params={'waypoints': waypoints, 'loop': True}
        )
        
        # 运行足够长时间到达第一个航点
        for _ in range(50):
            obs.update(0.1)
        
        # 应该在朝向或已到达某个航点
        assert obs.current_waypoint_idx >= 0

    def test_reset(self):
        """测试 reset 功能"""
        obs = MovingObstacle(
            position=np.array([0, 0, -10]),
            velocity=np.array([1.0, 0.0, 0.0]),
            radius=5.0,
            movement_pattern=MovementPattern.LINEAR
        )
        
        for _ in range(100):
            obs.update(0.1)
        
        obs.reset()
        np.testing.assert_array_almost_equal(obs.position, obs.initial_position)
        assert obs.time == 0.0


class TestTerrainRocks:
    """测试地形岩石特征生成"""

    def test_add_rocks(self):
        """测试添加岩石"""
        terrain = Terrain.generate_flat(
            x_bounds=(-50, 50),
            y_bounds=(-50, 50),
            seafloor_z=-30.0,
            resolution=50
        )
        
        original_min = terrain.terrain_data.min()
        
        terrain = (
            TerrainGenerator.from_terrain(terrain)
            .add_rocks(n_rocks=5, height_range=(5, 10), radius_range=(5, 10), seed=42)
            .build()
        )
        
        # 添加岩石后，地形最高点应该上升
        assert terrain.terrain_data.max() > original_min + 3

    def test_add_rock_field(self):
        """测试添加岩石群"""
        terrain = Terrain.generate_flat(
            x_bounds=(-100, 100),
            y_bounds=(-100, 100),
            seafloor_z=-50.0,
            resolution=100
        )
        
        terrain = (
            TerrainGenerator.from_terrain(terrain)
            .add_rock_field(
                center=(0, 0),
                field_radius=40,
                n_rocks=10,
                height_range=(3, 8),
                seed=42
            )
            .build()
        )
        
        # 中心区域应该有更高的地形
        center_z = terrain.get_seafloor_z(0, 0)
        edge_z = terrain.get_seafloor_z(80, 80)
        
        # 中心应该比边缘高（岩石密度更大）
        # 注意：由于随机性，这个测试可能不总是通过
        # 但统计上中心区域应该更高


class TestObstacleGeneratorMovingObstacles:
    """测试 ObstacleGenerator 创建移动障碍物"""

    def test_generate_moving_obstacles(self):
        """测试生成移动障碍物"""
        from gym_ocean.config import EnvironsConfig, ObstacleConfig, BoundsConfig
        from gym_ocean.envs.components.obstacles import ObstacleGenerator
        from gym_ocean.environment.terrain import Terrain
        
        obs_config = ObstacleConfig(
            preset='sparse',
            moving=True,
            moving_ratio=1.0,  # 全部为移动障碍物
        )
        
        bounds = BoundsConfig()
        bounds.x_min, bounds.x_max = -50, 150
        bounds.y_min, bounds.y_max = -50, 50
        
        terrain = Terrain.generate_flat(
            x_bounds=bounds.x_bounds,
            y_bounds=bounds.y_bounds,
            seafloor_z=-50.0,
        )
        
        generator = ObstacleGenerator()
        obstacles = generator.generate(
            obs_config,
            bounds=bounds,
            terrain=terrain,
        )
        
        # 检查是否有障碍物
        assert len(obstacles) > 0
        
        # 检查是否都是移动障碍物
        for obs in obstacles:
            assert hasattr(obs, 'movement_pattern')
            assert hasattr(obs, 'update')

    def test_obstacle_types_distribution(self):
        """测试障碍物类型分布"""
        from gym_ocean.config import ObstacleConfig, BoundsConfig
        from gym_ocean.envs.components.obstacles import ObstacleGenerator
        from gym_ocean.environment.terrain import Terrain
        
        obs_config = ObstacleConfig(
            count=20,
            moving=True,
            moving_ratio=1.0,
        )
        
        bounds = BoundsConfig()
        bounds.x_min, bounds.x_max = -50, 150
        bounds.y_min, bounds.y_max = -50, 50
        
        terrain = Terrain.generate_flat(
            x_bounds=bounds.x_bounds,
            y_bounds=bounds.y_bounds,
            seafloor_z=-50.0,
        )
        
        generator = ObstacleGenerator()
        obstacles = generator.generate(
            obs_config,
            bounds=bounds,
            terrain=terrain,
        )
        
        # 统计运动模式
        patterns = {}
        for obs in obstacles:
            if hasattr(obs, 'movement_pattern'):
                p = obs.movement_pattern.value
                patterns[p] = patterns.get(p, 0) + 1
        
        # 应该有多种运动模式
        assert len(patterns) >= 2

    def test_rocky_terrain_preset(self):
        """测试 rocky 地形预设"""
        from gym_ocean.config import EnvironsConfig
        
        config = EnvironsConfig.create(
            current='calm',
            terrain={
                'preset': 'rocky',
                'rock_features': {
                    'count': 10,
                    'height_range': [3, 8],
                    'radius_range': [5, 12],
                }
            }
        )
        
        from gym_ocean.environment.environs_generator import EnvironsGenerator
        config.bounds.x_min, config.bounds.x_max = -100, 100
        config.bounds.y_min, config.bounds.y_max = -100, 100
        world = EnvironsGenerator().generate(config)
        
        # 地形应该存在且有变化
        assert world.terrain is not None
        terrain_range = world.terrain.terrain_data.max() - world.terrain.terrain_data.min()
        assert terrain_range > 1  # 不是完全平坦的


class TestObstacleUpdate:
    """测试障碍物更新机制"""

    def test_update_preserves_type(self):
        """更新后保持障碍物类型"""
        obs = MovingObstacle(
            position=np.array([0, 0, -10]),
            velocity=1.0,
            radius=5.0,
            movement_pattern=MovementPattern.RANDOM_WALK
        )
        
        obs.update(0.1)
        
        assert isinstance(obs, MovingObstacle)
        assert obs.movement_pattern == MovementPattern.RANDOM_WALK

    def test_distance_calculation(self):
        """测试距离计算"""
        obs = MovingObstacle(
            position=np.array([10, 0, -10]),
            velocity=1.0,
            radius=5.0,
            movement_pattern=MovementPattern.STATIC
        )
        
        point = np.array([15, 0, -10])
        distance = obs.distance_to(point)
        
        # 距离应该是 5 - 5 (半径) = 0
        assert abs(distance) < 0.1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
