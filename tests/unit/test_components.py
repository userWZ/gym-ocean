"""
组件模块单元测试。

测试 gym_ocean/envs/components/ 下的各组件：
- EnergyMonitor
- TerminationTracker
- SensorSystem
- ConstraintEvaluator
- PathGenerator
- CollisionDetector
"""

import numpy as np
import pytest


class TestEnergyMonitor:
    """EnergyMonitor 能量监控器测试。"""

    @pytest.fixture
    def energy_monitor(self):
        """创建 EnergyMonitor 实例。"""
        from gym_ocean.envs.components.energy_monitor import EnergyMonitor
        from gym_ocean.config import Config
        
        config = Config(
            energy_enabled=True,
            energy_penalty_coefficient=0.1,
            energy_efficiency_coefficient=0.05
        )
        return EnergyMonitor(config)

    @pytest.mark.unit
    def test_creation(self, energy_monitor):
        """测试能量监控器创建。"""
        assert energy_monitor is not None
        assert energy_monitor.enable_energy_constraint == True
        assert energy_monitor.energy_penalty_coeff == 0.1

    @pytest.mark.unit
    def test_reset(self, energy_monitor):
        """测试能量监控器重置。"""
        energy_monitor.energy_consumption = 100.0
        energy_monitor.total_energy_consumed = 500.0
        energy_monitor.energy_history = [1, 2, 3]
        
        energy_monitor.reset()
        
        assert energy_monitor.energy_consumption == 0.0
        assert energy_monitor.total_energy_consumed == 0.0
        assert energy_monitor.energy_history == []

    @pytest.mark.unit
    def test_compute_power(self, energy_monitor):
        """测试功率计算。"""
        action = np.array([0.8, 0.2, 0.1])
        power = energy_monitor.compute_power_consumption(action)
        
        assert isinstance(power, (int, float))
        assert power >= 0


class TestTerminationTracker:
    """TerminationTracker 终止追踪器测试。"""

    @pytest.fixture
    def tracker(self):
        """创建 TerminationTracker 实例。"""
        from gym_ocean.envs.components.termination_tracker import TerminationTracker
        return TerminationTracker(verbose=False)

    @pytest.mark.unit
    def test_creation(self, tracker):
        """测试终止追踪器创建。"""
        assert tracker is not None

    @pytest.mark.unit
    def test_reset(self, tracker):
        """测试终止追踪器重置。"""
        tracker.reset()
        info = tracker.get_termination_info()
        
        assert info.terminated == False
        assert info.truncated == False

    @pytest.mark.unit
    def test_check_collision(self, tracker):
        """测试碰撞检测。"""
        tracker.reset()
        
        # 模拟碰撞
        state_dict = {'collided': True, 'position': np.array([0, 0, -10])}
        terminated = tracker.check_collision(state_dict)
        
        assert terminated == True

    @pytest.mark.unit
    def test_check_path_deviation(self, tracker):
        """测试路径偏离检测。"""
        tracker.reset()
        
        # 模拟大偏离
        state_dict = {'cross_track_error': 20.0, 'position': np.array([0, 0, -10])}
        truncated = tracker.check_path_deviation(state_dict, max_cross_track_error=15.0)
        
        assert truncated == True

    @pytest.mark.unit
    def test_check_step_limit(self, tracker):
        """测试最大步数检测。"""
        tracker.reset()
        
        # 未超过最大步数
        truncated1 = tracker.check_step_limit(100, 1000)
        assert truncated1 == False
        
        # 重置并测试超过最大步数
        tracker.reset()
        truncated2 = tracker.check_step_limit(1001, 1000)
        assert truncated2 == True

    @pytest.mark.unit
    def test_termination_info(self, tracker):
        """测试终止信息。"""
        tracker.reset()
        info = tracker.get_termination_info()
        
        assert hasattr(info, 'terminated')
        assert hasattr(info, 'truncated')
        assert hasattr(info, 'reason')


class TestTerminationReason:
    """TerminationReason 枚举测试。"""

    @pytest.mark.unit
    def test_reason_properties(self):
        """测试终止原因属性。"""
        from gym_ocean.envs.components.termination_tracker import TerminationReason
        
        # 成功
        assert TerminationReason.SUCCESS.is_success == True
        assert TerminationReason.COLLISION_OBSTACLE.is_success == False
        
        # 碰撞类
        assert TerminationReason.COLLISION_OBSTACLE.is_collision == True
        assert TerminationReason.COLLISION_SEAFLOOR.is_collision == True
        assert TerminationReason.SUCCESS.is_collision == False
        
        # 偏离类
        assert TerminationReason.CROSS_TRACK_EXCEEDED.is_deviation == True
        assert TerminationReason.OUT_OF_BOUNDS.is_deviation == True


class TestSensorSystem:
    """SensorSystem 传感器系统测试。"""

    @pytest.fixture
    def sensor_system(self):
        """创建 SensorSystem 实例。"""
        from gym_ocean.envs.components.sensor_system import SensorSystem
        from gym_ocean.config import Config, SonarConfig
        
        sonar = SonarConfig(
            horizontal_beams=15,
            vertical_beams=15,
            horizontal_span=140.0,
            vertical_span=140.0,
            range=25.0,
            frequency=1.0,
        )
        config = Config(sonar=sonar, step_size=0.1)
        return SensorSystem(config)

    @pytest.mark.unit
    def test_creation(self, sensor_system):
        """测试传感器系统创建。"""
        assert sensor_system is not None
        assert sensor_system.sensor_suite == (15, 15)
        assert sensor_system.sonar_range == 25.0

    @pytest.mark.unit
    def test_reset(self, sensor_system):
        """测试传感器系统重置。"""
        sensor_system.sensor_readings = np.ones((15, 15))
        sensor_system.nearby_obstacles = ['dummy']
        
        sensor_system.reset()
        
        assert np.all(sensor_system.sensor_readings == 0)
        assert sensor_system.nearby_obstacles == []


class TestConstraintEvaluator:
    """ConstraintEvaluator 约束评估器测试。"""

    @pytest.fixture
    def evaluator(self):
        """创建 ConstraintEvaluator 实例。"""
        from gym_ocean.envs.components.constraint_evaluator import ConstraintEvaluator
        from gym_ocean.config import Config
        
        config = Config(energy_enabled=True)
        return ConstraintEvaluator(config)

    @pytest.mark.unit
    def test_creation(self, evaluator):
        """测试约束评估器创建。"""
        assert evaluator is not None
        assert evaluator.safety_distance > 0
        assert evaluator.max_speed > 0

    @pytest.mark.unit
    def test_evaluate_collision_constraint(self, evaluator):
        """测试碰撞约束评估。"""
        # 模拟载具
        class MockVessel:
            position = np.array([0, 0, -10])
        
        vessel = MockVessel()
        
        # 无障碍物
        result = evaluator.evaluate_collision_constraint(vessel, [])
        
        assert 'cost' in result
        assert 'violation' in result
        assert result['cost'] >= 0


class TestPathGenerator:
    """PathGenerator 路径生成器测试。"""

    @pytest.fixture
    def generator(self):
        """创建 PathGenerator 实例。"""
        from gym_ocean.envs.components.path_generator import PathGenerator
        return PathGenerator()

    @pytest.mark.unit
    def test_creation(self, generator):
        """测试路径生成器创建。"""
        assert generator is not None

    @pytest.mark.unit
    def test_generate_random_path(self, generator):
        """测试随机路径生成。"""
        from gym_ocean.config import PathConfig, BoundsConfig
        
        path_config = PathConfig(
            type='random_3d',
            n_waypoints=5,
            depth_range=(-5, -30),
            spread=100.0,
        )
        bounds = BoundsConfig(
            x_min=-50, x_max=200,
            y_min=-100, y_max=100,
            z_min=-50, z_max=0
        )
        
        path, waypoints = generator.generate(path_config, terrain=None, bounds=bounds)
        
        assert path is not None
        assert waypoints is not None
        assert len(waypoints) == 5

    @pytest.mark.unit
    def test_generate_straight_path(self, generator):
        """测试直线路径生成。"""
        from gym_ocean.config import PathConfig, BoundsConfig
        
        path_config = PathConfig(
            type='straight',
            n_waypoints=3,
            depth_range=(-10, -20),
            spread=50.0,
        )
        bounds = BoundsConfig(
            x_min=0, x_max=100,
            y_min=-50, y_max=50,
            z_min=-50, z_max=0
        )
        
        path, waypoints = generator.generate(path_config, terrain=None, bounds=bounds)
        
        assert path is not None
        assert waypoints is not None


class TestCollisionDetectorExtended:
    """CollisionDetector 扩展测试。"""

    @pytest.fixture
    def detector(self):
        """创建 CollisionDetector 实例。"""
        from gym_ocean.envs.components.collision_detector import CollisionDetector
        return CollisionDetector(vehicle_radius=1.5)

    @pytest.mark.unit
    def test_no_collision_with_distant_obstacle(self, detector):
        """测试与远距离障碍物无碰撞。"""
        vehicle_state = np.zeros(12)
        vehicle_state[:3] = [0, 0, -10]  # 位置
        
        class MockObstacle:
            position = np.array([100, 100, -10])
            radius = 5.0
        
        result = detector.check_collisions(vehicle_state, [MockObstacle()])
        assert result['collided'] == False

    @pytest.mark.unit
    def test_collision_with_nearby_obstacle(self, detector):
        """测试与近距离障碍物碰撞。"""
        vehicle_state = np.zeros(12)
        vehicle_state[:3] = [0, 0, -10]  # 位置
        
        class MockObstacle:
            position = np.array([2, 0, -10])  # 距离小于 vehicle_radius + obstacle_radius
            radius = 2.0
        
        result = detector.check_collisions(vehicle_state, [MockObstacle()])
        assert result['collided'] == True
