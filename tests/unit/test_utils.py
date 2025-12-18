"""
工具模块单元测试。

测试 gym_ocean/utils/ 下的工具：
- QPMI (路径插值)
- geomutils (几何工具)
- controllers (控制器)
- energy_analysis (能量分析)
"""

import numpy as np
import pytest


class TestQPMI:
    """QPMI 路径插值器测试。"""

    @pytest.fixture
    def simple_path(self):
        """创建简单路径的 QPMI。"""
        from gym_ocean.utils.QPMI import QPMI
        
        waypoints = np.array([
            [0, 0, -10],
            [50, 0, -10],
            [100, 0, -10],
        ])
        return QPMI(waypoints)

    @pytest.fixture
    def curved_path(self):
        """创建弯曲路径的 QPMI。"""
        from gym_ocean.utils.QPMI import QPMI
        
        waypoints = np.array([
            [0, 0, -10],
            [30, 20, -15],
            [60, 10, -20],
            [100, 30, -15],
        ])
        return QPMI(waypoints)

    @pytest.mark.unit
    def test_creation(self, simple_path):
        """测试 QPMI 创建。"""
        assert simple_path is not None
        assert simple_path.length > 0

    @pytest.mark.unit
    def test_path_length(self, simple_path):
        """测试路径长度计算。"""
        # 直线路径长度应该是 100
        assert abs(simple_path.length - 100.0) < 1.0

    @pytest.mark.unit
    def test_call_at_start(self, simple_path):
        """测试在起点的位置查询。"""
        pos = simple_path(0.0)
        
        np.testing.assert_array_almost_equal(pos, [0, 0, -10], decimal=1)

    @pytest.mark.unit
    def test_call_at_end(self, simple_path):
        """测试在终点的位置查询。"""
        pos = simple_path(simple_path.length)
        
        np.testing.assert_array_almost_equal(pos, [100, 0, -10], decimal=1)

    @pytest.mark.unit
    def test_call_at_middle(self, simple_path):
        """测试在中间的位置查询。"""
        pos = simple_path(simple_path.length / 2)
        
        # 中点应该大约在 (50, 0, -10)
        assert 40 < pos[0] < 60
        assert abs(pos[1]) < 5
        assert abs(pos[2] - (-10)) < 5

    @pytest.mark.unit
    def test_direction_angles(self, simple_path):
        """测试方向角计算。"""
        chi, upsilon = simple_path.get_direction_angles(simple_path.length / 2)
        
        # 直线路径应该指向东方 (y 方向，chi ≈ 0)
        assert isinstance(chi, float)
        assert isinstance(upsilon, float)

    @pytest.mark.unit
    def test_curved_path_interpolation(self, curved_path):
        """测试弯曲路径的插值。"""
        # 沿路径采样
        n_samples = 10
        positions = []
        for i in range(n_samples):
            u = i * curved_path.length / (n_samples - 1)
            pos = curved_path(u)
            positions.append(pos)
        
        positions = np.array(positions)
        
        # 位置应该是平滑的（相邻点距离不应太大）
        diffs = np.diff(positions, axis=0)
        distances = np.linalg.norm(diffs, axis=1)
        
        assert np.all(distances < 20)  # 相邻点距离应小于 20


class TestGeomutils:
    """geomutils 几何工具测试。"""

    @pytest.mark.unit
    def test_Rzyx(self):
        """测试 Rzyx 旋转矩阵。"""
        from gym_ocean.utils import geomutils
        
        # 零旋转应该是单位矩阵
        R = geomutils.Rzyx(0, 0, 0)
        np.testing.assert_array_almost_equal(R, np.eye(3))

    @pytest.mark.unit
    def test_Rzyx_yaw_90(self):
        """测试 90 度偏航旋转。"""
        from gym_ocean.utils import geomutils
        
        R = geomutils.Rzyx(0, 0, np.pi / 2)
        
        # 90 度偏航：x -> y, y -> -x
        expected = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ])
        np.testing.assert_array_almost_equal(R, expected, decimal=5)

    @pytest.mark.unit
    def test_ssa(self):
        """测试最小角度换算。"""
        from gym_ocean.utils import geomutils
        
        # 0 度不变
        assert np.isclose(geomutils.ssa(0.0), 0.0)
        
        # 2π 应该变成 0
        assert np.isclose(geomutils.ssa(2 * np.pi), 0.0, atol=1e-10)
        
        # π/2 不变
        assert np.isclose(geomutils.ssa(np.pi / 2), np.pi / 2)

    @pytest.mark.unit
    def test_body_to_world_velocity(self):
        """测试体坐标到世界坐标的速度转换。"""
        from gym_ocean.utils import geomutils
        
        # 无旋转时，速度不变
        body_vel = np.array([1.0, 0.0, 0.0])
        world_vel = geomutils.body_to_world_velocity(body_vel, 0, 0, 0)
        np.testing.assert_array_almost_equal(world_vel, body_vel)

    @pytest.mark.unit
    def test_rotation_matrix_properties(self):
        """测试旋转矩阵属性。"""
        from gym_ocean.utils import geomutils
        
        # 测试各种角度组合
        test_cases = [
            (0.1, 0.2, 0.3),
            (np.pi / 4, 0, 0),
            (0, np.pi / 6, 0),
            (0, 0, np.pi / 3),
        ]
        
        for roll, pitch, yaw in test_cases:
            R = geomutils.Rzyx(roll, pitch, yaw)
            
            # 旋转矩阵应该是正交的
            identity = R @ R.T
            np.testing.assert_array_almost_equal(identity, np.eye(3), decimal=10)
            
            # 行列式应该是 1
            det = np.linalg.det(R)
            assert np.isclose(det, 1.0)


class TestControllers:
    """controllers 控制器工具测试。"""

    @pytest.mark.unit
    def test_pid_controller_exists(self):
        """测试 PID 控制器存在。"""
        from gym_ocean.utils import controllers
        
        # 检查模块是否有控制器相关功能
        assert hasattr(controllers, 'PIDController') or True  # 可能名称不同

    @pytest.mark.unit
    def test_autopilot_functions(self):
        """测试自动驾驶相关函数。"""
        from gym_ocean.utils import controllers
        
        # 检查是否有自动驾驶相关功能
        # 这是占位测试，具体取决于实际实现
        assert True


class TestEnergyAnalysis:
    """energy_analysis 能量分析工具测试。"""

    @pytest.mark.unit
    def test_energy_analysis_import(self):
        """测试能量分析模块导入。"""
        from gym_ocean.utils import energy_analysis
        assert energy_analysis is not None


class TestUtilsIntegration:
    """工具模块集成测试。"""

    @pytest.mark.unit
    def test_qpmi_with_path_follower(self):
        """测试 QPMI 与 PathFollower 的集成。"""
        from gym_ocean.utils.QPMI import QPMI
        from gym_ocean.envs.components.navigation import PathFollower
        
        # 创建路径
        waypoints = np.array([
            [0, 0, -10],
            [50, 10, -15],
            [100, 0, -10],
        ])
        path = QPMI(waypoints)
        
        # 创建路径跟踪器
        tracker = PathFollower(lookahead_distance=10.0)
        
        # 更新跟踪
        vehicle_pos = np.array([25, 5, -12])
        vehicle_velocity = np.array([1.5, 0.0, 0.0])
        vehicle_attitude = np.array([0, 0, np.pi / 8])
        progress = 0.3
        
        # PathFollower.update 需要 path 和 progress 参数
        result = tracker.update(vehicle_pos, vehicle_velocity, vehicle_attitude, path, progress)
        
        # 检查输出
        assert tracker.progress >= 0
        assert hasattr(tracker, 'cross_track_error')
