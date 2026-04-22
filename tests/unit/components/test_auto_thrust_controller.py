"""
AutoThrustController 单元测试。

验证泛化后的控制器在不同 auto_channels / full_dim 配置下
能正确扩展 agent 动作。
"""

from types import SimpleNamespace

import numpy as np
import pytest

from gym_ocean.envs.components.auto_thrust_controller import (
    AutoThrustController,
    ThrustControlMode,
)


def _make_vehicle(speed: float = 1.0):
    """构造最小载具桩。"""
    return SimpleNamespace(relative_velocity=np.array([speed, 0.0, 0.0]))


class TestThrustControlMode:
    def test_valid_modes(self):
        assert ThrustControlMode.is_valid('manual')
        assert ThrustControlMode.is_valid('auto')

    def test_invalid_mode(self):
        assert not ThrustControlMode.is_valid('hybrid')


class TestAugmentAction:
    """augment_action 在不同 auto_channels 下的行为。"""

    def test_default_3d_torpedo(self):
        """默认配置（auto_channels=[0], full_dim=3）：2D→3D。"""
        ctrl = AutoThrustController()
        vehicle = _make_vehicle()
        agent_action = np.array([0.3, -0.5], dtype=np.float32)

        full = ctrl.augment_action(agent_action, vehicle)

        assert full.shape == (3,)
        assert full[1] == pytest.approx(0.3)
        assert full[2] == pytest.approx(-0.5)
        assert 0.0 <= full[0] <= 1.0

    def test_wrong_agent_dim_raises(self):
        ctrl = AutoThrustController()
        vehicle = _make_vehicle()
        with pytest.raises(ValueError, match="Expected 2D"):
            ctrl.augment_action(np.array([1.0, 2.0, 3.0]), vehicle)

    def test_6d_single_auto_channel(self):
        """模拟全驱动 AUV，仅 surge（通道 0）自动：5D→6D。"""
        ctrl = AutoThrustController(
            auto_channels=[0],
            full_dim=6,
        )
        vehicle = _make_vehicle()
        agent_action = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32)

        full = ctrl.augment_action(agent_action, vehicle)

        assert full.shape == (6,)
        assert 0.0 <= full[0] <= 1.0
        np.testing.assert_array_almost_equal(full[1:], agent_action)

    def test_6d_multi_auto_channels(self):
        """模拟全驱动 AUV，surge+sway+heave（通道 0,1,2）自动：3D→6D。"""
        ctrl = AutoThrustController(
            auto_channels=[0, 1, 2],
            full_dim=6,
        )
        vehicle = _make_vehicle()
        agent_action = np.array([0.7, -0.8, 0.9], dtype=np.float32)

        full = ctrl.augment_action(agent_action, vehicle)

        assert full.shape == (6,)
        # 自动通道应填入相同的 thrust 值
        thrust = full[0]
        assert 0.0 <= thrust <= 1.0
        assert full[1] == pytest.approx(thrust)
        assert full[2] == pytest.approx(thrust)
        # agent 通道
        np.testing.assert_array_almost_equal(full[3:], agent_action)

    def test_no_auto_channels_passthrough(self):
        """若 vehicle 不声明自动通道，augment_action 应退化为透传。"""
        ctrl = AutoThrustController(auto_channels=[], full_dim=8)
        vehicle = _make_vehicle()
        agent_action = np.linspace(-1.0, 1.0, 8, dtype=np.float32)

        full = ctrl.augment_action(agent_action, vehicle)

        np.testing.assert_array_almost_equal(full, agent_action)


class TestComputeThrust:
    def test_thrust_in_valid_range(self):
        ctrl = AutoThrustController({'cruise_speed': 1.5})
        for speed in [0.0, 0.5, 1.5, 2.5]:
            thrust = ctrl.compute_thrust(_make_vehicle(speed))
            assert 0.0 <= thrust <= 1.0

    def test_cruise_speed_tracking(self):
        """低速时应输出正推力，高速时推力趋近 0。"""
        ctrl = AutoThrustController({'cruise_speed': 1.0})

        slow = ctrl.compute_thrust(_make_vehicle(0.0))
        ctrl.reset()
        fast = ctrl.compute_thrust(_make_vehicle(2.0))

        assert slow > fast


class TestActionSpaceSize:
    def test_default(self):
        assert AutoThrustController().action_space_size == 2

    def test_6d_single_auto(self):
        ctrl = AutoThrustController(auto_channels=[0], full_dim=6)
        assert ctrl.action_space_size == 5

    def test_6d_triple_auto(self):
        ctrl = AutoThrustController(auto_channels=[0, 1, 2], full_dim=6)
        assert ctrl.action_space_size == 3


class TestReset:
    def test_reset_clears_state(self):
        ctrl = AutoThrustController({'cruise_speed': 1.0})
        ctrl.compute_thrust(_make_vehicle(0.5))
        assert ctrl._last_thrust > 0

        ctrl.reset()
        assert ctrl._last_thrust == 0.0
        assert ctrl._last_u_error == 0.0
