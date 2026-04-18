"""
BlueROV2 Heavy 载具单元测试。
"""

import numpy as np
import pytest

from gym_ocean.vehicles import BlueROV2Heavy, BlueROV2HeavyConfig


def test_bluerov2_initialization():
    """基础属性应初始化成功。"""
    vehicle = BlueROV2Heavy()

    assert vehicle.state.shape == (12,)
    assert vehicle.position.shape == (3,)
    assert vehicle.velocity.shape == (3,)
    assert vehicle.attitude.shape == (3,)
    assert vehicle.angular_velocity.shape == (3,)
    assert vehicle.action_spec["dim"] == 8
    assert vehicle.mass == pytest.approx(13.0)
    assert vehicle.length == pytest.approx(0.457)


def test_bluerov2_reset_with_custom_state():
    """应支持 12 维自定义状态重置。"""
    vehicle = BlueROV2Heavy()
    custom_state = np.array([1.0, 2.0, -3.0, 0.1, -0.2, 0.3, 0.4, 0.0, -0.1, 0.0, 0.1, 0.2])

    state = vehicle.reset(custom_state)

    np.testing.assert_allclose(state, custom_state)
    np.testing.assert_allclose(vehicle.state, custom_state)


def test_bluerov2_validate_action_clips():
    """动作应裁剪到 [-1, 1]。"""
    vehicle = BlueROV2Heavy()
    action = np.array([2.0, -2.0, 0.5, 1.2, -1.5, 0.0, 0.3, -0.8])

    clipped = vehicle.validate_action(action)

    np.testing.assert_allclose(
        clipped,
        np.array([1.0, -1.0, 0.5, 1.0, -1.0, 0.0, 0.3, -0.8]),
    )


def test_bluerov2_allocation_matrix_full_rank():
    """8 推进器布局应具备 6 自由度控制能力。"""
    vehicle = BlueROV2Heavy()
    allocation = vehicle.allocation_matrix

    assert allocation.shape == (6, 8)
    assert np.linalg.matrix_rank(allocation) == 6


def test_bluerov2_step_generates_motion():
    """典型水平推进指令应带来有效运动。"""
    vehicle = BlueROV2Heavy()
    vehicle.reset()

    # 该组合在当前推进器布局下产生正向 surge
    action = np.array([-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    state = vehicle.step(action, dt=0.1)

    assert state.shape == (12,)
    assert np.isfinite(state).all()
    assert np.linalg.norm(vehicle.linear_velocity) > 0.0


def test_bluerov2_current_affects_relative_velocity():
    """海流输入应改变相对速度与状态演化。"""
    vehicle = BlueROV2Heavy()
    vehicle.reset()

    zero_current_state = vehicle.step(np.zeros(8), dt=0.1, current_velocity=np.zeros(6))

    vehicle.reset()
    current = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    current_state = vehicle.step(np.zeros(8), dt=0.1, current_velocity=current)

    assert not np.allclose(zero_current_state, current_state)
    assert vehicle.relative_velocity[0] != pytest.approx(vehicle.linear_velocity[0])


def test_bluerov2_energy_tracking():
    """推进器输出后能耗应累计。"""
    vehicle = BlueROV2Heavy()
    vehicle.reset()
    action = np.array([0.5, -0.5, 0.5, -0.5, 0.2, 0.2, -0.2, -0.2])

    for _ in range(5):
        vehicle.step(action, dt=0.1)

    assert vehicle.power_consumption > 0.0
    assert vehicle.total_energy_consumed > 0.0

    vehicle.reset_energy_tracking()
    assert vehicle.power_consumption == 0.0
    assert vehicle.total_energy_consumed == 0.0


def test_bluerov2_config_from_dict():
    """配置应支持字典覆盖。"""
    cfg = BlueROV2HeavyConfig.from_dict({
        "step_size": 0.05,
        "max_thrust_per_thruster": 18.0,
        "center_of_gravity": [0.0, 0.0, 0.02],
    })

    assert cfg.step_size == pytest.approx(0.05)
    assert cfg.max_thrust_per_thruster == pytest.approx(18.0)
    np.testing.assert_allclose(cfg.center_of_gravity, [0.0, 0.0, 0.02])
