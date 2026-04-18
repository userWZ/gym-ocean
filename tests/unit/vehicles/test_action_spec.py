"""
Vehicle action_spec 属性的单元测试。

验证各 vehicle 类型返回正确的动作空间元数据，确保 base_env 可以
基于 action_spec 动态构建 action_space。
"""

import numpy as np
import pytest

from gym_ocean.vehicles import create_vehicle
from gym_ocean.vehicles.ntnu import NTNU
from gym_ocean.vehicles.remus100 import Remus100
from gym_ocean.vehicles.tt_auv import TTAUV
from gym_ocean.vehicles.bluerov2 import BlueROV2Heavy


ACTION_SPEC_KEYS = {'dim', 'low', 'high', 'channels', 'auto_channels'}


def _validate_spec(spec: dict) -> None:
    """验证 action_spec 返回值结构完整性。"""
    assert ACTION_SPEC_KEYS.issubset(spec.keys())
    assert isinstance(spec['dim'], int) and spec['dim'] > 0
    assert spec['low'].shape == (spec['dim'],)
    assert spec['high'].shape == (spec['dim'],)
    assert len(spec['channels']) == spec['dim']
    assert all(isinstance(ch, str) for ch in spec['channels'])
    assert all(isinstance(i, int) for i in spec['auto_channels'])
    assert all(0 <= i < spec['dim'] for i in spec['auto_channels'])
    assert (spec['low'] < spec['high']).all()


@pytest.mark.parametrize("vehicle_type", ["ntnu", "remus100", "tt_auv", "bluerov2"])
def test_action_spec_structure(vehicle_type):
    """各 vehicle 的 action_spec 结构应完整。"""
    vehicle = create_vehicle(vehicle_type)
    _validate_spec(vehicle.action_spec)


@pytest.mark.parametrize("vehicle_type", ["ntnu", "remus100", "tt_auv"])
def test_torpedo_action_spec_values(vehicle_type):
    """当前所有鱼雷型 AUV 的 action_spec 应一致：3D, thrust+rudder+elevator。"""
    spec = create_vehicle(vehicle_type).action_spec
    assert spec['dim'] == 3
    np.testing.assert_array_equal(spec['low'], [0.0, -1.0, -1.0])
    np.testing.assert_array_equal(spec['high'], [1.0, 1.0, 1.0])
    assert spec['channels'] == ['thrust', 'rudder', 'elevator']
    assert spec['auto_channels'] == [0]


def test_auto_channels_subset():
    """AUTO 通道索引应为完整通道的子集。"""
    for vtype in ["ntnu", "remus100", "tt_auv", "bluerov2"]:
        spec = create_vehicle(vtype).action_spec
        agent_idx = [i for i in range(spec['dim']) if i not in spec['auto_channels']]
        assert len(agent_idx) == spec['dim'] - len(spec['auto_channels'])
        assert len(agent_idx) > 0, "agent 至少控制一个通道"


def test_spec_low_high_match_validate_action():
    """action_spec 的 low/high 应与 validate_action 的裁剪范围一致。"""
    for vtype in ["ntnu", "remus100", "tt_auv", "bluerov2"]:
        vehicle = create_vehicle(vtype)
        spec = vehicle.action_spec

        below = spec['low'] - 1.0
        above = spec['high'] + 1.0

        clipped_below = vehicle.validate_action(below)
        clipped_above = vehicle.validate_action(above)

        np.testing.assert_array_almost_equal(clipped_below, spec['low'])
        np.testing.assert_array_almost_equal(clipped_above, spec['high'])


def test_bluerov2_action_spec_values():
    """BlueROV2 Heavy 应暴露 8 维对称推进器动作。"""
    spec = create_vehicle("bluerov2").action_spec

    assert spec["dim"] == 8
    np.testing.assert_array_equal(spec["low"], -np.ones(8))
    np.testing.assert_array_equal(spec["high"], np.ones(8))
    assert spec["channels"] == [f"thruster_{i + 1}" for i in range(8)]
    assert spec["auto_channels"] == []
