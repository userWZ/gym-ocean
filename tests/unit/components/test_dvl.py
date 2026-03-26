"""
传感器单元测试。

测试覆盖：
1) BaseSensorConfig 统一 from_dict + preset 机制
2) DVL velocity / altitude / to_observation / observation_size
3) DVLConfig / FLSConfig / AcousticBeaconConfig 预设工厂
4) FLS / AcousticBeacon 的 to_observation 统一接口
"""

from __future__ import annotations

import numpy as np
import pytest


class MockVessel:
    def __init__(self, relative_velocity: np.ndarray, position: np.ndarray):
        self.relative_velocity = np.asarray(relative_velocity, dtype=float)
        self.position = np.asarray(position, dtype=float)


class MockTerrain:
    def __init__(self, seafloor_z: float):
        self._seafloor_z = float(seafloor_z)

    def get_seafloor_z(self, x: float, y: float) -> float:
        return self._seafloor_z


@pytest.mark.unit
def test_dvl_velocity_no_noise():
    from gym_ocean.envs.components.observation import DVL, DVLConfig

    cfg = DVLConfig.no_noise()
    dvl = DVL(cfg)
    dvl.reset(seed=123)

    vessel = MockVessel(
        relative_velocity=np.array([1.2, -0.3, 0.05]),
        position=np.array([0.0, 0.0, -10.0]),
    )
    v_meas = dvl.measure_velocity(vessel)

    np.testing.assert_allclose(v_meas, vessel.relative_velocity[:3].astype(np.float32), atol=1e-7)
    assert v_meas.dtype == np.float32


@pytest.mark.unit
def test_dvl_altitude_no_noise():
    from gym_ocean.envs.components.observation import DVL, DVLConfig

    cfg = DVLConfig.no_noise()
    dvl = DVL(cfg)
    dvl.reset(seed=0)

    vessel = MockVessel(
        relative_velocity=np.zeros(3),
        position=np.array([10.0, -20.0, -5.0]),
    )
    terrain = MockTerrain(seafloor_z=-10.0)

    alt = dvl.measure_altitude(vessel, terrain)
    assert alt == pytest.approx(5.0, abs=1e-6)


@pytest.mark.unit
def test_dvl_no_altitude_when_disabled():
    """include_altitude=False 时 altitude 返回 0.0，但 velocity 正常。"""
    from gym_ocean.envs.components.observation import DVL, DVLConfig

    cfg = DVLConfig(include_altitude=False, velocity_noise_std=0.0)
    dvl = DVL(cfg)
    dvl.reset(seed=0)

    vessel = MockVessel(
        relative_velocity=np.array([1.0, 2.0, 3.0]),
        position=np.array([0.0, 0.0, -5.0]),
    )
    terrain = MockTerrain(seafloor_z=-10.0)

    v = dvl.measure_velocity(vessel)
    alt = dvl.measure_altitude(vessel, terrain)
    assert not np.allclose(v, np.zeros(3))
    assert alt == 0.0


@pytest.mark.unit
def test_dvl_noise_is_finite_and_reasonable():
    from gym_ocean.envs.components.observation import DVL, DVLConfig

    cfg = DVLConfig(velocity_noise_std=0.05, include_altitude=True, altitude_noise_std=0.2)
    dvl = DVL(cfg)
    dvl.reset(seed=42)

    vessel = MockVessel(
        relative_velocity=np.array([0.5, -0.2, 0.1]),
        position=np.array([0.0, 0.0, -15.0]),
    )
    terrain = MockTerrain(seafloor_z=-20.0)
    true_alt = 5.0

    v = dvl.measure_velocity(vessel)
    alt = dvl.measure_altitude(vessel, terrain)

    assert np.isfinite(v).all()
    assert np.isfinite(alt)

    assert np.all(np.abs(v - vessel.relative_velocity[:3]) <= 5.0 * cfg.velocity_noise_std + 1e-6)
    assert 0.0 <= alt <= true_alt + 5.0 * cfg.altitude_noise_std + 1e-6


@pytest.mark.unit
def test_dvl_presets():
    from gym_ocean.envs.components.observation import DVLConfig

    nav = DVLConfig.navigation()
    assert nav.velocity_noise_std == pytest.approx(0.02)
    assert nav.include_altitude is True

    vo = DVLConfig.velocity_only()
    assert vo.include_altitude is False

    hn = DVLConfig.high_noise()
    assert hn.velocity_noise_std > nav.velocity_noise_std


@pytest.mark.unit
def test_dvl_from_dict():
    from gym_ocean.envs.components.observation import DVLConfig

    cfg = DVLConfig.from_dict({'preset': 'navigation', 'velocity_noise_std': 0.05})
    assert cfg.velocity_noise_std == pytest.approx(0.05)
    assert cfg.include_altitude is True

    cfg2 = DVLConfig.from_dict({'preset': 'velocity_only'})
    assert cfg2.include_altitude is False

    cfg3 = DVLConfig.from_dict({})
    assert cfg3.include_altitude is True


@pytest.mark.unit
def test_dvl_observation_size():
    from gym_ocean.envs.components.observation import DVL, DVLConfig

    dvl_full = DVL(DVLConfig.navigation())
    assert dvl_full.observation_size == 4

    dvl_vel = DVL(DVLConfig.velocity_only())
    assert dvl_vel.observation_size == 3


@pytest.mark.unit
def test_dvl_to_observation():
    from gym_ocean.envs.components.observation import DVL, DVLConfig

    dvl = DVL(DVLConfig.no_noise())
    dvl.reset(seed=0)

    vessel = MockVessel(
        relative_velocity=np.array([1.5, -0.6, 0.3]),
        position=np.array([0.0, 0.0, -10.0]),
    )
    terrain = MockTerrain(seafloor_z=-30.0)

    obs = dvl.to_observation(vessel, terrain)
    assert obs.shape == (4,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert np.all(obs >= -1.0) and np.all(obs <= 1.0)

    dvl_vel = DVL(DVLConfig.velocity_only())
    dvl_vel.reset(seed=0)
    obs_vel = dvl_vel.to_observation(vessel)
    assert obs_vel.shape == (3,)


@pytest.mark.unit
def test_dvl_altitude_none_terrain():
    """terrain=None 时 altitude 应返回 0.0 而非报错。"""
    from gym_ocean.envs.components.observation import DVL, DVLConfig

    dvl = DVL(DVLConfig.navigation())
    dvl.reset(seed=0)

    vessel = MockVessel(
        relative_velocity=np.array([1.0, 0.0, 0.0]),
        position=np.array([0.0, 0.0, -10.0]),
    )
    alt = dvl.measure_altitude(vessel, terrain=None)
    assert alt == 0.0


# =====================================================================
# BaseSensorConfig 统一机制测试
# =====================================================================

@pytest.mark.unit
def test_base_sensor_config_inheritance():
    """三个 Config 都继承自 BaseSensorConfig。"""
    from gym_ocean.envs.components.observation import (
        BaseSensorConfig, FLSConfig, DVLConfig, AcousticBeaconConfig,
    )
    assert issubclass(FLSConfig, BaseSensorConfig)
    assert issubclass(DVLConfig, BaseSensorConfig)
    assert issubclass(AcousticBeaconConfig, BaseSensorConfig)


@pytest.mark.unit
def test_fls_from_dict_preset():
    from gym_ocean.envs.components.observation import FLSConfig

    cfg = FLSConfig.from_dict({'preset': 'terrain_profile', 'noise_std': 0.5})
    assert cfg.n_beams_h == 3
    assert cfg.n_beams_v == 6
    assert cfg.noise_std == pytest.approx(0.5)

    cfg2 = FLSConfig.from_dict({'preset': 'obstacle_avoidance'})
    assert cfg2.n_beams_h == 8
    assert cfg2.n_beams_v == 3

    cfg3 = FLSConfig.from_dict({})
    assert cfg3.n_beams_h == 5


@pytest.mark.unit
def test_beacon_from_dict_preset():
    from gym_ocean.envs.components.observation import AcousticBeaconConfig

    cfg = AcousticBeaconConfig.from_dict({'preset': 'no_noise'})
    assert cfg.range_alpha == 0.0
    assert cfg.bearing_std == 0.0

    cfg2 = AcousticBeaconConfig.from_dict({'preset': 'high_noise', 'max_range': 50.0})
    assert cfg2.max_range == pytest.approx(50.0)
    assert cfg2.range_alpha == pytest.approx(0.02)


@pytest.mark.unit
def test_fls_to_observation():
    """FLS.to_observation 与 ranges_to_distances_normalized 一致。"""
    from gym_ocean.envs.components.observation import ForwardLookingSonar, FLSConfig

    fls = ForwardLookingSonar(FLSConfig.obstacle_avoidance())
    ranges = np.array([10.0, 20.0, 30.0] * 8, dtype=np.float64)

    obs_new = fls.to_observation(ranges)
    obs_old = fls.ranges_to_distances_normalized(ranges)
    np.testing.assert_array_equal(obs_new, obs_old)
    assert obs_new.dtype == np.float32


@pytest.mark.unit
def test_beacon_to_observation():
    """AcousticBeacon.to_observation 与 measure_to_observation 一致。"""
    from gym_ocean.envs.components.observation import AcousticBeacon, AcousticBeaconConfig

    beacon = AcousticBeacon(AcousticBeaconConfig.no_noise())
    pos = np.array([0.0, 0.0, -10.0])
    att = np.array([0.0, 0.0, 0.0])
    target = np.array([20.0, 0.0, -10.0])

    obs_new = beacon.to_observation(pos, att, target)
    obs_old = beacon.measure_to_observation(pos, att, target)
    np.testing.assert_array_equal(obs_new, obs_old)
    assert obs_new.shape == (4,)
    assert obs_new.dtype == np.float32


@pytest.mark.unit
def test_all_sensors_have_observation_size():
    """三个传感器类都有 observation_size 属性。"""
    from gym_ocean.envs.components.observation import (
        ForwardLookingSonar, FLSConfig,
        DVL, DVLConfig,
        AcousticBeacon, AcousticBeaconConfig,
    )

    fls = ForwardLookingSonar(FLSConfig.obstacle_avoidance())
    dvl = DVL(DVLConfig.navigation())
    beacon = AcousticBeacon(AcousticBeaconConfig.no_noise())

    assert isinstance(fls.observation_size, int) and fls.observation_size > 0
    assert isinstance(dvl.observation_size, int) and dvl.observation_size > 0
    assert isinstance(beacon.observation_size, int) and beacon.observation_size > 0
