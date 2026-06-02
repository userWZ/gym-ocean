"""
传感器单元测试。

测试覆盖：
1) 各传感器 Config 的 from_dict + preset 机制
2) DVL velocity / altitude / to_observation / observation_size
3) DVLConfig / FLSConfig / USBLConfig 预设工厂
4) FLS / USBL 的 to_observation 接口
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
    assert np.isclose(obs[0], 1.5, atol=0.01)
    assert np.isclose(obs[1], -0.6, atol=0.01)
    assert np.isclose(obs[2], 0.3, atol=0.01)
    assert obs[3] >= 0.0  # altitude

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
# 传感器配置 from_dict + preset 测试
# =====================================================================

@pytest.mark.unit
def test_sensor_configs_from_config_package():
    """三个 Config 均可从 config 包导入。"""
    from gym_ocean.config import FLSConfig, DVLConfig, USBLConfig
    assert FLSConfig.from_dict({}) is not None
    assert DVLConfig.from_dict({}) is not None
    assert USBLConfig.from_dict({}) is not None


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
def test_usbl_from_dict_preset():
    from gym_ocean.envs.components.observation import USBLConfig

    cfg = USBLConfig.from_dict({'preset': 'no_noise'})
    assert cfg.range_alpha == 0.0
    assert cfg.bearing_std == 0.0

    cfg2 = USBLConfig.from_dict({'preset': 'high_noise', 'max_range': 50.0})
    assert cfg2.max_range == pytest.approx(50.0)
    assert cfg2.range_alpha == pytest.approx(0.02)


@pytest.mark.unit
def test_fls_to_observation():
    """FLS.to_observation 返回原始距离。"""
    from gym_ocean.envs.components.observation import FLS, FLSConfig

    fls = FLS(FLSConfig.obstacle_avoidance())
    ranges = np.array([10.0, 20.0, 30.0] * 8, dtype=np.float64)

    obs = fls.to_observation(ranges)
    np.testing.assert_array_almost_equal(obs, ranges.astype(np.float32))
    assert obs.dtype == np.float32


class FlatTerrain:
    """A flat horizontal seafloor at fixed z (NED 项目约定: z 正向上，海底 z<0)."""

    def __init__(self, seafloor_z: float):
        self._seafloor_z = float(seafloor_z)

    def get_seafloor_z(self, x, y):
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 0:
            return self._seafloor_z
        return np.full_like(x_arr, self._seafloor_z)


@pytest.mark.unit
def test_fls_terrain_profile_hits_flat_seafloor():
    """terrain_profile FLS 在平坦海底上方应有下视 beam 命中海底。

    回归保护：之前 `_compute_beam_directions` 用 `-sin(v)`，配合项目 z 正向上的
    坐标约定，让所有 v<0（俯角朝下）的 beam 实际朝上飞走，导致 18 个 beam 全
    返回 max_range（死维），observation 中 FLS 段沦为常数。
    """
    from gym_ocean.envs.components.observation import FLS, FLSConfig

    fls = FLS(FLSConfig.terrain_profile())
    terrain = FlatTerrain(seafloor_z=-50.0)

    # AUV 平飞，离底 8m
    ranges = fls.scan(
        vehicle_position=np.array([0.0, 0.0, -42.0]),
        vehicle_attitude=np.array([0.0, 0.0, 0.0]),
        terrain=terrain,
    )

    assert ranges.shape == (fls.n_beams,)
    assert np.all(np.isfinite(ranges))
    assert np.all(ranges >= fls.config.min_range)
    assert np.all(ranges <= fls.config.max_range)
    # 至少一半 beam 真正命中海底（小于 max_range - 1）
    hits = ranges < fls.config.max_range - 1.0
    assert hits.sum() >= fls.n_beams // 2, (
        f"terrain_profile 朝下 beam 应命中海底，实测 hits={hits.sum()}/{fls.n_beams}, "
        f"ranges={ranges}"
    )

    # 最陡角度（v=-50°）应命中 ≈ 8 / sin(50°) ≈ 10.4m
    cfg = fls.config
    v_min_rad = np.deg2rad(cfg.v_fov_min)
    expected_min = abs(8.0 / np.sin(v_min_rad))
    assert ranges.min() == pytest.approx(expected_min, abs=0.5), (
        f"最短 ray 应该接近 {expected_min:.2f}m，实测 {ranges.min():.2f}m"
    )


@pytest.mark.unit
def test_fls_obstacle_avoidance_beams_split_above_below():
    """obstacle_avoidance preset 的 v_fov 跨越水平面，部分 beam 朝下命中海底。"""
    from gym_ocean.envs.components.observation import FLS, FLSConfig

    fls = FLS(FLSConfig.obstacle_avoidance())
    terrain = FlatTerrain(seafloor_z=-50.0)

    ranges = fls.scan(
        vehicle_position=np.array([0.0, 0.0, -42.0]),
        vehicle_attitude=np.array([0.0, 0.0, 0.0]),
        terrain=terrain,
    ).reshape(fls.config.n_beams_h, fls.config.n_beams_v)

    # v_fov = [-30°, +15°]，n_beams_v=3 → v_angles = [-30°, -7.5°, +15°]
    # v<0 朝下: 应命中海底（< max_range）
    # v>0 朝上: 不应命中海底（= max_range）
    assert (ranges[:, 0] < fls.config.max_range).all(), "v=-30° 朝下应命中海底"
    assert (ranges[:, -1] == fls.config.max_range).all(), "v=+15° 朝上不应命中海底"


@pytest.mark.unit
def test_fls_beam_directions_dir_z_sign_matches_v_angle():
    """beam dir_z 符号必须与 v 角符号一致：v<0 朝下、v>0 朝上。

    这是 FLS 坐标契约的最直接表达，独立于具体 preset。
    """
    from gym_ocean.envs.components.observation import FLS, FLSConfig

    cfg = FLSConfig.combined()
    fls = FLS(cfg)
    dirs = fls._beam_dirs_body  # noqa: SLF001

    v_angles_deg = np.linspace(cfg.v_fov_min, cfg.v_fov_max, cfg.n_beams_v)
    dirs_grid = dirs.reshape(cfg.n_beams_h, cfg.n_beams_v, 3)
    for j, v_deg in enumerate(v_angles_deg):
        dir_z = dirs_grid[:, j, 2]
        if v_deg < 0:
            assert (dir_z < 0).all(), f"v={v_deg}° 应朝下 (dir_z<0)，实测 {dir_z}"
        elif v_deg > 0:
            assert (dir_z > 0).all(), f"v={v_deg}° 应朝上 (dir_z>0)，实测 {dir_z}"


@pytest.mark.unit
def test_usbl_to_observation():
    """USBL.to_observation 返回原始物理值。"""
    from gym_ocean.envs.components.observation import USBL, USBLConfig

    usbl = USBL(USBLConfig.no_noise())
    pos = np.array([0.0, 0.0, -10.0])
    att = np.array([0.0, 0.0, 0.0])
    target = np.array([20.0, 0.0, -10.0])

    obs = usbl.to_observation(pos, att, target)
    assert obs.shape == (4,)
    assert obs.dtype == np.float32
    assert obs[0] > 0.0  # range in meters


@pytest.mark.unit
def test_all_sensors_have_observation_size():
    """三个传感器类都有 observation_size 属性。"""
    from gym_ocean.envs.components.observation import (
        FLS, FLSConfig,
        DVL, DVLConfig,
        USBL, USBLConfig,
    )

    fls = FLS(FLSConfig.obstacle_avoidance())
    dvl = DVL(DVLConfig.navigation())
    usbl = USBL(USBLConfig.no_noise())

    assert isinstance(fls.observation_size, int) and fls.observation_size > 0
    assert isinstance(dvl.observation_size, int) and dvl.observation_size > 0
    assert isinstance(usbl.observation_size, int) and usbl.observation_size > 0
