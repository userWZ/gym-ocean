import numpy as np
import pytest


class _FlatTerrain:
    def __init__(self, z: float):
        self.z = float(z)

    def get_seafloor_z(self, x, y):
        return np.full_like(np.asarray(x, dtype=float), self.z, dtype=float)


@pytest.mark.unit
def test_negative_vertical_angle_points_toward_seafloor():
    """负俯角应指向更小 z 的海底，并产生负的相对地形剖面。"""
    from gym_ocean.config import FLSConfig
    from gym_ocean.envs.components.observation import FLS

    fls = FLS(
        FLSConfig(
            n_beams_h=1,
            n_beams_v=1,
            h_fov=0.0,
            v_fov_min=-45.0,
            v_fov_max=-45.0,
            min_range=0.1,
            max_range=30.0,
            noise_std=0.0,
            n_ray_samples=300,
        )
    )

    origin = np.array([0.0, 0.0, 0.0])
    attitude = np.zeros(3)
    terrain = _FlatTerrain(z=-10.0)

    ranges = fls.scan(origin, attitude, terrain=terrain, obstacles=None)
    profile = fls.get_terrain_profile_from_ranges(ranges, origin, attitude)

    assert ranges.shape == (1,)
    assert ranges[0] < fls.config.max_range
    assert profile[0] < 0.0
    assert profile[0] == pytest.approx(-10.0 / 50.0, abs=0.03)
