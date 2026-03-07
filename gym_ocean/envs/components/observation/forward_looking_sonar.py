"""
Forward-Looking Sonar (FLS) simulation.

Physically-motivated sonar model that unifies terrain and obstacle detection.
Each beam is a ray cast in a body-frame direction; the return is the distance
to the nearest reflector (seafloor OR obstacle), optionally corrupted by
Gaussian range noise.

Beam layout is defined by horizontal/vertical field-of-view and beam counts.
Depression angle offset lets the sonar point downward (typical for terrain-
following FLS installations).

Typical configurations:
    terrain_following: 3h × 6v beams, 60° h_fov, depression -5°~-50°, range 60m
    obstacle_avoidance: 8h × 3v beams, 120° h_fov, depression -30°~+30°, range 30m
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ....environment.terrain import Terrain


@dataclass
class FLSConfig:
    """Forward-Looking Sonar configuration."""

    n_beams_h: int = 5
    n_beams_v: int = 5
    h_fov: float = 120.0
    v_fov_min: float = -45.0
    v_fov_max: float = 10.0
    max_range: float = 50.0
    min_range: float = 0.5
    noise_std: float = 0.0
    n_ray_samples: int = 50

    @classmethod
    def terrain_profile(cls) -> 'FLSConfig':
        """Preset for terrain following: narrow horizontal, wide vertical depression."""
        return cls(
            n_beams_h=3,
            n_beams_v=6,
            h_fov=60.0,
            v_fov_min=-50.0,
            v_fov_max=-5.0,
            max_range=60.0,
            noise_std=0.2,
            n_ray_samples=60,
        )

    @classmethod
    def obstacle_avoidance(cls) -> 'FLSConfig':
        """Preset for obstacle avoidance: wide horizontal, moderate vertical."""
        return cls(
            n_beams_h=8,
            n_beams_v=3,
            h_fov=120.0,
            v_fov_min=-30.0,
            v_fov_max=15.0,
            max_range=30.0,
            noise_std=0.15,
            n_ray_samples=40,
        )

    @classmethod
    def combined(cls) -> 'FLSConfig':
        """Preset for combined terrain + obstacle: moderate in both axes."""
        return cls(
            n_beams_h=5,
            n_beams_v=5,
            h_fov=90.0,
            v_fov_min=-50.0,
            v_fov_max=10.0,
            max_range=50.0,
            noise_std=0.2,
            n_ray_samples=50,
        )

    @property
    def n_beams(self) -> int:
        return self.n_beams_h * self.n_beams_v

    @classmethod
    def from_dict(cls, data: dict) -> 'FLSConfig':
        if not data:
            return cls()
        preset = data.pop('preset', None)
        if preset == 'terrain_profile':
            cfg = cls.terrain_profile()
        elif preset == 'obstacle_avoidance':
            cfg = cls.obstacle_avoidance()
        elif preset == 'combined':
            cfg = cls.combined()
        else:
            cfg = cls()
        for k, v in data.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


def _Rzyx(phi: float, theta: float, psi: float) -> np.ndarray:
    """Rotation matrix from Euler angles (roll, pitch, yaw) → body-to-world."""
    cphi, sphi = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cpsi, spsi = np.cos(psi), np.sin(psi)
    return np.array([
        [cpsi * cth, cpsi * sth * sphi - spsi * cphi, cpsi * sth * cphi + spsi * sphi],
        [spsi * cth, spsi * sth * sphi + cpsi * cphi, spsi * sth * cphi - cpsi * sphi],
        [-sth,       cth * sphi,                       cth * cphi],
    ])


class ForwardLookingSonar:
    """
    Forward-Looking Sonar simulation.

    Physically-motivated model: fires beams in body-frame directions, finds
    the nearest reflector (terrain heightfield OR obstacle geometry), returns
    range measurements.

    Usage:
        fls = ForwardLookingSonar(FLSConfig.combined())
        ranges = fls.scan(vehicle_pos, vehicle_attitude, terrain, obstacles)
        obs = fls.ranges_to_observation(ranges)
    """

    def __init__(self, config: Optional[FLSConfig] = None):
        self.config = config or FLSConfig()
        self._beam_dirs_body = self._compute_beam_directions()
        self._sample_t = np.linspace(
            self.config.min_range, self.config.max_range, self.config.n_ray_samples
        )

    @property
    def n_beams(self) -> int:
        return self.config.n_beams

    @property
    def observation_size(self) -> int:
        return self.config.n_beams

    def _compute_beam_directions(self) -> np.ndarray:
        """
        Compute unit direction vectors for all beams in body frame.

        Returns:
            (n_beams, 3) array of unit vectors.
        """
        cfg = self.config
        if cfg.n_beams_h == 1:
            h_angles = np.array([0.0])
        else:
            h_angles = np.linspace(
                -cfg.h_fov / 2, cfg.h_fov / 2, cfg.n_beams_h
            ) * np.pi / 180.0

        if cfg.n_beams_v == 1:
            v_angles = np.array([(cfg.v_fov_min + cfg.v_fov_max) / 2])
        else:
            v_angles = np.linspace(
                cfg.v_fov_min, cfg.v_fov_max, cfg.n_beams_v
            ) * np.pi / 180.0

        dirs = []
        for h in h_angles:
            for v in v_angles:
                cos_v = np.cos(v)
                dirs.append([np.cos(h) * cos_v, np.sin(h) * cos_v, -np.sin(v)])
        return np.array(dirs, dtype=np.float64)

    def scan(
        self,
        vehicle_position: np.ndarray,
        vehicle_attitude: np.ndarray,
        terrain: Optional['Terrain'] = None,
        obstacles: Optional[List] = None,
        np_random: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        Execute a sonar scan.

        Args:
            vehicle_position: [x, y, z] in world frame (NED)
            vehicle_attitude: [roll, pitch, yaw]
            terrain: Terrain object (optional)
            obstacles: List of obstacle objects with ray_intersect() (optional)
            np_random: RNG for noise (optional; no noise if None and noise_std > 0)

        Returns:
            ranges: (n_beams,) distance to nearest reflector per beam.
                    max_range if no hit.
        """
        origin = np.asarray(vehicle_position, dtype=np.float64)
        R = _Rzyx(*vehicle_attitude)
        beam_dirs_world = (R @ self._beam_dirs_body.T).T

        ranges = np.full(self.n_beams, self.config.max_range, dtype=np.float64)

        if terrain is not None:
            terrain_ranges = self._cast_terrain(origin, beam_dirs_world, terrain)
            np.minimum(ranges, terrain_ranges, out=ranges)

        if obstacles:
            obstacle_ranges = self._cast_obstacles(origin, beam_dirs_world, obstacles)
            np.minimum(ranges, obstacle_ranges, out=ranges)

        if self.config.noise_std > 0 and np_random is not None:
            noise = np_random.normal(0, self.config.noise_std, size=ranges.shape)
            ranges = np.clip(ranges + noise, self.config.min_range, self.config.max_range)

        return ranges

    def _cast_terrain(
        self,
        origin: np.ndarray,
        beam_dirs: np.ndarray,
        terrain: 'Terrain',
    ) -> np.ndarray:
        """
        Vectorized ray-heightfield intersection via ray marching.

        Samples each beam at discrete distances, checks if sample point
        is below the terrain surface, finds the first penetration.
        """
        n_beams = len(beam_dirs)
        sample_t = self._sample_t

        points = origin[None, None, :] + sample_t[None, :, None] * beam_dirs[:, None, :]

        xs = points[:, :, 0].ravel()
        ys = points[:, :, 1].ravel()
        terrain_z = terrain.get_seafloor_z(xs, ys)
        sample_z = points[:, :, 2].ravel()

        below = (sample_z < terrain_z).reshape(n_beams, -1)

        ranges = np.full(n_beams, self.config.max_range)
        hit_beams = np.any(below, axis=1)
        if np.any(hit_beams):
            first_hit_idx = np.argmax(below[hit_beams], axis=1)
            ranges[hit_beams] = sample_t[first_hit_idx]

        return ranges

    def _cast_obstacles(
        self,
        origin: np.ndarray,
        beam_dirs: np.ndarray,
        obstacles: List,
    ) -> np.ndarray:
        """Analytic ray-geometry intersection for each beam × each obstacle."""
        n_beams = len(beam_dirs)
        ranges = np.full(n_beams, self.config.max_range)

        for obs in obstacles:
            if not hasattr(obs, 'ray_intersect'):
                continue
            for i in range(n_beams):
                t = obs.ray_intersect(origin, beam_dirs[i])
                if t is not None and t < ranges[i]:
                    ranges[i] = t

        return ranges

    def ranges_to_observation(self, ranges: np.ndarray) -> np.ndarray:
        """
        Convert raw ranges to normalized observation [0, 1].

        0 = max_range (no obstacle), 1 = min_range (very close).
        This "closeness" convention matches the existing SensorSystem.
        """
        closeness = 1.0 - np.clip(ranges / self.config.max_range, 0, 1)
        return closeness.astype(np.float32)

    def ranges_to_distances_normalized(self, ranges: np.ndarray) -> np.ndarray:
        """
        Convert raw ranges to normalized distances [0, 1].

        0 = very close, 1 = max_range.
        """
        return np.clip(ranges / self.config.max_range, 0, 1).astype(np.float32)

    def get_terrain_profile_from_ranges(
        self,
        ranges: np.ndarray,
        vehicle_position: np.ndarray,
        vehicle_attitude: np.ndarray,
    ) -> np.ndarray:
        """
        Extract terrain-relative heights from sonar ranges.

        For each beam that hit terrain, compute:
            relative_z = hit_point_z - vehicle_z

        Returns:
            (n_beams,) terrain-relative heights, normalized.
            NaN for beams that didn't hit anything.
        """
        R = _Rzyx(*vehicle_attitude)
        beam_dirs_world = (R @ self._beam_dirs_body.T).T
        hit_points = vehicle_position + ranges[:, None] * beam_dirs_world
        relative_z = (hit_points[:, 2] - vehicle_position[2])
        return np.clip(relative_z / 50.0, -1.0, 1.0).astype(np.float32)

    def reset(self) -> None:
        """Reset sonar state (no internal state currently, placeholder)."""
        pass
