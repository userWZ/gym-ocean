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

实现注意：
- FLS 返回原始距离（m），不做 [0,1] 归一化；训练侧统一处理归一化。
- terrain 交点通过离散 ray marching 近似，obstacle 交点通过几何对象的
  ray_intersect() 精确/解析接口计算。
- 如果 terrain 和 obstacle 都命中同一 beam，取最近距离。
"""

from __future__ import annotations

from typing import List, Optional, TYPE_CHECKING

import numpy as np

from ....config import FLSConfig
from .observation_utils import ObsBounds

if TYPE_CHECKING:
    from ....environment.terrain import Terrain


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


class FLS:
    """
    Forward-Looking Sonar simulation.

    Physically-motivated model: fires beams in body-frame directions, finds
    the nearest reflector (terrain heightfield OR obstacle geometry), returns
    range measurements.

    Usage:
        fls = FLS(FLSConfig.combined())
        ranges = fls.scan(vehicle_pos, vehicle_attitude, terrain, obstacles)
        obs = fls.to_observation(ranges)
    """

    def __init__(self, config: Optional[FLSConfig] = None):
        self.config = config or FLSConfig()
        # beam_dirs_body 固定不变，scan 时只需按车辆姿态旋到世界系。
        self._beam_dirs_body = self._compute_beam_directions()
        # ray marching 的采样距离。n_ray_samples 越大，地形交点越准但越慢。
        self._sample_t = np.linspace(
            self.config.min_range, self.config.max_range, self.config.n_ray_samples
        )

    @property
    def n_beams(self) -> int:
        return self.config.n_beams

    @property
    def observation_size(self) -> int:
        return self.config.n_beams

    @property
    def observation_bounds(self) -> ObsBounds:
        """FLS 观测的物理范围 (m)。"""
        return ObsBounds(
            low=np.full(self.n_beams, self.config.min_range, dtype=np.float32),
            high=np.full(self.n_beams, self.config.max_range, dtype=np.float32),
        )

    def _compute_beam_directions(self) -> np.ndarray:
        """
        Compute unit direction vectors for all beams in body frame.

        Convention:
            - World frame: z+ is up (terrain seafloor at z < 0, vehicle at z < 0
              with vehicle.z > seafloor.z; clearance = z_vehicle - z_seafloor).
            - v_fov is depression angle in degrees: v < 0 points downward toward
              the seafloor, v > 0 points upward. So beam dir_z must share v's
              sign, i.e. dir_z = sin(v) (not -sin(v)).
            - h_fov is azimuth fan angle; h=0 points forward along body x.

        Returns:
            (n_beams, 3) array of unit vectors in body frame.
        """
        cfg = self.config
        if cfg.n_beams_h == 1:
            h_angles = np.array([0.0])
        else:
            h_angles = np.linspace(
                -cfg.h_fov / 2, cfg.h_fov / 2, cfg.n_beams_h
            ) * np.pi / 180.0

        if cfg.n_beams_v == 1:
            v_angles = np.array([
                (cfg.v_fov_min + cfg.v_fov_max) / 2 * np.pi / 180.0
            ])
        else:
            v_angles = np.linspace(
                cfg.v_fov_min, cfg.v_fov_max, cfg.n_beams_v
            ) * np.pi / 180.0

        dirs = []
        for h in h_angles:
            for v in v_angles:
                cos_v = np.cos(v)
                # body x 前向，body y 横向，body z 垂向；v 的符号直接决定 beam
                # 是向上还是向下，不能取反。
                dirs.append([np.cos(h) * cos_v, np.sin(h) * cos_v, np.sin(v)])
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
        # 将所有 beam 一次性旋到世界系，后续 terrain/obstacle 检测共用。
        beam_dirs_world = (R @ self._beam_dirs_body.T).T

        ranges = np.full(self.n_beams, self.config.max_range, dtype=np.float64)

        if terrain is not None:
            # terrain 与 obstacle 都是 reflector；取每个 beam 的最小命中距离。
            terrain_ranges = self._cast_terrain(origin, beam_dirs_world, terrain)
            np.minimum(ranges, terrain_ranges, out=ranges)

        if obstacles:
            obstacle_ranges = self._cast_obstacles(origin, beam_dirs_world, obstacles)
            np.minimum(ranges, obstacle_ranges, out=ranges)

        if self.config.noise_std > 0 and np_random is not None:
            # 噪声只在 env 传入 np_random 时启用，确保 reset(seed=) 可复现。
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

        # 一次性展开所有 beam×sample 查询 terrain，高度图接口若支持向量化会更快。
        xs = points[:, :, 0].ravel()
        ys = points[:, :, 1].ravel()
        terrain_z = terrain.get_seafloor_z(xs, ys)
        sample_z = points[:, :, 2].ravel()

        below = (sample_z < terrain_z).reshape(n_beams, -1)

        ranges = np.full(n_beams, self.config.max_range)
        hit_beams = np.any(below, axis=1)
        if np.any(hit_beams):
            # argmax 在 bool 数组上返回第一个 True 的索引，即首次穿过海底的位置。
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
                # 每个障碍物模型负责自己的几何交点；FLS 只做最近距离汇总。
                t = obs.ray_intersect(origin, beam_dirs[i])
                if t is not None and t < ranges[i]:
                    ranges[i] = t

        return ranges

    def to_observation(self, ranges: np.ndarray) -> np.ndarray:
        """返回原始距离 (m) 作为观测向量。"""
        return ranges.astype(np.float32)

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
            (n_beams,) terrain-relative heights in meters (raw 物理量，未归一化)。
            NaN for beams that didn't hit anything.

        约定（2026-06）：环境只输出 raw 物理量，归一化交给训练侧。这里返回
        原始相对高度（米），不再做 ``/50`` 缩放或 clip 到 [-1, 1]。
        """
        R = _Rzyx(*vehicle_attitude)
        beam_dirs_world = (R @ self._beam_dirs_body.T).T
        hit_points = vehicle_position + ranges[:, None] * beam_dirs_world
        relative_z = (hit_points[:, 2] - vehicle_position[2])
        return relative_z.astype(np.float32)

    def reset(self) -> None:
        """Reset sonar state (no internal state currently, placeholder)."""
        pass
