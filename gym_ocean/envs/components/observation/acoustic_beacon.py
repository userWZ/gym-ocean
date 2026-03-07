"""
Acoustic Beacon (USBL-like) sensor simulation.

Models an Ultra-Short Baseline acoustic positioning system that measures
range, azimuth, and elevation from the AUV to a beacon mounted on a
docking station.  Measurements are in the vehicle's body frame, providing
direct heading/pitch error signals suitable for RL observation.

Noise model:
    range   ~ N(0, alpha * range + beta)
    bearing ~ N(0, sigma_bearing)
    outlier ~ Bernoulli(p_outlier) * Uniform(large)

Typical accuracy at short range (<30 m): range ~0.1-0.5 m, bearing ~0.5-2°.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ....utils import ssa, Rzyx


@dataclass
class AcousticBeaconConfig:
    """USBL-like acoustic beacon configuration."""

    # Range noise: std = alpha * range + beta  (meters)
    range_alpha: float = 0.01
    range_beta: float = 0.1

    # Bearing noise std (radians) for both azimuth and elevation
    bearing_std: float = np.deg2rad(1.0)

    # Outlier model: with probability p_outlier, bearing gets a large error
    p_outlier: float = 0.02
    outlier_std: float = np.deg2rad(15.0)

    # Maximum operating range (beyond this, signal is lost)
    max_range: float = 100.0

    # Minimum detectable range
    min_range: float = 0.3

    # Signal quality decay rate (quality = exp(-decay * range))
    quality_decay: float = 0.03

    @classmethod
    def no_noise(cls) -> 'AcousticBeaconConfig':
        """Oracle mode: perfect measurements, no noise."""
        return cls(
            range_alpha=0.0,
            range_beta=0.0,
            bearing_std=0.0,
            p_outlier=0.0,
        )

    @classmethod
    def low_noise(cls) -> 'AcousticBeaconConfig':
        """High-quality USBL in good conditions."""
        return cls(
            range_alpha=0.005,
            range_beta=0.05,
            bearing_std=np.deg2rad(0.5),
            p_outlier=0.01,
            outlier_std=np.deg2rad(8.0),
        )

    @classmethod
    def moderate_noise(cls) -> 'AcousticBeaconConfig':
        """Typical USBL conditions (default)."""
        return cls()

    @classmethod
    def high_noise(cls) -> 'AcousticBeaconConfig':
        """Degraded USBL (multipath-prone environment)."""
        return cls(
            range_alpha=0.02,
            range_beta=0.3,
            bearing_std=np.deg2rad(3.0),
            p_outlier=0.05,
            outlier_std=np.deg2rad(20.0),
        )

    @classmethod
    def from_dict(cls, data: dict) -> 'AcousticBeaconConfig':
        if not data:
            return cls()
        preset = data.pop('preset', None)
        if preset == 'no_noise':
            cfg = cls.no_noise()
        elif preset == 'low_noise':
            cfg = cls.low_noise()
        elif preset == 'high_noise':
            cfg = cls.high_noise()
        else:
            cfg = cls()
        for k, v in data.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


class AcousticBeacon:
    """
    USBL-like acoustic beacon sensor.

    Computes range, azimuth (heading error), and elevation (pitch error) from
    the AUV to a beacon position, all in the vehicle's body frame.  Optionally
    corrupts measurements with distance-dependent Gaussian noise and outliers.

    Usage:
        beacon = AcousticBeacon(AcousticBeaconConfig.no_noise())
        meas = beacon.measure(vehicle_pos, vehicle_attitude, beacon_pos, rng)
        # meas = {'range': ..., 'azimuth': ..., 'elevation': ..., 'quality': ...}
    """

    OBS_DIM = 4  # range, azimuth, elevation, quality

    def __init__(self, config: Optional[AcousticBeaconConfig] = None):
        self.config = config or AcousticBeaconConfig()

    @property
    def observation_size(self) -> int:
        return self.OBS_DIM

    def measure(
        self,
        vehicle_position: np.ndarray,
        vehicle_attitude: np.ndarray,
        beacon_position: np.ndarray,
        np_random: Optional[np.random.Generator] = None,
    ) -> dict:
        """
        Compute a USBL-like measurement from vehicle to beacon.

        Args:
            vehicle_position: [x, y, z] in world frame (NED)
            vehicle_attitude: [roll, pitch, yaw] in radians
            beacon_position:  [x, y, z] of the beacon in world frame (NED)
            np_random: RNG for noise (None → no noise regardless of config)

        Returns:
            dict with keys:
                range     : distance to beacon (meters), normalized to [0, 1]
                azimuth   : horizontal bearing in body frame (radians, [-π, π])
                elevation : vertical bearing in body frame (radians, [-π/2, π/2])
                quality   : signal quality in [0, 1] (1 = close & clear)
                detected  : bool, whether beacon is within operating range
        """
        cfg = self.config
        rel_world = np.asarray(beacon_position) - np.asarray(vehicle_position)
        true_range = float(np.linalg.norm(rel_world))

        if true_range > cfg.max_range or true_range < cfg.min_range:
            return {
                'range': 1.0,
                'azimuth': 0.0,
                'elevation': 0.0,
                'quality': 0.0,
                'detected': False,
            }

        # Transform to body frame
        R = Rzyx(*vehicle_attitude)
        rel_body = R.T @ rel_world

        # True azimuth/elevation in body frame
        horizontal = np.sqrt(rel_body[0]**2 + rel_body[1]**2) + 1e-8
        true_azimuth = np.arctan2(rel_body[1], rel_body[0])
        true_elevation = np.arctan2(-rel_body[2], horizontal)

        # Signal quality
        quality = np.exp(-cfg.quality_decay * true_range)

        # Apply noise
        meas_range = true_range
        meas_azimuth = true_azimuth
        meas_elevation = true_elevation

        if np_random is not None and (cfg.range_alpha > 0 or cfg.range_beta > 0 or cfg.bearing_std > 0):
            range_std = cfg.range_alpha * true_range + cfg.range_beta
            meas_range = true_range + np_random.normal(0, max(range_std, 1e-8))
            meas_range = np.clip(meas_range, cfg.min_range, cfg.max_range)

            az_std = cfg.bearing_std
            el_std = cfg.bearing_std

            # Outlier injection
            if cfg.p_outlier > 0 and np_random.random() < cfg.p_outlier:
                az_std = cfg.outlier_std
                el_std = cfg.outlier_std
                quality *= 0.3

            meas_azimuth = true_azimuth + np_random.normal(0, max(az_std, 1e-8))
            meas_elevation = true_elevation + np_random.normal(0, max(el_std, 1e-8))

        meas_azimuth = ssa(meas_azimuth)
        meas_elevation = float(np.clip(meas_elevation, -np.pi / 2, np.pi / 2))

        return {
            'range': float(np.clip(meas_range / cfg.max_range, 0, 1)),
            'azimuth': float(meas_azimuth),
            'elevation': float(meas_elevation),
            'quality': float(np.clip(quality, 0, 1)),
            'detected': True,
        }

    def measure_to_observation(
        self,
        vehicle_position: np.ndarray,
        vehicle_attitude: np.ndarray,
        beacon_position: np.ndarray,
        np_random: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        Convenience: measure and return as a flat observation vector.

        Returns:
            (4,) array: [range_norm, azimuth_norm, elevation_norm, quality]
            All values in [-1, 1].
        """
        m = self.measure(vehicle_position, vehicle_attitude, beacon_position, np_random)
        return np.array([
            m['range'] * 2 - 1,                # [0,1] → [-1, 1]
            np.clip(m['azimuth'] / np.pi, -1, 1),
            np.clip(m['elevation'] / (np.pi / 2), -1, 1),
            m['quality'] * 2 - 1,              # [0,1] → [-1, 1]
        ], dtype=np.float32)

    def reset(self) -> None:
        """Reset sensor state (placeholder for future stateful filtering)."""
        pass
