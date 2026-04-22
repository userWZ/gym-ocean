"""Analytic tide field generator used by SWE-PINN smoke experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple

import numpy as np


OMEGA: Dict[str, float] = {
    "M2": 2.0 * np.pi / 12.4206012,
    "S2": 2.0 * np.pi / 12.0,
    "N2": 2.0 * np.pi / 12.65834751,
    "K1": 2.0 * np.pi / 23.93447213,
    "O1": 2.0 * np.pi / 25.81933871,
}


@dataclass
class TidalRegionConfig:
    """Geometry and harmonic configuration for an analytic strait scenario."""

    x_min: float = 0.0
    x_max: float = 20_000.0
    y_min: float = 0.0
    y_max: float = 10_000.0
    H_mean: float = 50.0
    max_velocity: float = 1.2
    n_buoys: int = 5
    seed: int = 42
    constituents: List[str] = field(default_factory=lambda: ["M2", "S2", "K1"])
    buoy_positions: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float64))

    @classmethod
    def make_strait_scenario(
        cls,
        max_velocity: float = 1.2,
        n_buoys: int = 5,
        seed: int = 42,
        constituents: Iterable[str] | None = None,
    ) -> "TidalRegionConfig":
        """Create a deterministic rectangular strait with sparse buoy locations."""
        rng = np.random.default_rng(seed)
        x_min, x_max = 0.0, 20_000.0
        y_min, y_max = 0.0, 10_000.0
        margin_x = 0.12 * (x_max - x_min)
        margin_y = 0.18 * (y_max - y_min)
        buoy_positions = np.column_stack(
            [
                rng.uniform(x_min + margin_x, x_max - margin_x, size=n_buoys),
                rng.uniform(y_min + margin_y, y_max - margin_y, size=n_buoys),
            ]
        )
        return cls(
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            max_velocity=max_velocity,
            n_buoys=n_buoys,
            seed=seed,
            constituents=list(constituents or ["M2", "S2", "K1"]),
            buoy_positions=buoy_positions.astype(np.float64),
        )


class TidalCurrentGenerator:
    """Generate a deterministic, harmonic, depth-averaged 2D tide field."""

    def __init__(
        self,
        config: TidalRegionConfig,
        spatial_variation: bool = True,
        seed: int | None = None,
    ) -> None:
        self.config = config
        self.spatial_variation = spatial_variation
        self.seed = config.seed if seed is None else seed
        self.rng = np.random.default_rng(self.seed)

        n = max(1, len(config.constituents))
        base_weights = np.array([1.0 / (i + 1) for i in range(n)], dtype=np.float64)
        self.weights = base_weights / base_weights.sum()
        self.phase_u = self.rng.uniform(-np.pi, np.pi, size=n)
        self.phase_v = self.rng.uniform(-np.pi, np.pi, size=n)

    def _normalise_xy(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        xn = (x - cfg.x_min) / max(cfg.x_max - cfg.x_min, 1e-9)
        yn = (y - cfg.y_min) / max(cfg.y_max - cfg.y_min, 1e-9)
        return np.clip(xn, 0.0, 1.0), np.clip(yn, 0.0, 1.0)

    def _spatial_modes(self, x: np.ndarray, y: np.ndarray, index: int) -> Tuple[np.ndarray, np.ndarray]:
        if not self.spatial_variation:
            return np.ones_like(x, dtype=np.float64), np.ones_like(y, dtype=np.float64)

        xn, yn = self._normalise_xy(x, y)
        mode = index + 1
        u_mode = 0.75 + 0.25 * np.cos(np.pi * yn) + 0.12 * np.sin(mode * np.pi * xn)
        v_mode = 0.45 * np.sin(np.pi * yn) * (0.6 + 0.4 * np.cos(mode * np.pi * xn))
        return u_mode, v_mode

    def get_velocity(self, x, y, t_h) -> Tuple[np.ndarray, np.ndarray]:
        """Return east/north depth-averaged velocity in m/s."""
        x_arr, y_arr, t_arr = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
            np.asarray(t_h, dtype=np.float64),
        )
        u = np.zeros_like(x_arr, dtype=np.float64)
        v = np.zeros_like(x_arr, dtype=np.float64)

        for i, name in enumerate(self.config.constituents):
            omega = OMEGA.get(name)
            if omega is None:
                raise KeyError(f"Unsupported tidal constituent: {name}")
            amp = self.config.max_velocity * self.weights[i]
            u_mode, v_mode = self._spatial_modes(x_arr, y_arr, i)
            u += amp * u_mode * np.sin(omega * t_arr + self.phase_u[i])
            v += amp * v_mode * np.cos(omega * t_arr + self.phase_v[i])

        return u, v

    def sample_buoys(self, t_array: np.ndarray, noise_std: float = 0.03) -> np.ndarray:
        """Sample all configured buoys at each time as columns x, y, t, u, v."""
        rows = []
        positions = np.asarray(self.config.buoy_positions, dtype=np.float64)
        for t_h in np.asarray(t_array, dtype=np.float64):
            x = positions[:, 0]
            y = positions[:, 1]
            u, v = self.get_velocity(x, y, t_h)
            if noise_std > 0.0:
                u = u + self.rng.normal(0.0, noise_std, size=u.shape)
                v = v + self.rng.normal(0.0, noise_std, size=v.shape)
            rows.append(
                np.column_stack(
                    [x, y, np.full_like(x, t_h, dtype=np.float64), u, v]
                )
            )
        if not rows:
            return np.empty((0, 5), dtype=np.float64)
        return np.vstack(rows).astype(np.float64)

    def get_field(self, t_h: float, nx: int = 40, ny: int = 20) -> Dict[str, np.ndarray]:
        """Evaluate the field on a regular grid."""
        cfg = self.config
        xs = np.linspace(cfg.x_min, cfg.x_max, nx)
        ys = np.linspace(cfg.y_min, cfg.y_max, ny)
        x_grid, y_grid = np.meshgrid(xs, ys)
        u, v = self.get_velocity(x_grid, y_grid, t_h)
        return {
            "x_grid": x_grid,
            "y_grid": y_grid,
            "u_field": u,
            "v_field": v,
            "t": float(t_h),
        }
