"""Sparse observation buffer for SWE-PINN training and online updates."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch


class SparseBuoySampler:
    """Store sparse buoy/DVL measurements and sample collocation points."""

    def __init__(
        self,
        x_scale: float = 20_000.0,
        y_scale: float = 10_000.0,
        t_scale: float = 50.0,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        self.x_scale = float(x_scale)
        self.y_scale = float(y_scale)
        self.t_scale = float(t_scale)
        self.device = device
        self.rng = np.random.default_rng(seed)
        self._x: list[float] = []
        self._y: list[float] = []
        self._t: list[float] = []
        self._u: list[float] = []
        self._v: list[float] = []
        self._source: list[str] = []

    @property
    def n_observations(self) -> int:
        return len(self._x)

    @property
    def n_buoy_obs(self) -> int:
        return sum(1 for src in self._source if src == "buoy")

    @property
    def n_dvl_obs(self) -> int:
        return sum(1 for src in self._source if src == "dvl")

    def add_buoy_data(self, data: np.ndarray) -> None:
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 5:
            raise ValueError("buoy data must have shape (N, 5): x, y, t, u, v")
        for x, y, t, u, v in arr[:, :5]:
            self._append(x, y, t, u, v, "buoy")

    def add_dvl_measurement(self, x: float, y: float, t: float, u: float, v: float) -> None:
        self._append(x, y, t, u, v, "dvl")

    def _append(self, x: float, y: float, t: float, u: float, v: float, source: str) -> None:
        self._x.append(float(x))
        self._y.append(float(y))
        self._t.append(float(t))
        self._u.append(float(u))
        self._v.append(float(v))
        self._source.append(source)

    def get_tensors(self, normalize: bool = True) -> Dict[str, torch.Tensor]:
        if self.n_observations == 0:
            raise ValueError("SparseBuoySampler has no observations")

        x = np.asarray(self._x, dtype=np.float32)
        y = np.asarray(self._y, dtype=np.float32)
        t = np.asarray(self._t, dtype=np.float32)
        if normalize:
            x = x / self.x_scale
            y = y / self.y_scale
            t = t / self.t_scale
        return {
            "x": torch.as_tensor(x, dtype=torch.float32, device=self.device).view(-1, 1),
            "y": torch.as_tensor(y, dtype=torch.float32, device=self.device).view(-1, 1),
            "t": torch.as_tensor(t, dtype=torch.float32, device=self.device).view(-1, 1),
            "u": torch.as_tensor(self._u, dtype=torch.float32, device=self.device).view(-1, 1),
            "v": torch.as_tensor(self._v, dtype=torch.float32, device=self.device).view(-1, 1),
        }

    def sample_collocation_points(self, n_points: int = 2000) -> Dict[str, torch.Tensor]:
        if n_points <= 0:
            raise ValueError("n_points must be positive")
        pts = self.rng.random((int(n_points), 3), dtype=np.float32)
        return {
            "x": torch.as_tensor(pts[:, 0], dtype=torch.float32, device=self.device).view(-1, 1),
            "y": torch.as_tensor(pts[:, 1], dtype=torch.float32, device=self.device).view(-1, 1),
            "t": torch.as_tensor(pts[:, 2], dtype=torch.float32, device=self.device).view(-1, 1),
        }
