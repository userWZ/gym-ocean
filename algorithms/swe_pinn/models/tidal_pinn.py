"""Small neural model for depth-averaged tidal velocity reconstruction."""

from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
import torch
from torch import nn

from algorithms.swe_pinn.data.tidal_generator import OMEGA


class TidalFourierFeatures(nn.Module):
    """Encode normalized time using tidal constituent frequencies."""

    def __init__(self, t_scale: float = 24.0, constituents: Iterable[str] | None = None) -> None:
        super().__init__()
        self.t_scale = float(t_scale)
        self.constituents = tuple(constituents or ("M2", "S2", "K1"))

    @property
    def out_dim(self) -> int:
        return 2 * len(self.constituents)

    def forward(self, t_norm: torch.Tensor) -> torch.Tensor:
        t_hours = t_norm * self.t_scale
        features = []
        for name in self.constituents:
            omega = OMEGA[name]
            phase = omega * t_hours
            features.extend([torch.sin(phase), torch.cos(phase)])
        if not features:
            return torch.empty((*t_norm.shape[:-1], 0), dtype=t_norm.dtype, device=t_norm.device)
        return torch.cat(features, dim=-1)


class TidalPINN(nn.Module):
    """MLP mapping normalized x, y, t to u, v and eta."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 4,
        t_scale: float = 24.0,
        constituents: Iterable[str] | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.fourier = TidalFourierFeatures(t_scale=t_scale, constituents=constituents)

        in_dim = 3 + self.fourier.out_dim
        layers: list[nn.Module] = []
        last_dim = in_dim
        for _ in range(max(1, self.num_layers)):
            layers.append(nn.Linear(last_dim, self.hidden_dim))
            layers.append(nn.Tanh())
            last_dim = self.hidden_dim
        layers.append(nn.Linear(last_dim, 3))
        self.net = nn.Sequential(*layers)

    def _features(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, y, t, self.fourier(t)], dim=-1)

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.net(self._features(x, y, t))
        return out[:, 0:1], out[:, 1:2], out[:, 2:3]

    @staticmethod
    def _grad(value: torch.Tensor, wrt: torch.Tensor) -> torch.Tensor:
        grad = torch.autograd.grad(
            value,
            wrt,
            grad_outputs=torch.ones_like(value),
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )[0]
        if grad is None:
            return torch.zeros_like(wrt)
        return grad

    def compute_derivatives(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:
        x_req = x.detach().clone().requires_grad_(True)
        y_req = y.detach().clone().requires_grad_(True)
        t_req = t.detach().clone().requires_grad_(True)
        u, v, eta = self(x_req, y_req, t_req)
        return {
            "u": u,
            "v": v,
            "eta": eta,
            "u_x": self._grad(u, x_req),
            "u_y": self._grad(u, y_req),
            "u_t": self._grad(u, t_req),
            "v_x": self._grad(v, x_req),
            "v_y": self._grad(v, y_req),
            "v_t": self._grad(v, t_req),
            "eta_x": self._grad(eta, x_req),
            "eta_y": self._grad(eta, y_req),
            "eta_t": self._grad(eta, t_req),
        }

    def predict_numpy(self, x, y, t, device: str = "cpu") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_arr, y_arr, t_arr = np.broadcast_arrays(
            np.asarray(x, dtype=np.float32),
            np.asarray(y, dtype=np.float32),
            np.asarray(t, dtype=np.float32),
        )
        was_training = self.training
        self.eval()
        with torch.no_grad():
            x_t = torch.as_tensor(x_arr.reshape(-1, 1), dtype=torch.float32, device=device)
            y_t = torch.as_tensor(y_arr.reshape(-1, 1), dtype=torch.float32, device=device)
            t_t = torch.as_tensor(t_arr.reshape(-1, 1), dtype=torch.float32, device=device)
            u, v, eta = self(x_t, y_t, t_t)
        if was_training:
            self.train()
        shape = x_arr.shape
        return (
            u.cpu().numpy().reshape(shape),
            v.cpu().numpy().reshape(shape),
            eta.cpu().numpy().reshape(shape),
        )
