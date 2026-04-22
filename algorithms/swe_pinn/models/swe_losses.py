"""Composite data and SWE residual losses for TidalPINN."""

from __future__ import annotations

import torch
from torch import nn


class SWECompositeLoss(nn.Module):
    """Combine sparse data fitting, shallow-water residuals and boundary loss."""

    def __init__(
        self,
        alpha_swe: float = 1.0,
        alpha_data: float = 10.0,
        alpha_bc: float = 0.0,
        H: float = 50.0,
        g: float = 9.81,
        x_scale: float = 20_000.0,
        t_unit: float = 3600.0,
    ) -> None:
        super().__init__()
        self.alpha_swe = float(alpha_swe)
        self.alpha_data = float(alpha_data)
        self.alpha_bc = float(alpha_bc)
        self.H = float(H)
        self.g = float(g)
        self.x_scale = float(x_scale)
        self.t_unit = float(t_unit)

    def forward(
        self,
        derivs: dict[str, torch.Tensor],
        u_pred_data: torch.Tensor,
        v_pred_data: torch.Tensor,
        u_meas: torch.Tensor,
        v_meas: torch.Tensor,
        bc_loss: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        data_loss = torch.mean((u_pred_data - u_meas) ** 2 + (v_pred_data - v_meas) ** 2)

        space_factor = self.t_unit / max(self.x_scale, 1e-9)
        continuity = derivs["eta_t"] + self.H * space_factor * (derivs["u_x"] + derivs["v_y"])
        momentum_u = derivs["u_t"] + self.g * space_factor * derivs["eta_x"]
        momentum_v = derivs["v_t"] + self.g * space_factor * derivs["eta_y"]
        swe_loss = torch.mean(continuity ** 2 + momentum_u ** 2 + momentum_v ** 2)

        if bc_loss is None:
            bc = torch.zeros((), dtype=data_loss.dtype, device=data_loss.device)
        else:
            bc = bc_loss

        total = self.alpha_data * data_loss + self.alpha_swe * swe_loss + self.alpha_bc * bc
        return {
            "total": total,
            "swe": swe_loss,
            "data": data_loss,
            "bc": bc,
        }
