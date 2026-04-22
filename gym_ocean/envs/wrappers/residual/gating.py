"""
State-Conditioned Adaptive Gating Network for Residual RL.

Inspired by DR-MPC (Han et al., IEEE RA-L 2025), instead of a fixed
additive residual ``u = u_base + alpha * delta_u``, we learn a
state-conditioned blending weight:

    g = GatingNetwork(state)          # g in [0, 1]
    u = g * pi_RL(state) + (1 - g) * u_baseline

When g ~ 0 the system follows the baseline controller; when g ~ 1
the RL policy takes over.  A learnable bias ``beta`` (initialised
negatively) biases the network toward the baseline at the start of
training, giving safe initial behaviour identical to PID/MPC.

The current production AR-PPO wrapper uses an action-space gate:
the policy outputs ``[u_rl, gate_raw]`` and the wrapper maps the final
scalar through ``sigmoid(k * gate_raw + beta)``.  That path guarantees
the gate is optimised by the policy gradient.  The modules below remain
available for analysis experiments and feature-extractor ablations.

For practical purposes we expose a **standalone PyTorch module**
that can be:
  - Used inside a custom SB3 feature extractor.
  - Serialised / loaded alongside the SB3 model.
  - Queried for interpretability analysis (gate value vs state).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    class GatingNetwork(nn.Module):
        """Lightweight MLP that outputs a scalar gate g in [0, 1].

        Architecture:
            state -> Linear(hidden) -> ReLU -> Linear(hidden) -> ReLU
                  -> Linear(1) + beta -> Sigmoid -> g

        Parameters
        ----------
        input_dim : int
            Dimensionality of the state (observation) vector.
        hidden_dim : int
            Width of hidden layers.
        init_beta : float
            Initial value of the learnable bias.  Negative values
            (default -2.0) bias the output toward 0 (baseline).
        """

        def __init__(
            self,
            input_dim: int,
            hidden_dim: int = 64,
            init_beta: float = -2.0,
        ):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            self.beta = nn.Parameter(torch.tensor(init_beta))

            self._init_weights()

        def _init_weights(self):
            for m in self.net:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=0.1)
                    nn.init.zeros_(m.bias)

        def forward(self, state: torch.Tensor) -> torch.Tensor:
            """Return gate value(s) in [0, 1].

            Args:
                state: ``(batch, input_dim)`` or ``(input_dim,)``

            Returns:
                Gate tensor of shape ``(batch, 1)`` or ``(1,)``.
            """
            raw = self.net(state)
            return torch.sigmoid(raw + self.beta)

        @torch.no_grad()
        def get_gate_value(self, state_np: np.ndarray) -> float:
            """Numpy convenience: single state -> scalar gate."""
            t = torch.as_tensor(state_np, dtype=torch.float32)
            if t.dim() == 1:
                t = t.unsqueeze(0)
            g = self.forward(t)
            return float(g.squeeze().cpu().numpy())


    class AdaptiveResidualExtractor(nn.Module):
        """SB3-compatible feature extractor that embeds gating.

        This replaces the default ``FlattenExtractor`` in SB3's
        ``MlpPolicy``.  It splits the observation into the original
        state and the appended baseline action, passes the full obs
        through a shared encoder, and additionally computes the gate
        value which is concatenated to the feature vector.

        The SB3 policy's ``net_arch`` layers then receive
        ``[features, gate_value]`` and can learn to condition on it.

        Parameters
        ----------
        observation_space : gym.spaces.Box
            The (augmented) observation space.
        baseline_action_dim : int
            Number of dimensions appended by the wrapper (baseline action).
        hidden_dim : int
            Width of the gating network hidden layers.
        feature_dim : int
            Output dimension of the shared encoder.
        init_beta : float
            Initial gating bias (negative = favour baseline).
        """

        def __init__(
            self,
            observation_space,
            baseline_action_dim: int = 2,
            hidden_dim: int = 64,
            feature_dim: int = 64,
            init_beta: float = -2.0,
        ):
            super().__init__()
            obs_dim = int(np.prod(observation_space.shape))
            state_dim = obs_dim - baseline_action_dim

            self.gate = GatingNetwork(
                input_dim=obs_dim,
                hidden_dim=hidden_dim,
                init_beta=init_beta,
            )
            self.encoder = nn.Sequential(
                nn.Linear(obs_dim, feature_dim),
                nn.ReLU(),
                nn.Linear(feature_dim, feature_dim),
                nn.ReLU(),
            )
            self._features_dim = feature_dim + 1  # +1 for gate value

        @property
        def features_dim(self) -> int:
            return self._features_dim

        def forward(self, observations: torch.Tensor) -> torch.Tensor:
            features = self.encoder(observations)
            gate = self.gate(observations)  # (batch, 1)
            return torch.cat([features, gate], dim=-1)

else:
    # Fallback stubs when PyTorch is not installed
    class GatingNetwork:  # type: ignore[no-redef]
        def __init__(self, *a, **kw):
            raise ImportError("PyTorch is required for GatingNetwork")

    class AdaptiveResidualExtractor:  # type: ignore[no-redef]
        def __init__(self, *a, **kw):
            raise ImportError("PyTorch is required for AdaptiveResidualExtractor")
