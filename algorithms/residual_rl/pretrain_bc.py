#!/usr/bin/env python3
"""
Behaviour Cloning pre-training for residual RL.

Train a policy network to output *zero residual* on PID data. This gives
the RL agent a safe initialisation: it starts by doing nothing (letting PID
run) and only learns to deviate where necessary.

Two usage modes:
  1. Train a standalone BC policy and save weights for later PPO init.
  2. Directly initialise a PPO model and pre-fill its policy network.

Usage:
    # Pre-train and export weights
    python algorithms/residual_rl/pretrain_bc.py \\
        --data algorithms/residual_rl/output/pid_rollouts/tf_moderate.npz \\
        --epochs 100 \\
        --output algorithms/residual_rl/output/bc_pretrained.pt

    # Pre-train then immediately start online RL
    python algorithms/residual_rl/pretrain_bc.py \\
        --data algorithms/residual_rl/output/pid_rollouts/tf_moderate.npz \\
        --epochs 50 \\
        --online-finetune --online-timesteps 500000 \\
        --task terrain_following \\
        --config residual_rl/tf_moderate
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from algorithms.residual_rl.registry import OUTPUT_ROOT, get_task, task_names


class ResidualBCTrainer:
    """Behaviour Cloning trainer for the residual policy.

    The key insight: in PID data the *optimal residual is zero*.  So the BC
    target is simply a zero vector of shape ``(act_dim,)``.  Training the
    policy to predict zero on PID states initialises it to "do nothing",
    which is safe by construction.

    Optionally, the trainer can also learn from *augmented* data where
    the observation includes the PID action (matching ``augment_obs=True``
    in ``ResidualRLWrapper``).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: tuple[int, ...] = (256, 256),
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        device: str = 'auto',
    ):
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.act_dim = act_dim

        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU()])
            in_dim = h
        layers.append(nn.Linear(in_dim, act_dim))
        layers.append(nn.Tanh())  # output in [-1, 1]

        self.policy = nn.Sequential(*layers).to(self.device)
        self.optimizer = optim.Adam(
            self.policy.parameters(), lr=lr, weight_decay=weight_decay,
        )
        self.loss_fn = nn.MSELoss()

    def train(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        epochs: int = 100,
        batch_size: int = 256,
        val_split: float = 0.1,
        augment_with_baseline: bool = True,
    ) -> dict:
        """Train BC policy to output zero residual on PID observations.

        Parameters
        ----------
        observations : np.ndarray
            Shape ``(N, obs_dim)`` from PID rollouts.
        actions : np.ndarray
            Shape ``(N, act_dim)``. The PID actions (used to augment obs
            if ``augment_with_baseline`` is True, but the *target* is
            always zero residual).
        epochs : int
            Number of training epochs.
        batch_size : int
            Mini-batch size.
        val_split : float
            Fraction of data held out for validation.
        augment_with_baseline : bool
            If True, append the PID action to obs (matching the wrapper's
            ``augment_obs=True`` setting).

        Returns
        -------
        dict with ``train_losses``, ``val_losses``.
        """
        if augment_with_baseline:
            obs = np.concatenate([observations, actions], axis=-1)
        else:
            obs = observations

        # Target: zero residual for all PID states
        targets = np.zeros((len(obs), self.act_dim), dtype=np.float32)

        n = len(obs)
        n_val = int(n * val_split)
        indices = np.random.permutation(n)
        train_idx, val_idx = indices[n_val:], indices[:n_val]

        train_ds = TensorDataset(
            torch.from_numpy(obs[train_idx]),
            torch.from_numpy(targets[train_idx]),
        )
        val_ds = TensorDataset(
            torch.from_numpy(obs[val_idx]),
            torch.from_numpy(targets[val_idx]),
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)

        train_losses, val_losses = [], []

        for epoch in range(epochs):
            # Train
            self.policy.train()
            epoch_loss = 0.0
            for batch_obs, batch_tgt in train_loader:
                batch_obs = batch_obs.to(self.device)
                batch_tgt = batch_tgt.to(self.device)
                pred = self.policy(batch_obs)
                loss = self.loss_fn(pred, batch_tgt)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item() * len(batch_obs)
            train_losses.append(epoch_loss / len(train_ds))

            # Validate
            self.policy.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_obs, batch_tgt in val_loader:
                    batch_obs = batch_obs.to(self.device)
                    batch_tgt = batch_tgt.to(self.device)
                    pred = self.policy(batch_obs)
                    val_loss += self.loss_fn(pred, batch_tgt).item() * len(batch_obs)
            val_losses.append(val_loss / max(len(val_ds), 1))

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(
                    f"Epoch {epoch + 1:3d}/{epochs}  "
                    f"train_loss={train_losses[-1]:.6f}  "
                    f"val_loss={val_losses[-1]:.6f}"
                )

        return {'train_losses': train_losses, 'val_losses': val_losses}

    def init_sb3_model(self, model):
        """Copy BC-trained weights into an SB3 PPO/SAC policy network.

        SB3 MlpPolicy has ``policy_net`` → ``action_net`` architecture.
        We match linear layers by order and copy compatible weights.

        Returns the model with updated weights.
        """
        sb3_policy = model.policy

        bc_layers = [
            layer for layer in self.policy
            if isinstance(layer, nn.Linear)
        ]
        sb3_layers = [
            layer for layer in sb3_policy.mlp_extractor.policy_net
            if isinstance(layer, nn.Linear)
        ]
        if isinstance(sb3_policy.action_net, nn.Linear):
            sb3_layers.append(sb3_policy.action_net)

        # Copy policy branch only. Value branch remains PPO-initialized.
        copied = 0
        with torch.no_grad():
            for bc_layer, sb3_layer in zip(bc_layers, sb3_layers):
                if (
                    bc_layer.weight.shape == sb3_layer.weight.shape
                    and bc_layer.bias.shape == sb3_layer.bias.shape
                ):
                    sb3_layer.weight.copy_(bc_layer.weight)
                    sb3_layer.bias.copy_(bc_layer.bias)
                    copied += 2
                else:
                    print(
                        "Skipped BC layer copy due to shape mismatch: "
                        f"BC {tuple(bc_layer.weight.shape)} -> "
                        f"SB3 {tuple(sb3_layer.weight.shape)}"
                    )
                    break

        print(f"Copied {copied} parameter tensors from BC → SB3 policy")
        return model

    def save(self, path: str):
        torch.save(self.policy.state_dict(), path)
        print(f"BC policy saved to {path}")

    def load(self, path: str):
        self.policy.load_state_dict(torch.load(path, map_location=self.device))
        print(f"BC policy loaded from {path}")


def main():
    parser = argparse.ArgumentParser(description='BC Pre-training for Residual RL')
    parser.add_argument('--data', required=True,
                        help='Path to PID rollout data (.npz)')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden-dims', type=int, nargs='+', default=[256, 256])
    parser.add_argument('--output', default=str(OUTPUT_ROOT / 'bc_pretrained.pt'),
                        help='Save path for BC weights')
    parser.add_argument('--augment-obs', action='store_true', default=True)
    parser.add_argument('--no-augment-obs', dest='augment_obs',
                        action='store_false')

    # Online fine-tuning options
    parser.add_argument('--online-finetune', action='store_true',
                        help='After BC, launch online RL training')
    parser.add_argument('--online-timesteps', type=int, default=500_000)
    parser.add_argument('--task', default='terrain_following', choices=task_names())
    parser.add_argument('--config', default='residual_rl/tf_calm')
    parser.add_argument('--controller', default='los_pid')
    parser.add_argument('--scale', type=float, default=0.3)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    # Load data
    print(f"Loading data from {args.data}...")
    data = np.load(args.data)
    observations = data['observations']
    actions = data['actions']
    print(f"  Transitions: {len(observations)}")
    print(f"  Obs dim:     {observations.shape[1]}")
    print(f"  Act dim:     {actions.shape[1]}")

    obs_dim = observations.shape[1]
    act_dim = actions.shape[1]
    if args.augment_obs:
        obs_dim += act_dim

    # Train BC
    trainer = ResidualBCTrainer(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dims=tuple(args.hidden_dims),
        lr=args.lr,
    )

    history = trainer.train(
        observations=observations,
        actions=actions,
        epochs=args.epochs,
        batch_size=args.batch_size,
        augment_with_baseline=args.augment_obs,
    )

    # Save BC weights
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    trainer.save(str(out))

    final_train = history['train_losses'][-1]
    final_val = history['val_losses'][-1]
    print(f"\nBC training complete: train={final_train:.6f}, val={final_val:.6f}")

    # Optional: continue with online RL
    if args.online_finetune:
        print("\n--- Starting online fine-tuning ---")
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
        from stable_baselines3.common.monitor import Monitor
        from gym_ocean.config import Config
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        config = Config.from_yaml(args.config)
        env_cls = get_task(args.task).env_cls
        env = env_cls(env_config=config)
        env = wrap_residual_rl(
            env,
            baseline_name=args.controller,
            residual_scale=args.scale,
            augment_obs=args.augment_obs,
        )
        env = Monitor(env)
        vec_env = DummyVecEnv([lambda: env])

        model = PPO(
            'MlpPolicy', vec_env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            policy_kwargs=dict(
                net_arch=dict(pi=list(args.hidden_dims), vf=list(args.hidden_dims))
            ),
            verbose=1,
            seed=args.seed,
        )

        model = trainer.init_sb3_model(model)
        model.learn(total_timesteps=args.online_timesteps, progress_bar=True)

        online_out = out.parent / 'bc_finetuned_model'
        model.save(str(online_out))
        print(f"Fine-tuned model saved to {online_out}")

        vec_env.close()


if __name__ == '__main__':
    main()
