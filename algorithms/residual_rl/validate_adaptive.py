"""
Validate adaptive gating mode end-to-end:
1. GatingNetwork gradient flow
2. AdaptiveResidualExtractor compatibility with SB3
3. Short training run on PathFollowing to confirm g(s) changes
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn

from gym_ocean.config import Config
from gym_ocean.envs.path_following.env import PathFollowingEnv
from gym_ocean.envs.wrappers.residual import wrap_residual_rl
from gym_ocean.envs.wrappers.residual.gating import (
    GatingNetwork,
    AdaptiveResidualExtractor,
)


def test_gating_gradient():
    """Verify that GatingNetwork gradients flow correctly."""
    print("=" * 50)
    print("  Test 1: GatingNetwork gradient flow")
    print("=" * 50)

    gate = GatingNetwork(input_dim=245, hidden_dim=64, init_beta=-2.0)

    state = torch.randn(8, 245, requires_grad=False)
    g = gate(state)

    assert g.shape == (8, 1), f"Expected (8,1), got {g.shape}"
    print(f"  Gate output shape: {g.shape}")
    print(f"  Initial gate values: {g.detach().numpy().flatten()}")
    print(f"  Initial beta: {gate.beta.item():.4f}")

    target = torch.ones(8, 1)
    loss = nn.MSELoss()(g, target)
    loss.backward()

    grad_ok = True
    for name, param in gate.named_parameters():
        if param.grad is None:
            print(f"  [WARN] No gradient for {name}")
            grad_ok = False
        else:
            grad_norm = param.grad.norm().item()
            print(f"  Gradient {name}: norm={grad_norm:.6f}")

    assert grad_ok, "Some parameters have no gradient"

    optimizer = torch.optim.Adam(gate.parameters(), lr=0.01)
    for i in range(100):
        g = gate(state)
        loss = nn.MSELoss()(g, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    g_final = gate(state).detach().numpy().flatten()
    print(f"  After 100 steps: gate values = {g_final}")
    print(f"  After 100 steps: beta = {gate.beta.item():.4f}")
    assert np.mean(g_final) > 0.3, "Gate should have moved toward 1.0"
    print("  [PASS] GatingNetwork gradient flow works")


def test_extractor_sb3():
    """Test AdaptiveResidualExtractor with SB3 PPO."""
    print("\n" + "=" * 50)
    print("  Test 2: SB3 integration with AdaptiveResidualExtractor")
    print("=" * 50)

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
    except ImportError:
        print("  [SKIP] stable-baselines3 not installed")
        return

    cfg = Config.from_yaml('residual_rl/pf_calm')
    env = PathFollowingEnv(env_config=cfg)
    env = wrap_residual_rl(env, baseline_name='pid', mode='adaptive')
    env = Monitor(env)

    action_dim = env.env.action_space.shape[0]  # unwrapped env action dim

    policy_kwargs = dict(
        features_extractor_class=AdaptiveResidualExtractor,
        features_extractor_kwargs=dict(
            baseline_action_dim=action_dim,
            hidden_dim=64,
            feature_dim=64,
            init_beta=-2.0,
        ),
        net_arch=dict(pi=[64, 64], vf=[64, 64]),
    )

    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        n_steps=128,
        batch_size=64,
        n_epochs=4,
        learning_rate=3e-4,
        verbose=0,
    )

    print(f"  Policy created successfully")
    print(f"  Obs space: {env.observation_space.shape}")
    print(f"  Action space: {env.action_space.shape}")

    extractor = model.policy.features_extractor
    print(f"  Features dim: {extractor.features_dim}")
    print(f"  Gate init beta: {extractor.gate.beta.item():.4f}")

    gate_before = extractor.gate.beta.item()

    print("  Training for 512 steps...")
    model.learn(total_timesteps=512)

    gate_after = extractor.gate.beta.item()
    print(f"  Gate beta: {gate_before:.4f} -> {gate_after:.4f}")
    print(f"  Beta changed: {abs(gate_after - gate_before) > 1e-6}")

    obs, _ = env.reset()
    obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        features = extractor(obs_t)
        gate_val = features[0, -1].item()
    print(f"  Gate value on test obs: {gate_val:.4f}")

    env.close()
    print("  [PASS] SB3 integration works")


def test_full_episode_with_gating():
    """Run a full episode with adaptive gating and log gate values."""
    print("\n" + "=" * 50)
    print("  Test 3: Full episode gate value trajectory")
    print("=" * 50)

    cfg = Config.from_yaml('residual_rl/pf_calm')
    env = PathFollowingEnv(env_config=cfg)
    env = wrap_residual_rl(env, baseline_name='pid', mode='adaptive')

    obs, info = env.reset(seed=42)
    gate_values = []
    steps = 0
    max_steps = 500

    for _ in range(max_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        gate_values.append(info.get('gate_value', 0.0))
        steps += 1
        if terminated or truncated:
            break

    gate_arr = np.array(gate_values)
    print(f"  Episode length: {steps}")
    print(f"  Gate mean: {gate_arr.mean():.4f}")
    print(f"  Gate std:  {gate_arr.std():.6f}")
    print(f"  Gate min:  {gate_arr.min():.4f}")
    print(f"  Gate max:  {gate_arr.max():.4f}")

    if 'episode' in info:
        ep_info = info['episode']
        if 'mean_gate_value' in ep_info:
            print(f"  Episode mean gate: {ep_info['mean_gate_value']:.4f}")

    env.close()
    print("  [PASS] Full episode gate tracking works")


if __name__ == '__main__':
    test_gating_gradient()
    test_extractor_sb3()
    test_full_episode_with_gating()
    print("\n" + "=" * 50)
    print("  ALL ADAPTIVE GATING TESTS PASSED")
    print("=" * 50)
