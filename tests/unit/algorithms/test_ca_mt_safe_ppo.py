"""CA-MT-SafePPO unit tests."""

import numpy as np
import pytest
import torch
from gymnasium import spaces


@pytest.mark.unit
def test_multi_cost_rollout_buffer_computes_vector_returns():
    from algorithms.safe_rl.algorithms.ca_mt_safe_ppo import MultiCostRolloutBuffer

    buffer = MultiCostRolloutBuffer(
        buffer_size=4,
        observation_space=spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
        action_space=spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
        device='cpu',
        gae_lambda=0.95,
        gamma=0.99,
        n_envs=1,
        cost_gamma=0.9,
        constraint_names=['collision', 'velocity'],
    )
    buffer.reset()

    for _ in range(4):
        buffer.add(
            obs=np.zeros((1, 2), dtype=np.float32),
            action=np.zeros((1, 1), dtype=np.float32),
            reward=np.zeros(1, dtype=np.float32),
            episode_start=np.zeros(1, dtype=bool),
            value=torch.zeros(1),
            log_prob=torch.zeros(1),
            cost=np.ones(1, dtype=np.float32),
            cost_vector=np.array([[1.0, 0.5]], dtype=np.float32),
        )

    buffer.compute_returns_and_advantage(last_values=torch.zeros(1), dones=np.array([False]))

    assert buffer.multi_costs.shape == (4, 1, 2)
    assert buffer.multi_cost_returns[0, 0, 0] == pytest.approx(1 + 0.9 + 0.9 ** 2 + 0.9 ** 3)
    assert buffer.multi_cost_returns[0, 0, 1] == pytest.approx(0.5 * (1 + 0.9 + 0.9 ** 2 + 0.9 ** 3))


@pytest.mark.unit
def test_pid_lagrangian_update_clips_nonnegative():
    from algorithms.safe_rl.algorithms.ca_mt_safe_ppo import CAMTSafePPO

    model = object.__new__(CAMTSafePPO)
    model.constraint_names = ['collision']
    model.constraint_limits = {'collision': 0.1}
    model.constraint_priorities = {'collision': 1.0}
    model.lagrangian_multipliers = {'collision': 0.0}
    model._avg_constraint_costs = {'collision': 0.0}
    model._pid_integral = {'collision': 0.0}
    model._pid_last_error = {'collision': 0.0}
    model.anti_windup_limit = 1.0
    model.lagrangian_max = 2.0
    model.lagrangian_lr = 1.0
    model.pid_update = True
    model.lagrangian_update_mode = 'pid'
    model.pid_kp = 1.0
    model.pid_ki = 0.1
    model.pid_kd = 0.0

    model._update_vector_lagrangian_multipliers()
    assert model.lagrangian_multipliers['collision'] == 0.0

    model._avg_constraint_costs = {'collision': 10.0}
    model._update_vector_lagrangian_multipliers()
    assert model.lagrangian_multipliers['collision'] == 2.0
