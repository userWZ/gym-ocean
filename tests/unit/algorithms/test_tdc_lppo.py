"""
TDC-LPPO 算法 smoke test。
"""

import pytest


@pytest.mark.unit
def test_tdc_lppo_smoke_runs_2048_steps(tmp_path):
    from stable_baselines3.common.vec_env import DummyVecEnv

    from algorithms.safe_rl.algorithms import TDCLPPO
    from algorithms.safe_rl.train import make_safe_env

    env = DummyVecEnv([
        make_safe_env(
            'terrain_following/safe_rl/stage1_basic',
            cost_limit=80.0,
            seed=42,
        )
    ])
    model = TDCLPPO(
        'MlpPolicy',
        env,
        cost_limit=80.0,
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        learning_rate=1e-4,
        verbose=0,
        seed=42,
    )

    model.learn(total_timesteps=2048)

    assert model.num_timesteps >= 2048
    assert 'episode_cost' in model.last_stats
    assert 'lambda' in model.last_stats
    assert 'cost_value_loss' in model.last_stats
    assert 'csr' in model.last_stats

    model_path = tmp_path / 'tdc_lppo_model'
    model.save(model_path)
    loaded = TDCLPPO.load(model_path, env=env)
    assert loaded.lagrangian_multiplier == pytest.approx(model.lagrangian_multiplier)
    env.close()
