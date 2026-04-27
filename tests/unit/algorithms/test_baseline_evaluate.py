"""Baseline evaluator unit tests."""

from pathlib import Path

import numpy as np

from algorithms.baseline import evaluate as baseline_evaluate


def test_vecnormalize_evaluation_reloads_model_with_eval_env(monkeypatch, tmp_path: Path):
    """SB3 requires load(path, env) when eval env count differs from training env count."""

    class FakeVecEnv:
        def __init__(self):
            self.training = True
            self.norm_reward = True
            self.episode_step = 0
            self.closed = False

        def seed(self, seed):
            self.seed_value = seed

        def reset(self):
            self.episode_step = 0
            return np.zeros((1, 1), dtype=np.float32)

        def step(self, action):
            self.episode_step += 1
            return (
                np.zeros((1, 1), dtype=np.float32),
                np.array([1.0], dtype=np.float32),
                np.array([True]),
                [{"termination": {"success": True}}],
            )

        def close(self):
            self.closed = True

    class FakeModel:
        load_calls = []

        @classmethod
        def load(cls, path, env=None):
            cls.load_calls.append((path, env))
            instance = cls()
            instance.env = env
            return instance

        def set_env(self, env):
            raise AssertionError("VecNormalize evaluation should reload with env")

        def predict(self, obs, deterministic=True):
            return np.zeros((1, 1), dtype=np.float32), None

    vec_env = FakeVecEnv()
    monkeypatch.setattr(baseline_evaluate, "DummyVecEnv", lambda factories: object())
    monkeypatch.setattr(
        baseline_evaluate.VecNormalize,
        "load",
        staticmethod(lambda path, env: vec_env),
    )

    model_path = tmp_path / "best_model.zip"
    results = baseline_evaluate._evaluate_model_vecnormalize(
        FakeModel(),
        "terrain_following_v2/default",
        tmp_path / "vecnormalize.pkl",
        n_episodes=2,
        seed=123,
        model_path=model_path,
    )

    assert FakeModel.load_calls == [(str(model_path), vec_env)]
    assert vec_env.training is False
    assert vec_env.norm_reward is False
    assert vec_env.closed is True
    assert results["success_rate"] == 1.0
    assert results["all_lengths"] == [1, 1]
