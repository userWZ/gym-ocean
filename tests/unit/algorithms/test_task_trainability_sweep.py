"""Task trainability sweep 的 checkpoint/normalization 证据链测试。"""

from pathlib import Path

from algorithms.baseline.drl.task_trainability_sweep import (
    policy_delta,
    save_model_vec_normalize,
)


class _DummyVecNormalize:
    def __init__(self):
        self.saved_path = None

    def save(self, path: str):
        self.saved_path = path
        Path(path).write_text("vec-normalize", encoding="utf-8")


class _DummyModel:
    def __init__(self, vec_normalize=None):
        self._vec_normalize = vec_normalize

    def get_vec_normalize_env(self):
        return self._vec_normalize


def test_save_model_vec_normalize_writes_snapshot(tmp_path: Path):
    vec_normalize = _DummyVecNormalize()
    path = tmp_path / "best_vec_normalize.pkl"

    assert save_model_vec_normalize(_DummyModel(vec_normalize), path) is True

    assert path.read_text(encoding="utf-8") == "vec-normalize"
    assert vec_normalize.saved_path == str(path)


def test_save_model_vec_normalize_noops_without_vecnormalize(tmp_path: Path):
    path = tmp_path / "best_vec_normalize.pkl"

    assert save_model_vec_normalize(_DummyModel(), path) is False

    assert not path.exists()


def test_policy_delta_marks_final_policy_regression():
    final_policy = {
        "mean_reward": 20.0,
        "success_rate": 0.0,
        "mean_final_progress": 70.0,
    }
    best_policy = {
        "mean_reward": 132.0,
        "success_rate": 0.6,
        "mean_final_progress": 230.0,
    }

    delta = policy_delta(final_policy, best_policy)

    assert delta["best_available"] is True
    assert delta["best_minus_final_success_rate"] == 0.6
    assert delta["best_minus_final_reward"] == 112.0
    assert delta["best_minus_final_progress"] == 160.0
    assert delta["final_policy_regression"] is True


def test_policy_delta_without_best_policy_keeps_final_as_authoritative():
    final_policy = {
        "mean_reward": 20.0,
        "success_rate": 0.0,
        "mean_final_progress": 70.0,
    }

    delta = policy_delta(final_policy, None)

    assert delta == {
        "best_available": False,
        "final_policy_regression": False,
    }
