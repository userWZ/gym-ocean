from pathlib import Path

import pytest

from algorithms.baseline.drl.train import resolve_pretrained_vecnormalize_path


def test_resolve_pretrained_vecnormalize_uses_sibling_stats(tmp_path: Path):
    model = tmp_path / "best_model.zip"
    stats = tmp_path / "vec_normalize.pkl"
    model.write_text("model", encoding="utf-8")
    stats.write_text("stats", encoding="utf-8")

    assert resolve_pretrained_vecnormalize_path(str(model), None, vec_enabled=True) == stats


def test_resolve_pretrained_vecnormalize_accepts_explicit_stats(tmp_path: Path):
    model = tmp_path / "best_model.zip"
    stats = tmp_path / "custom_stats.pkl"
    model.write_text("model", encoding="utf-8")
    stats.write_text("stats", encoding="utf-8")

    assert (
        resolve_pretrained_vecnormalize_path(str(model), str(stats), vec_enabled=True)
        == stats
    )


def test_resolve_pretrained_vecnormalize_requires_stats_when_enabled(tmp_path: Path):
    model = tmp_path / "best_model.zip"
    model.write_text("model", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="VecNormalize stats are required"):
        resolve_pretrained_vecnormalize_path(str(model), None, vec_enabled=True)


def test_resolve_pretrained_vecnormalize_ignores_stats_when_disabled(tmp_path: Path):
    model = tmp_path / "best_model.zip"
    model.write_text("model", encoding="utf-8")

    assert resolve_pretrained_vecnormalize_path(str(model), None, vec_enabled=False) is None
