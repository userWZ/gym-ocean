"""Residual RL baseline 质量判定测试。"""

from algorithms.residual_rl.evaluate_baselines import (
    score_baseline,
    unsafe_termination_rate,
)


def test_unsafe_termination_rate_counts_risky_reasons():
    summary = {
        "n_episodes": 10,
        "termination_breakdown": {
            "success/goal_reached": 7,
            "failure/collision": 2,
            "unknown/max_steps_exceeded": 1,
        },
    }

    assert unsafe_termination_rate(summary) == 0.2


def test_score_baseline_ready_when_errors_below_threshold():
    summary = {
        "n_episodes": 5,
        "termination_breakdown": {"unknown/max_steps_exceeded": 5},
        "kpi_cross_track_error_rmse_mean": 2.0,
        "action_smoothness_mean": 0.1,
    }

    verdict = score_baseline(summary, "path_following", "calm")

    assert verdict["status"] == "ready"
    assert verdict["issues"] == []


def test_score_baseline_flags_large_error():
    summary = {
        "n_episodes": 5,
        "termination_breakdown": {"unknown/max_steps_exceeded": 5},
        "kpi_cross_track_error_rmse_mean": 20.0,
    }

    verdict = score_baseline(summary, "path_following", "calm")

    assert verdict["status"] == "needs_tuning"
    assert "kpi_cross_track_error_rmse_mean" in verdict["issues"][0]
