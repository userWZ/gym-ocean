import json

import pytest

from algorithms.baseline.drl.aggregate_seeds import (
    aggregate_runs,
    aggregate_values,
    load_run_summary,
)


def test_aggregate_values_basic():
    agg = aggregate_values([0.4, 0.6, 0.8])
    assert agg["n"] == 3
    assert abs(agg["mean"] - 0.6) < 1e-9
    assert agg["min"] == 0.4
    assert agg["max"] == 0.8
    assert agg["std"] > 0


def test_aggregate_values_single_seed_zero_std():
    agg = aggregate_values([0.5])
    assert agg["n"] == 1
    assert agg["std"] == 0.0


def _summary(seed, success_rate, mean_reward, scenario="path_following"):
    return {
        "run_dir": f"run_seed{seed}",
        "seed": seed,
        "source": "metrics/results_summary.json",
        "results": {
            scenario: {
                "success_rate": success_rate,
                "mean_reward": mean_reward,
                "mean_length": 100.0,
            }
        },
    }


def test_aggregate_runs_three_seeds():
    summaries = [
        _summary(1, 0.5, 10.0),
        _summary(2, 0.7, 12.0),
        _summary(3, 0.9, 14.0),
    ]
    result = aggregate_runs(summaries, label="ppo_path")

    assert result["n_seeds"] == 3
    assert result["seeds"] == [1, 2, 3]
    assert result["insufficient_seeds"] is False
    assert not result["warnings"]

    sr = result["per_scenario"]["path_following"]["success_rate"]
    assert abs(sr["mean"] - 0.7) < 1e-9
    assert sr["per_seed"] == {"1": 0.5, "2": 0.7, "3": 0.9}

    overall = result["overall"]["success_rate"]
    assert abs(overall["mean"] - 0.7) < 1e-9


def test_aggregate_runs_flags_insufficient_seeds():
    result = aggregate_runs([_summary(1, 0.5, 10.0)], label="ppo_path")
    assert result["insufficient_seeds"] is True
    assert any("少于" in w for w in result["warnings"])


def test_aggregate_runs_rejects_empty_evaluation_metrics():
    summaries = [
        {"run_dir": "run_seed1", "seed": 1, "source": "metrics.json", "results": {}},
        {"run_dir": "run_seed2", "seed": 2, "source": "metrics.json", "results": {}},
        {"run_dir": "run_seed3", "seed": 3, "source": "metrics.json", "results": {}},
    ]

    with pytest.raises(ValueError, match="没有可聚合"):
        aggregate_runs(summaries, label="empty")


def test_load_run_summary_prefers_evaluated(tmp_path):
    run_dir = tmp_path / "run_seed7"
    (run_dir / "metrics").mkdir(parents=True)
    (run_dir / "metrics" / "results_summary.json").write_text(
        json.dumps(
            {
                "status": "evaluated",
                "seed": 7,
                "results": {
                    "path_following": {
                        "success_rate": 0.8,
                        "mean_reward": 15.0,
                        "mean_length": 90.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "metrics.json").write_text(
        json.dumps({"seeds": [7], "results": {}}), encoding="utf-8"
    )

    summary = load_run_summary(run_dir)
    assert summary["seed"] == 7
    assert summary["source"] == "metrics/results_summary.json"
    assert summary["results"]["path_following"]["success_rate"] == 0.8


def test_load_run_summary_uses_training_seed_from_run_context(tmp_path):
    run_dir = tmp_path / "run_seed7"
    (run_dir / "metrics").mkdir(parents=True)
    (run_dir / "metrics" / "results_summary.json").write_text(
        json.dumps(
            {
                "status": "evaluated",
                "seed": 10007,
                "results": {
                    "path_following": {
                        "success_rate": 0.8,
                        "mean_reward": 15.0,
                        "mean_length": 90.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "RUN_CONTEXT.json").write_text(
        json.dumps(
            {
                "seeds": [7],
                "seed_policy": {
                    "current_seed": 7,
                },
            }
        ),
        encoding="utf-8",
    )

    summary = load_run_summary(run_dir)
    assert summary["seed"] == 7


def test_load_run_summary_rejects_training_only_metrics(tmp_path):
    run_dir = tmp_path / "run_seed7"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(
        json.dumps({"seeds": [7], "results": {}}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="evaluate.py"):
        load_run_summary(run_dir)
