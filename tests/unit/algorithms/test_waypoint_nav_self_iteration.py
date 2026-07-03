"""Waypoint-nav self-iteration controller tests."""

from algorithms.baseline.drl.waypoint_nav_self_iteration import (
    batch_run_command,
    decide_next,
    summarize_rows,
)


def test_batch_run_command_uses_batch_fields():
    batch = {
        "run_id": "wp_iter",
        "algorithms": ["ppo", "sac"],
        "scenarios": ["waypoint_nav/trainability/medium"],
        "timesteps": 300000,
        "eval_episodes": 20,
        "seeds": [1],
        "n_envs": {"ppo": 8, "sac": 1},
        "gpus": [0, 1],
    }

    command = batch_run_command(batch, job_index=1)

    assert "--run-id" in command
    assert "wp_iter" in command
    assert "ppo,sac" in command
    assert "waypoint_nav/trainability/medium" in command
    assert command[-4:] == ["--job-index", "1", "--num-jobs", "2"]


def test_summarize_rows_orders_by_success_then_reward():
    rows = [
        {
            "status": "success",
            "scenario": "a",
            "algo": "ppo",
            "seed": "1",
            "success_rate": "0.5",
            "mean_reward": "10",
            "mean_length": "100",
        },
        {
            "status": "success",
            "scenario": "b",
            "algo": "ppo",
            "seed": "1",
            "success_rate": "0.8",
            "mean_reward": "5",
            "mean_length": "100",
        },
    ]

    summaries = summarize_rows(rows)

    assert summaries[0]["scenario"] == "b"
    assert summaries[0]["mean_success_rate"] == 0.8


def test_decide_next_requests_confirmation_for_single_seed_candidate():
    plan = {"stop_criteria": {"mean_success_rate": 0.8, "min_seeds": 3}}
    summaries = [
        {
            "scenario": "waypoint_nav/trainability/medium_reward_dense_v1",
            "algo": "ppo",
            "n_successful_jobs": 1,
            "mean_success_rate": 0.9,
            "mean_reward": 100.0,
            "mean_length": 300.0,
        }
    ]

    decision = decide_next(plan, summaries)

    assert decision["decision"] == "RUN_CONFIRMATION"
