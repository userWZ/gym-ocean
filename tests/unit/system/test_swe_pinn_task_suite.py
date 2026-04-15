import math

import pytest

from algorithms.swe_pinn.run_planning_task_suite import aggregate_suite_rows, parse_seeds


@pytest.mark.unit
def test_parse_seeds_supports_multiple_generator_seeds():
    assert parse_seeds("42, 43,44") == [42, 43, 44]


@pytest.mark.unit
def test_aggregate_suite_rows_computes_success_rate_and_means():
    rows = [
        {
            "task_name": "centerline",
            "generator_seed": 42.0,
            "start_t_h": 0.0,
            "method": "SWE-PINN + A*",
            "cost_mode": "time",
            "planner_cost": 100.0,
            "travel_time_h": 2.0,
            "energy_proxy": 10.0,
            "goal_error_m": 100.0,
            "success": 1.0,
        },
        {
            "task_name": "centerline",
            "generator_seed": 42.0,
            "start_t_h": 3.0,
            "method": "SWE-PINN + A*",
            "cost_mode": "time",
            "planner_cost": math.inf,
            "travel_time_h": math.inf,
            "energy_proxy": math.inf,
            "goal_error_m": math.inf,
            "success": 0.0,
        },
        {
            "task_name": "centerline",
            "generator_seed": 43.0,
            "start_t_h": 0.0,
            "method": "DVL-Reactive",
            "cost_mode": "time",
            "planner_cost": 120.0,
            "travel_time_h": 3.0,
            "energy_proxy": 11.0,
            "goal_error_m": 120.0,
            "success": 1.0,
        },
    ]

    aggregates = aggregate_suite_rows(rows)
    pinn_row = next(
        row for row in aggregates if row["task_name"] == "centerline" and row["method"] == "SWE-PINN + A*"
    )
    dvl_row = next(
        row for row in aggregates if row["task_name"] == "centerline" and row["method"] == "DVL-Reactive"
    )

    assert pinn_row["n_cases"] == pytest.approx(2.0)
    assert pinn_row["success_rate"] == pytest.approx(0.5)
    assert pinn_row["mean_travel_time_h"] == pytest.approx(2.0)
    assert pinn_row["mean_energy_proxy"] == pytest.approx(10.0)
    assert dvl_row["success_rate"] == pytest.approx(1.0)
    assert dvl_row["mean_goal_error_m"] == pytest.approx(120.0)
