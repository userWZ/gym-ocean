import math

import pytest

from algorithms.swe_pinn.planner_astar import TimeExpandedAStar


def zero_flow(_: float, __: float, ___: float):
    return 0.0, 0.0


def reversing_flow(_: float, __: float, t_h: float):
    if t_h < 1.0:
        return -1.5, 0.0
    return 1.5, 0.0


@pytest.mark.unit
def test_energy_mode_is_time_mode_scaled_under_fixed_speed():
    common_kwargs = dict(
        bounds_x=(-100.0, 2000.0),
        bounds_y=(-500.0, 500.0),
        get_velocity_func=zero_flow,
        auv_nominal_speed=1.5,
        grid_resolution=25.0,
        time_step_h=0.1,
        speed_levels=[1.5],
    )

    time_planner = TimeExpandedAStar(cost_mode="time", **common_kwargs)
    energy_planner = TimeExpandedAStar(cost_mode="energy", **common_kwargs)

    time_path, time_cost = time_planner.plan(0.0, 0.0, 1080.0, 0.0, goal_tolerance=10.0, max_expansions=2000)
    energy_path, energy_cost = energy_planner.plan(
        0.0, 0.0, 1080.0, 0.0, goal_tolerance=10.0, max_expansions=2000
    )

    assert time_path
    assert energy_path
    assert time_path[-1]["t_h"] == pytest.approx(energy_path[-1]["t_h"], rel=1e-6)
    assert energy_cost == pytest.approx((1.5 ** 3) * time_cost, rel=1e-6)
    assert all(node["vr"] == pytest.approx(1.5) for node in time_path[1:])
    assert all(node["vr"] == pytest.approx(1.5) for node in energy_path[1:])


@pytest.mark.unit
def test_speed_levels_create_distinct_time_and_energy_policies():
    planner_kwargs = dict(
        bounds_x=(-100.0, 2000.0),
        bounds_y=(-500.0, 500.0),
        get_velocity_func=zero_flow,
        auv_nominal_speed=1.5,
        grid_resolution=25.0,
        time_step_h=0.1,
        speed_levels=[1.0, 2.0],
    )

    time_planner = TimeExpandedAStar(cost_mode="time", **planner_kwargs)
    energy_planner = TimeExpandedAStar(cost_mode="energy", **planner_kwargs)

    time_path, time_cost = time_planner.plan(0.0, 0.0, 1000.0, 0.0, goal_tolerance=10.0, max_expansions=2000)
    energy_path, energy_cost = energy_planner.plan(
        0.0, 0.0, 1000.0, 0.0, goal_tolerance=10.0, max_expansions=2000
    )

    assert time_path
    assert energy_path

    time_vrs = {round(node["vr"], 6) for node in time_path[1:]}
    energy_vrs = {round(node["vr"], 6) for node in energy_path[1:]}

    assert time_vrs == {2.0}
    assert energy_vrs == {1.0}
    assert time_path[-1]["t_h"] < energy_path[-1]["t_h"]
    assert energy_cost < (2.0 ** 3) * time_cost
    assert math.hypot(1000.0 - time_path[-1]["x"], time_path[-1]["y"]) <= 10.0
    assert math.hypot(1000.0 - energy_path[-1]["x"], energy_path[-1]["y"]) <= 10.0


@pytest.mark.unit
def test_wait_action_unlocks_time_varying_flow_solution():
    common_kwargs = dict(
        bounds_x=(-500.0, 2000.0),
        bounds_y=(-500.0, 500.0),
        get_velocity_func=reversing_flow,
        auv_nominal_speed=1.0,
        grid_resolution=50.0,
        time_step_h=0.5,
        speed_levels=[1.0],
        cost_mode="time",
    )

    no_wait_planner = TimeExpandedAStar(allow_wait=False, **common_kwargs)
    wait_planner = TimeExpandedAStar(allow_wait=True, **common_kwargs)

    no_wait_path, no_wait_cost = no_wait_planner.plan(
        0.0, 0.0, 1000.0, 0.0, goal_tolerance=20.0, max_expansions=500
    )
    wait_path, wait_cost = wait_planner.plan(
        0.0, 0.0, 1000.0, 0.0, goal_tolerance=20.0, max_expansions=500
    )

    assert no_wait_path == []
    assert no_wait_cost == 0.0
    assert wait_path
    assert wait_path[-1]["x"] >= 980.0
    assert wait_cost > 3600.0
    assert any(
        node["u_cmd"] == pytest.approx(0.0) and node["v_cmd"] == pytest.approx(0.0)
        for node in wait_path[1:3]
    )
