import pytest

from algorithms.swe_pinn.run_optimal_planning_comparison import choose_reactive_action


@pytest.mark.unit
def test_dvl_reactive_compensates_cross_current():
    u_cmd, v_cmd, vr = choose_reactive_action(
        goal_dx=1.0,
        goal_dy=0.0,
        u_curr=0.0,
        v_curr=0.4,
        speed_levels=[1.0],
        mode="time",
    )

    assert vr == pytest.approx(1.0)
    assert u_cmd > 0.0
    assert v_cmd < 0.0
    assert abs(v_cmd + 0.4) < 0.03


@pytest.mark.unit
def test_dvl_reactive_time_and_energy_modes_choose_different_speeds():
    time_action = choose_reactive_action(
        goal_dx=1.0,
        goal_dy=0.0,
        u_curr=0.0,
        v_curr=0.0,
        speed_levels=[1.0, 2.0],
        mode="time",
    )
    energy_action = choose_reactive_action(
        goal_dx=1.0,
        goal_dy=0.0,
        u_curr=0.0,
        v_curr=0.0,
        speed_levels=[1.0, 2.0],
        mode="energy",
    )

    assert time_action[2] == pytest.approx(2.0)
    assert energy_action[2] == pytest.approx(1.0)
