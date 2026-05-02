"""经典控制 baseline 的单元测试。"""

import numpy as np


def test_path_following_pid_uses_tracker_errors():
    """PathFollowing PID 应读取 PathProgressTracker，而不是退化成零动作。"""
    from algorithms.baseline.classical.path_following.pid import PIDController
    from gym_ocean.config import Config
    from gym_ocean.envs import PathFollowingEnv

    env = PathFollowingEnv(env_config=Config.from_yaml("residual_rl/pf_calm"))
    try:
        env.reset(seed=42)
        controller = PIDController()

        errors = env.tracker.get_errors()
        action = controller.compute_action(env)

        assert action.shape == env.action_space.shape
        assert not np.allclose(action, 0.0)
        assert action[0] > 0.0

        if abs(errors["heading_error"]) > 1e-6:
            assert np.sign(action[1]) == np.sign(errors["heading_error"])
        if abs(errors["pitch_error"]) > 1e-6:
            assert np.sign(action[2]) == np.sign(errors["pitch_error"])
    finally:
        env.close()


def test_hover_pid_uses_current_feedforward():
    """Hover PID 在目标点也应输出抗流控制，而不是只给零/微小动作。"""
    from algorithms.baseline.classical.hover.pid import PIDController
    from gym_ocean.config import Config
    from gym_ocean.envs import HoverEnv

    env = HoverEnv(env_config=Config.from_yaml("residual_rl/hover_moderate"))
    try:
        env.reset(seed=42)
        controller = PIDController()
        controller.set_target(env._target_position)

        action = controller.compute_action(env)

        assert action.shape == env.action_space.shape
        assert action[0] >= controller.min_station_thrust - 1e-6
    finally:
        env.close()


def test_trajectory_tracking_baseline_uses_los_tracker_errors():
    """TrajectoryTracking baseline 应使用 LOS tracker 误差，避免初始大舵角。"""
    from gym_ocean.config import Config
    from gym_ocean.envs import TrajectoryTrackingEnv
    from gym_ocean.envs.wrappers.residual import create_baseline_controller

    env = TrajectoryTrackingEnv(env_config=Config.from_yaml("residual_rl/tt_calm"))
    try:
        env.reset(seed=42)
        controller = create_baseline_controller("trajectory_tracking")

        errors = env.tracker.get_errors()
        action = controller.compute_action(env)

        assert action.shape == env.action_space.shape
        assert action[0] > 0.0
        assert abs(action[1]) < 0.1

        if abs(errors["heading_error"]) > 1e-6:
            assert np.sign(action[1]) == np.sign(errors["heading_error"])
        if abs(errors["pitch_error"]) > 1e-6:
            assert np.sign(action[2]) == np.sign(errors["pitch_error"])
    finally:
        env.close()
