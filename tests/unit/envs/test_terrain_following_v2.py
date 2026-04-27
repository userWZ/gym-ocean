"""TerrainFollowingV2Env 单元测试。"""

import gymnasium as gym
import numpy as np
import pytest


def test_terrain_route_progress_ignores_vertical_error():
    """同一 XY 位置不同 z 时，v2 进度投影应保持一致。"""
    from gym_ocean.environment.terrain import Terrain
    from gym_ocean.envs.components.navigation import TerrainProgressTracker, TerrainRouteProfile

    terrain = Terrain.generate_flat(
        x_bounds=(-10, 120),
        y_bounds=(-20, 20),
        seafloor_z=-50.0,
    )
    route = TerrainRouteProfile(
        np.array([[0.0, 0.0], [100.0, 0.0]]),
        terrain,
        target_clearance=10.0,
        clearance_range=(8.0, 12.0),
    )

    tracker_low = TerrainProgressTracker(route)
    tracker_high = TerrainProgressTracker(route)
    tracker_low.update(np.array([20.0, 3.0, -42.0]), None, np.zeros(3))
    tracker_high.update(np.array([20.0, 3.0, -25.0]), None, np.zeros(3))

    assert tracker_low.progress == pytest.approx(tracker_high.progress, abs=1e-5)
    assert tracker_low.cross_track_error == pytest.approx(tracker_high.cross_track_error)


def test_terrain_route_tracker_accepts_column_vectors():
    """tracker 应将列向量规整为物理 1D 向量，避免训练子进程中形状漂移。"""
    from gym_ocean.environment.terrain import Terrain
    from gym_ocean.envs.components.navigation import TerrainProgressTracker, TerrainRouteProfile

    terrain = Terrain.generate_flat(
        x_bounds=(-10, 120),
        y_bounds=(-20, 20),
        seafloor_z=-50.0,
    )
    route = TerrainRouteProfile(
        np.array([[0.0, 0.0], [100.0, 0.0]]),
        terrain,
        target_clearance=10.0,
        clearance_range=(8.0, 12.0),
    )
    tracker = TerrainProgressTracker(route)

    result = tracker.update(
        np.array([[20.0], [3.0], [-40.0]]),
        np.array([[1.2], [0.0], [0.0]]),
        np.zeros((3, 1)),
    )

    assert result["progress"] == pytest.approx(20.0)
    assert result["cross_track_error"] == pytest.approx(3.0)
    assert result["speed_error"] == pytest.approx(0.3)


def test_terrain_route_target_clearance_is_terrain_derived():
    """目标 z 应由海床高度和目标 clearance 派生。"""
    from gym_ocean.environment.terrain import Terrain
    from gym_ocean.envs.components.navigation import TerrainRouteProfile

    terrain = Terrain.generate_flat(
        x_bounds=(-10, 120),
        y_bounds=(-20, 20),
        seafloor_z=-50.0,
    )
    route = TerrainRouteProfile(
        np.array([[0.0, 0.0], [100.0, 0.0]]),
        terrain,
        target_clearance=10.0,
        clearance_range=(8.0, 12.0),
    )

    point = route(50.0)
    assert point[2] == pytest.approx(-40.0)
    assert terrain.get_clearance(point[0], point[1], point[2]) == pytest.approx(10.0)


def test_terrain_following_v2_config_loads_and_make_works():
    """v2 配置应能通过统一工厂创建新环境。"""
    import gym_ocean
    from gym_ocean.config import Config
    from gym_ocean.envs import TerrainFollowingV2Env

    config = Config.from_yaml("terrain_following_v2/default")
    assert config.task == "terrain_following_v2"

    env = gym_ocean.make("terrain_following_v2/default")
    try:
        assert isinstance(env, TerrainFollowingV2Env)
    finally:
        env.close()


def test_terrain_following_v2_complex_no_obstacles_config():
    """复杂评估 preset 应提高地形/洋流/路线难度，但不生成障碍物。"""
    import gym_ocean
    from gym_ocean.config import Config

    config = Config.from_yaml("terrain_following_v2/benchmarks/complex_no_obstacles")
    assert config.task == "terrain_following_v2"
    assert config.env.terrain.preset == "complex"
    assert config.env.current.preset == "eddy_rich"
    assert config.task_config.obstacles.preset == "none"
    assert config.task_config.obstacles.count == 0
    assert config.task_config.path.n_waypoints > 10
    assert config.task_config.path.spread > 180.0

    env = gym_ocean.make("terrain_following_v2/benchmarks/complex_no_obstacles")
    try:
        obs, info = env.reset(seed=42)
        assert env.observation_space.contains(obs)
        assert len(env.obstacles) == 0
        assert info["task"]["path_length"] > 180.0
        assert info["task"]["route_feasibility"]["min_target_clearance"] > 0.0
    finally:
        env.close()


def test_terrain_following_v2_gym_registration_reset_step():
    """公开 Gymnasium id 应能 reset/step，观测需落在空间内。"""
    import gym_ocean  # noqa: F401  # 触发注册

    env = gym.make("Ocean-TerrainFollowing-v2")
    try:
        obs, info = env.reset(seed=42)
        assert env.observation_space.contains(obs)
        assert info["task_name"] == "terrain_following_v2"
        assert info["task"]["route_feasibility"]["min_target_clearance"] > 0.0

        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        metrics = info["task_metrics"]
        assert "clearance_band_occupancy" in metrics
        assert "progress_ratio" in metrics
    finally:
        env.close()


def test_terrain_following_v2_uses_wide_physical_clearance_bounds():
    """v2 使用真实物理 clearance，观测空间不应沿用旧版 30m 窄上界。"""
    from gym_ocean.config import Config
    from gym_ocean.envs import TerrainFollowingV2Env

    env = TerrainFollowingV2Env(env_config=Config.from_yaml("terrain_following_v2/default"))
    try:
        assert env.observation_space.high[-1] >= 100.0
        assert env.observation_space.high[-2] >= 100.0
    finally:
        env.close()


def test_terrain_following_v2_terminal_success_requires_occupancy():
    """到终点但整段 clearance 占有率不足时不应算成功。"""
    from gym_ocean.config import Config
    from gym_ocean.envs import TerrainFollowingV2Env

    env = TerrainFollowingV2Env(env_config=Config.from_yaml("terrain_following_v2/default"))
    try:
        env.reset(seed=7)
        state = {
            "progress": env.path.length,
            "progress_ratio": 1.0,
            "path_length": env.path.length,
            "goal_distance": 0.0,
            "clearance": env._target_clearance,
            "target_clearance": env._target_clearance,
            "clearance_within_target_band": True,
            "clearance_band_occupancy": 0.25,
        }
        assert env._is_terminated(state) is False
        assert env._is_truncated(state) is True
        assert env.get_termination_reason().value == "altitude_exceeded"
    finally:
        env.close()


def test_terrain_following_v2_success_is_not_also_truncated():
    """成功终止后不应再被同一步标记为 truncated。"""
    from gym_ocean.config import Config
    from gym_ocean.envs import TerrainFollowingV2Env

    env = TerrainFollowingV2Env(env_config=Config.from_yaml("terrain_following_v2/default"))
    try:
        env.reset(seed=8)
        state = {
            "progress": env.path.length,
            "progress_ratio": 1.0,
            "path_length": env.path.length,
            "goal_distance": 0.0,
            "clearance": env._target_clearance,
            "target_clearance": env._target_clearance,
            "clearance_within_target_band": True,
            "clearance_band_occupancy": 1.0,
        }
        assert env._is_terminated(state) is True
        assert env._is_truncated(state) is False
        assert env.get_termination_reason().value == "success"
    finally:
        env.close()
