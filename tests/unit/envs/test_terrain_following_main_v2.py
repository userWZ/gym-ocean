"""TerrainFollowing 主实现 v2 合同测试。"""

import numpy as np
import pytest


def test_terrain_route_progress_ignores_vertical_error():
    """同一 XY 位置不同 z 时，地形跟踪进度投影应保持一致。"""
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


def test_terrain_following_default_is_v2_standard_config():
    """terrain_following/default 不再启用 v1 的 energy/smoothness 任务奖励。"""
    from gym_ocean.config import Config

    config = Config.from_yaml("terrain_following/default")
    forbidden_rewards = {"energy", "smoothness", "obstacle_avoidance", "completion"}

    assert config.task == "terrain_following"
    assert config.task_config.observe_components == ["vehicle", "current", "fls"]
    assert forbidden_rewards.isdisjoint(set(config.rewards))
    assert forbidden_rewards.isdisjoint(set(config.reward_weights))
    assert config.task_config.min_clearance_band_occupancy == pytest.approx(0.85)
    assert config.task_config.success_progress_ratio == pytest.approx(0.98)


def test_terrain_following_default_reset_step_v2_metrics():
    """公开 terrain_following/default 应能 reset/step 并暴露 v2 诊断指标。"""
    import gym_ocean

    env = gym_ocean.make("terrain_following/default")
    try:
        obs, info = env.reset(seed=42)
        assert env.observation_space.contains(obs)
        assert info["task_name"] == "terrain_following"
        assert info["task"]["route_feasibility"]["min_target_clearance"] > 0.0

        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert "cost_terms" not in info

        metrics = info["task_metrics"]
        assert "clearance_band_occupancy" in metrics
        assert "progress_ratio" in metrics
        assert "route_feasibility" in metrics
    finally:
        env.close()
