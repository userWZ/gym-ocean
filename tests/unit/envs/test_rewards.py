"""
奖励计算器单元测试。

测试各任务的奖励计算正确性：
- PathFollowingReward
- TerrainFollowingReward
- DataCollectionReward
"""

import numpy as np
import pytest


class TestPathFollowingReward:
    """PathFollowing 奖励计算器测试。"""

    @pytest.fixture
    def reward_model(self):
        """创建 PathFollowingReward 实例。"""
        from gym_ocean.envs.path_following.rewards import PathFollowingReward

        tracking_cfg = {
            "k_cross_track": 1.0,
            "k_heading": 2.0,
            "k_pitch": 2.0,
            "k_progress": 5.0,
            "completion_bonus": 100.0,
        }
        obstacle_cfg = {
            "sonar_range": 25.0,
            "sensor_span": [140, 140],
            "sensor_suite": [15, 15],
        }
        return PathFollowingReward(tracking_cfg, obstacle_cfg, accept_rad=1.0)

    @pytest.mark.unit
    def test_reward_model_creation(self, reward_model):
        """测试奖励模型创建。"""
        assert reward_model is not None
        assert reward_model.k_cross_track == 1.0
        assert reward_model.k_heading == 2.0
        assert reward_model.completion_bonus == 100.0

    @pytest.mark.unit
    def test_reward_reset(self, reward_model):
        """测试奖励模型重置。"""
        reward_model.prev_prog = 50.0
        reward_model._last_action = np.array([1, 0, 0])

        reward_model.reset()

        assert reward_model.prev_prog == 0.0

    @pytest.mark.unit
    def test_reward_compute_basic(self, reward_model):
        """测试基本奖励计算。"""
        state_dict = {
            "cross_track_error": 0.5,
            "chi_error": 0.1,
            "upsilon_error": 0.05,
            "progress": 10.0,
        }
        action = np.array([0.5, 0.0, 0.0])

        components = reward_model.compute(state_dict, action)

        assert isinstance(components, dict)
        assert "tracking" in components

    @pytest.mark.unit
    def test_tracking_reward_decreases_with_error(self, reward_model):
        """测试跟踪奖励随误差增大而减小。"""
        action = np.array([0.5, 0.0, 0.0])

        # 小误差
        state_small_error = {
            "cross_track_error": 0.1,
            "chi_error": 0.05,
            "upsilon_error": 0.02,
            "progress": 5.0,
        }
        reward_model.reset()
        comp_small = reward_model.compute(state_small_error, action)

        # 大误差
        state_large_error = {
            "cross_track_error": 5.0,
            "chi_error": 0.5,
            "upsilon_error": 0.3,
            "progress": 5.0,
        }
        reward_model.reset()
        comp_large = reward_model.compute(state_large_error, action)

        # 大误差应产生更低的奖励
        assert comp_large["tracking"] < comp_small["tracking"]

    @pytest.mark.unit
    def test_progress_reward(self, reward_model):
        """测试进度奖励。"""
        action = np.array([0.5, 0.0, 0.0])

        # 第一步：进度 0 -> 10
        state1 = {
            "cross_track_error": 0.0,
            "chi_error": 0.0,
            "upsilon_error": 0.0,
            "progress": 10.0,
        }
        reward_model.reset()
        comp1 = reward_model.compute(state1, action)

        # 第二步：进度 10 -> 15
        state2 = {
            "cross_track_error": 0.0,
            "chi_error": 0.0,
            "upsilon_error": 0.0,
            "progress": 15.0,
        }
        comp2 = reward_model.compute(state2, action)

        # 有进度时应有正向奖励
        assert comp1["tracking"] > 0
        assert comp2["tracking"] > 0


class TestTrajectoryTrackingReward:
    """TrajectoryTracking 奖励计算器测试。"""

    @pytest.fixture
    def reward_model(self):
        """创建 TrajectoryTrackingReward 实例。"""
        from gym_ocean.envs.trajectory_tracking.rewards import TrajectoryTrackingReward

        tracking_cfg = {
            "completion_bonus": 80.0,
            "collision_penalty": -20.0,
        }
        return TrajectoryTrackingReward(tracking_cfg=tracking_cfg, max_position_error=10.0)

    @pytest.mark.unit
    def test_completion_bonus_requires_terminal_success(self, reward_model):
        """测试 completion bonus 只在真实成功时发放。"""
        action = np.zeros(3, dtype=np.float32)

        fail_components = reward_model.compute(
            {
                "trajectory_complete": True,
                "terminal_goal_reached": False,
                "time_progress": 1.0,
            },
            action,
        )
        assert fail_components["completion"] == 0.0

        reward_model.reset()
        success_components = reward_model.compute(
            {
                "trajectory_complete": True,
                "terminal_goal_reached": True,
                "time_progress": 1.0,
            },
            action,
        )
        assert success_components["completion"] == 80.0


class TestTerrainFollowingReward:
    """TerrainFollowing 奖励计算器测试。"""

    @pytest.fixture
    def reward_model(self):
        """创建 TerrainFollowingReward 实例。"""
        from gym_ocean.envs.terrain_following.rewards import TerrainFollowingReward

        tracking_cfg = {
            "k_cross_track": 1.0,
            "k_heading": 2.0,
            "k_progress": 5.0,
        }
        clearance_cfg = {
            "k_clearance": 3.0,
            "target_clearance": 8.0,
            "clearance_range": [6.0, 10.0],
        }
        obstacle_cfg = {
            "sonar_range": 25.0,
        }
        return TerrainFollowingReward(
            tracking_cfg, clearance_cfg, obstacle_cfg, target_clearance=8.0, accept_rad=1.0
        )

    @pytest.mark.unit
    def test_reward_model_creation(self, reward_model):
        """测试奖励模型创建。"""
        assert reward_model is not None
        assert reward_model.target_clearance == 8.0

    @pytest.mark.unit
    def test_reward_compute_with_clearance(self, reward_model):
        """测试包含高度保持的奖励计算。"""
        state_dict = {
            "cross_track_error": 0.5,
            "chi_error": 0.1,
            "upsilon_error": 0.05,
            "progress": 10.0,
            "clearance": 8.0,  # 正好是目标高度
        }
        action = np.array([0.5, 0.0, 0.0])

        components = reward_model.compute(state_dict, action)

        assert "tracking" in components
        assert "clearance" in components
        assert components["clearance"] > 0.0

    @pytest.mark.unit
    def test_clearance_penalizes_flying_above_target_band(self, reward_model):
        """测试高于目标带时 clearance 奖励转为负值。"""
        high_clearance_reward = reward_model._compute_clearance_v2(20.0)
        target_clearance_reward = reward_model._compute_clearance_v2(8.0)

        assert target_clearance_reward > 0.0
        assert high_clearance_reward < 0.0

    @pytest.mark.unit
    def test_clearance_penalty_uses_k_clearance(self):
        """测试 k_clearance 会影响超出目标带时的惩罚强度。"""
        from gym_ocean.envs.terrain_following.rewards import TerrainFollowingReward

        tracking_cfg = {"k_progress": 5.0}
        obstacle_cfg = {"sonar_range": 25.0}
        weak_penalty = TerrainFollowingReward(
            tracking_cfg,
            {"k_clearance": 0.05, "clearance_range": [6.0, 10.0]},
            obstacle_cfg,
            target_clearance=8.0,
            accept_rad=1.0,
        )
        strong_penalty = TerrainFollowingReward(
            tracking_cfg,
            {"k_clearance": 0.5, "clearance_range": [6.0, 10.0]},
            obstacle_cfg,
            target_clearance=8.0,
            accept_rad=1.0,
        )

        weak_reward = weak_penalty._compute_clearance_v2(20.0)
        strong_reward = strong_penalty._compute_clearance_v2(20.0)

        assert strong_reward < weak_reward

    @pytest.mark.unit
    def test_tracking_penalizes_pitch_error(self, reward_model):
        """测试 tracking 会对 pitch 误差给出额外惩罚。"""
        small_pitch = reward_model._compute_tracking_v2(0.2, 0.1, 0.05, 10.0)
        reward_model.reset()
        large_pitch = reward_model._compute_tracking_v2(0.2, 0.1, 0.6, 10.0)

        assert large_pitch < small_pitch


class TestDataCollectionReward:
    """DataCollection 奖励计算器测试。"""

    @pytest.fixture
    def reward_model(self):
        """创建 DataCollectionReward 实例。"""
        from gym_ocean.envs.data_collection.rewards import DataCollectionReward

        weights = {
            "distance": -0.1,
            "collection": 50.0,
            "collision": -100.0,
            "boundary": -10.0,
            "terrain": -10.0,
            "energy": -0.01,
        }
        border = np.array([200, 200])

        return DataCollectionReward(
            weights=weights,
            x_min=-50,
            x_max=150,
            y_min=-100,
            y_max=100,
            border=border,
            safe_dist=5.0,
            n_nodes=5,
        )

    @pytest.mark.unit
    def test_reward_model_creation(self, reward_model):
        """测试奖励模型创建。"""
        assert reward_model is not None
        assert reward_model.n_nodes == 5

    @pytest.mark.unit
    def test_reward_reset(self, reward_model):
        """测试奖励模型重置。"""
        reward_model.reset()
        # 应该不报错

    @pytest.mark.unit
    def test_reward_compute(self, reward_model):
        """测试奖励计算。"""
        state_dict = {
            "distance_to_target": 10.0,
            "collected": False,
            "collided": False,
            "position": np.array([50, 0, -10]),
        }
        action = np.array([0.5, 0.0, 0.0])

        reward, info = reward_model.compute(state_dict, action)

        assert isinstance(reward, (int, float))
        assert isinstance(info, dict)


class TestRewardIntegration:
    """奖励系统集成测试。"""

    @pytest.mark.unit
    def test_path_following_env_rewards(self):
        """测试 PathFollowingEnv 的奖励计算集成。"""
        from gym_ocean.envs import PathFollowingEnv

        env = PathFollowingEnv()
        obs, info = env.reset(seed=42)

        action = np.array([0.5, 0.0, 0.0])
        obs, reward, terminated, truncated, info = env.step(action)

        assert isinstance(reward, (int, float))
        assert np.isfinite(reward)
        assert "reward_terms" in info

        env.close()

    @pytest.mark.unit
    def test_hover_env_rewards(self):
        """测试 HoverEnv 的奖励计算集成。"""
        from gym_ocean.envs import HoverEnv

        env = HoverEnv()
        obs, info = env.reset(seed=42)

        action = np.array([0.5, 0.0, 0.0])
        obs, reward, terminated, truncated, info = env.step(action)

        assert isinstance(reward, (int, float))
        assert np.isfinite(reward)

        env.close()
