"""
奖励计算器单元测试。

测试各任务的奖励计算正确性：
- PathFollowingReward
- TerrainFollowingReward
- DataCollectionReward
"""

import numpy as np
import pytest


class TestDockingRewardV4:
    """Docking v4 奖励计算测试。"""

    def _make_reward(self, cls):
        return cls(
            weights={
                "distance": 0.7,
                "alignment": -0.7,
                "speed": -0.5,
                "corridor": 0.2,
                "collision": -20.0,
                "contact": 250.0,
            },
            docking_distance_threshold=1.0,
            alignment_threshold=np.deg2rad(10.0),
            max_distance=20.0,
            cruise_speed=0.7,
            max_contact_velocity=0.3,
            max_roll=1.05,
            max_pitch=1.22,
            approach_cone_angle=30.0,
            funnel_half_length=2.0,
            funnel_half_width=0.5,
        )

    @pytest.mark.unit
    def test_v4_adds_terminal_readiness_for_good_near_contact_state(self):
        from gym_ocean.envs.docking.rewards import DockingRewardV4

        reward_model = self._make_reward(DockingRewardV4)
        reward, info = reward_model.compute(
            {
                "docking_distance": 0.8,
                "docking_alignment": np.deg2rad(4.0),
                "approach_speed": 0.2,
                "cone_deviation": np.deg2rad(2.0),
                "contact_speed": 0.2,
                "lateral_distance": 0.05,
                "along_distance": 0.8,
                "entry_angle": 0.0,
                "attitude": np.zeros(3),
            },
            np.array([0.0, 0.0, 0.0]),
        )

        assert reward > 0.0
        assert info["r_terminal_readiness"] > 0.0
        assert info["terminal_readiness"] > 0.0

    @pytest.mark.unit
    def test_v4_penalizes_overspeed_contact_more_than_v3(self):
        from gym_ocean.envs.docking.rewards import DockingReward, DockingRewardV4

        state = {
            "docking_distance": 0.95,
            "docking_alignment": np.deg2rad(4.0),
            "approach_speed": 0.35,
            "cone_deviation": np.deg2rad(2.0),
            "contact_speed": 0.34,
            "lateral_distance": 0.05,
            "along_distance": 0.95,
            "entry_angle": 0.0,
            "attitude": np.zeros(3),
        }
        action = np.array([0.0, 0.0, 0.0])

        reward_v3, _ = self._make_reward(DockingReward).compute(state, action)
        reward_v4, info_v4 = self._make_reward(DockingRewardV4).compute(state, action)

        assert "r_contact_overspeed_guard" in info_v4
        assert reward_v4 < reward_v3

    @pytest.mark.unit
    def test_v3_attitude_guard_penalizes_near_limit_failures(self):
        from gym_ocean.envs.docking.rewards import DockingReward

        reward_model = DockingReward(
            weights={
                "distance": 1.0,
                "alignment": -0.3,
                "speed": -0.1,
                "corridor": 0.1,
                "attitude_guard": -80.0,
                "collision": -20.0,
                "contact": 200.0,
            },
            docking_distance_threshold=1.0,
            alignment_threshold=np.deg2rad(10.0),
            max_distance=30.0,
            cruise_speed=1.2,
            max_contact_velocity=0.3,
            max_roll=1.05,
            max_pitch=1.22,
            attitude_guard_soft_ratio=0.7,
        )

        state = {
            "docking_distance": 3.0,
            "docking_alignment": np.deg2rad(8.0),
            "approach_speed": 0.4,
            "cone_deviation": np.deg2rad(5.0),
            "contact_speed": 0.4,
            "lateral_distance": 0.1,
            "along_distance": 3.0,
            "entry_angle": 0.0,
            "attitude": np.array([0.0, 1.22, 0.0]),
        }

        reward, info = reward_model.compute(state, np.zeros(3))

        assert info["r_attitude_guard"] == pytest.approx(-80.0)
        assert info["attitude_guard_ratio"] == pytest.approx(1.0)
        assert reward < 0.0

        reward_model.reset()
        state["attitude"] = np.array([0.0, 2.44, 0.0])
        _, overshoot_info = reward_model.compute(state, np.zeros(3))

        assert overshoot_info["r_attitude_guard"] == pytest.approx(-80.0)
        assert overshoot_info["attitude_guard_ratio"] == pytest.approx(2.0)

    @pytest.mark.unit
    def test_v3_overspeed_contact_is_negative_failure_reward(self):
        from gym_ocean.envs.docking.rewards import DockingReward

        reward_model = DockingReward(
            weights={
                "distance": 0.8,
                "alignment": -0.6,
                "speed": -0.3,
                "corridor": 0.2,
                "collision": -20.0,
                "out_of_bounds": -80.0,
                "contact": 250.0,
            },
            docking_distance_threshold=1.0,
            alignment_threshold=np.deg2rad(10.0),
            max_distance=20.0,
            cruise_speed=0.8,
            max_contact_velocity=0.3,
        )

        reward, info = reward_model.compute(
            {
                "docking_distance": 0.8,
                "docking_alignment": np.deg2rad(4.0),
                "approach_speed": 0.35,
                "cone_deviation": np.deg2rad(2.0),
                "contact_speed": 0.36,
                "lateral_distance": 0.05,
                "along_distance": 0.8,
                "entry_angle": 0.0,
                "attitude": np.zeros(3),
            },
            np.zeros(3),
        )

        assert info["contact_overspeed_ratio"] == pytest.approx(0.2)
        assert info["r_contact"] < 0.0
        assert reward < 0.0

    @pytest.mark.unit
    def test_v3_out_of_bounds_failure_cannot_stay_positive(self):
        from gym_ocean.envs.docking.rewards import DockingReward

        reward_model = DockingReward(
            weights={
                "distance": 1.0,
                "alignment": -0.3,
                "speed": -0.1,
                "corridor": 0.1,
                "collision": -20.0,
                "out_of_bounds": -80.0,
                "contact": 200.0,
            },
            docking_distance_threshold=1.0,
            alignment_threshold=np.deg2rad(10.0),
            max_distance=30.0,
            cruise_speed=1.2,
            max_contact_velocity=0.3,
        )

        reward, info = reward_model.compute(
            {
                "docking_distance": 30.03,
                "docking_alignment": np.deg2rad(8.0),
                "approach_speed": 0.4,
                "cone_deviation": np.deg2rad(5.0),
                "contact_speed": 0.4,
                "lateral_distance": 0.1,
                "along_distance": 30.03,
                "entry_angle": 0.0,
                "attitude": np.zeros(3),
            },
            np.zeros(3),
        )

        assert info["r_out_of_bounds"] <= -80.0
        assert reward < 0.0

    @pytest.mark.unit
    def test_v3_gated_distance_blocks_near_dock_misalignment_reward(self):
        from gym_ocean.envs.docking.rewards import DockingReward

        reward_model = DockingReward(
            weights={
                "distance": 0.8,
                "alignment": -0.6,
                "speed": -0.3,
                "corridor": 0.2,
                "collision": -20.0,
                "out_of_bounds": -80.0,
                "contact": 250.0,
            },
            docking_distance_threshold=1.0,
            alignment_threshold=np.deg2rad(10.0),
            max_distance=20.0,
            cruise_speed=0.8,
            max_contact_velocity=0.3,
            distance_reward_mode="gated",
        )

        reward, info = reward_model.compute(
            {
                "docking_distance": 1.2,
                "docking_alignment": np.deg2rad(55.0),
                "approach_speed": 0.6,
                "cone_deviation": np.deg2rad(45.0),
                "contact_speed": 0.6,
                "lateral_distance": 1.0,
                "along_distance": 1.2,
                "entry_angle": 0.6,
                "attitude": np.zeros(3),
            },
            np.zeros(3),
        )

        assert info["distance_dense_gate"] == pytest.approx(0.0)
        assert info["r_distance"] == pytest.approx(0.0)
        assert reward < 0.0

    @pytest.mark.unit
    def test_v3_gated_distance_keeps_ready_approach_signal(self):
        from gym_ocean.envs.docking.rewards import DockingReward

        reward_model = DockingReward(
            weights={
                "distance": 0.8,
                "alignment": -0.6,
                "speed": -0.3,
                "corridor": 0.2,
                "collision": -20.0,
                "out_of_bounds": -80.0,
                "contact": 250.0,
            },
            docking_distance_threshold=1.0,
            alignment_threshold=np.deg2rad(10.0),
            max_distance=20.0,
            cruise_speed=0.8,
            max_contact_velocity=0.3,
            distance_reward_mode="gated",
        )

        reward, info = reward_model.compute(
            {
                "docking_distance": 0.8,
                "docking_alignment": np.deg2rad(4.0),
                "approach_speed": 0.2,
                "cone_deviation": np.deg2rad(2.0),
                "contact_speed": 0.2,
                "lateral_distance": 0.05,
                "along_distance": 0.8,
                "entry_angle": 0.0,
                "attitude": np.zeros(3),
            },
            np.zeros(3),
        )

        assert 0.0 < info["distance_dense_gate"] <= 1.0
        assert info["r_distance"] > 0.0
        assert reward > 0.0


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
        assert reward_model.k_pitch == 2.0

    @pytest.mark.unit
    def test_reward_reset(self, reward_model):
        """测试奖励模型重置。"""
        reward_model.prev_prog = 50.0
        reward_model.prev_action = np.array([1, 0, 0])

        reward_model.reset()

        assert reward_model.prev_prog == 0.0
        assert reward_model.prev_action is None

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
        assert comp1["tracking"] == pytest.approx(50.0)
        assert comp2["tracking"] == pytest.approx(25.0)

    @pytest.mark.unit
    def test_tracking_reward_penalizes_pitch_error(self, reward_model):
        """3D path reward 应惩罚垂向/俯仰跟踪误差。"""
        action = np.array([0.0, 0.0, 0.0])
        reward_model.reset()
        flat = reward_model.compute(
            {
                "cross_track_error": 0.0,
                "chi_error": 0.0,
                "upsilon_error": 0.0,
                "progress": 0.0,
            },
            action,
        )

        reward_model.reset()
        pitched = reward_model.compute(
            {
                "cross_track_error": 0.0,
                "chi_error": 0.0,
                "upsilon_error": 0.5,
                "progress": 0.0,
            },
            action,
        )

        assert pitched["tracking"] < flat["tracking"]
        assert pitched["tracking"] == pytest.approx(-0.5)

    @pytest.mark.unit
    def test_control_quality_penalizes_action_change_and_effort(self, reward_model):
        """参照 PathColav3d，动作变化和控制幅值都应有弱惩罚。"""
        reward_model.reset()
        state = {
            "cross_track_error": 0.0,
            "chi_error": 0.0,
            "upsilon_error": 0.0,
            "progress": 0.0,
            "power": 0.0,
        }

        first = reward_model.compute(state, np.array([0.0, 0.0, 0.0]))
        second = reward_model.compute(state, np.array([1.0, 0.0, 0.0]))

        assert first["control_quality"] == pytest.approx(0.0)
        assert second["control_quality"] == pytest.approx(-0.15)

    @pytest.mark.unit
    def test_motion_stability_penalizes_pitch_attitude(self, reward_model):
        """运动稳定性应同时惩罚 roll 和 pitch，而不是只看 roll。"""
        components = reward_model.compute(
            {
                "cross_track_error": 0.0,
                "chi_error": 0.0,
                "upsilon_error": 0.0,
                "progress": 0.0,
                "attitude": np.array([0.0, 1.0, 0.0]),
                "yaw_rate": 0.0,
            },
            np.array([0.0, 0.0, 0.0]),
        )

        assert components["motion_stability"] == pytest.approx(-0.1)

    @pytest.mark.unit
    def test_reached_goal_does_not_add_terminal_reward(self, reward_model):
        """path_following 的 success 事件不参与 dense reward。"""
        action = np.array([0.5, 0.0, 0.0])
        state = {
            "cross_track_error": 0.0,
            "chi_error": 0.0,
            "progress": 10.0,
            "reached_goal": True,
            "waypoint_just_passed": False,
        }

        reward_model.reset()
        components = reward_model.compute(state, action)

        assert components["waypoint_bonus"] == 0.0
        assert components["tracking"] == pytest.approx(50.0)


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

    @pytest.mark.unit
    def test_tracking_reward_includes_raw_error_progress(self):
        """测试位置误差下降按米制差分加入 tracking。"""
        from gym_ocean.envs.trajectory_tracking.rewards import TrajectoryTrackingReward

        reward_model = TrajectoryTrackingReward(
            tracking_cfg={
                "k_position": 0.0,
                "k_velocity": 0.0,
                "k_heading": 0.0,
                "k_error_progress": 1.0,
            },
            max_position_error=10.0,
        )
        action = np.zeros(3, dtype=np.float32)

        first = reward_model.compute(
            {
                "position_error_magnitude": 10.0,
                "velocity_error_magnitude": 0.0,
                "heading_error": 0.0,
            },
            action,
        )
        second = reward_model.compute(
            {
                "position_error_magnitude": 8.0,
                "velocity_error_magnitude": 0.0,
                "heading_error": 0.0,
            },
            action,
        )

        assert first["tracking"] == pytest.approx(0.0)
        assert second["tracking"] == pytest.approx(2.0)


class TestTargetTrackingReward:
    """TargetTracking 奖励计算器测试。"""

    @pytest.mark.unit
    def test_range_tracking_includes_raw_distance_error_progress(self):
        """测试距离误差下降按米制差分加入 range_tracking。"""
        from gym_ocean.envs.target_tracking.rewards import TargetTrackingReward

        reward_model = TargetTrackingReward(
            range_cfg={
                "distance_sigma": 1.0,
                "k_range_progress": 0.5,
                "time_penalty": 0.0,
            },
            max_distance=80.0,
        )
        action = np.zeros(3, dtype=np.float32)

        first_components, first_info = reward_model.compute(
            {"distance_error": 10.0, "distance_to_target": 22.0},
            action,
        )
        second_components, second_info = reward_model.compute(
            {"distance_error": 8.0, "distance_to_target": 20.0},
            action,
        )

        assert first_info["range_progress"] == pytest.approx(0.0)
        assert second_info["range_progress"] == pytest.approx(2.0)
        assert second_components["range_tracking"] > first_components["range_tracking"]

    @pytest.mark.unit
    def test_collision_component_penalizes_low_seafloor_clearance(self):
        """测试未碰撞但离底不足时 collision 分量提前给负奖励。"""
        from gym_ocean.envs.target_tracking.rewards import TargetTrackingReward

        reward_model = TargetTrackingReward(
            range_cfg={
                "safe_clearance": 8.0,
                "clearance_penalty_scale": 4.0,
            },
            max_distance=80.0,
        )
        components, _ = reward_model.compute(
            {
                "distance_error": 0.0,
                "distance_to_target": 12.0,
                "seafloor_clearance": 4.0,
            },
            np.zeros(3, dtype=np.float32),
        )

        assert components["collision"] == pytest.approx(-2.0)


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

    @pytest.mark.unit
    def test_clearance_out_of_band_penalty_is_explicit(self):
        """离开 clearance band 时应有固定负项，避免贴边刷分。"""
        from gym_ocean.envs.terrain_following.rewards import TerrainFollowingReward

        reward_model = TerrainFollowingReward(
            tracking_cfg={},
            clearance_cfg={
                "clearance_range": (6.0, 10.0),
                "k_clearance": 0.1,
                "k_above": 0.4,
                "out_of_band_penalty": 0.5,
            },
            obstacle_cfg={},
            target_clearance=8.0,
            accept_rad=1.0,
        )

        assert reward_model._compute_clearance(8.0) > 0.0
        assert reward_model._compute_clearance(10.1) < -0.5

    @pytest.mark.unit
    def test_time_penalty_and_pitch_attitude_are_optional_components(self):
        """时间成本与实际 pitch 惩罚默认可选，由 terrain preset 显式启用。"""
        from gym_ocean.envs.terrain_following.rewards import TerrainFollowingReward

        reward_model = TerrainFollowingReward(
            tracking_cfg={
                "k_progress": 0.0,
                "k_pitch_attitude": 0.5,
                "time_penalty": 0.2,
            },
            clearance_cfg={"max_reward": 0.0},
            obstacle_cfg={},
            target_clearance=8.0,
            accept_rad=1.0,
        )

        components = reward_model.compute(
            {
                "progress": 0.0,
                "clearance": 8.0,
                "attitude": np.array([0.0, 1.0, 0.0]),
            },
            np.zeros(3, dtype=np.float32),
        )

        assert components["time_penalty"] == pytest.approx(-0.2)
        assert components["roll_stability"] == pytest.approx(-0.5)

    @pytest.mark.unit
    def test_tracking_soft_boundary_penalty_discourages_near_failure_states(self):
        """接近 cross-track / heading 失败边界时，应额外压低 tracking reward。"""
        from gym_ocean.envs.terrain_following.rewards import TerrainFollowingReward

        reward_model = TerrainFollowingReward(
            tracking_cfg={
                "k_cross_track": 0.0,
                "k_heading": 0.0,
                "k_progress": 0.0,
                "max_cross_track": 10.0,
                "cross_track_soft_limit_ratio": 0.5,
                "cross_track_boundary_penalty": 4.0,
                "heading_soft_limit": 1.0,
                "heading_boundary_penalty": 3.0,
            },
            clearance_cfg={"max_reward": 0.0},
            obstacle_cfg={},
            target_clearance=8.0,
            accept_rad=1.0,
        )

        safe = reward_model.compute(
            {
                "cross_track_error": 4.0,
                "chi_error": 0.5,
                "progress": 0.0,
                "clearance": 8.0,
            },
            np.zeros(3, dtype=np.float32),
        )
        near_failure = reward_model.compute(
            {
                "cross_track_error": 10.0,
                "chi_error": 2.0,
                "progress": 0.0,
                "clearance": 8.0,
            },
            np.zeros(3, dtype=np.float32),
        )

        assert safe["tracking"] == pytest.approx(0.0)
        assert near_failure["tracking"] < -4.0

    @pytest.mark.unit
    def test_failure_guard_penalizes_hard_failure_boundaries(self):
        """触碰硬失败边界时，应显式给出失败负反馈。"""
        from gym_ocean.envs.terrain_following.rewards import TerrainFollowingReward

        reward_model = TerrainFollowingReward(
            tracking_cfg={
                "k_cross_track": 0.0,
                "k_heading": 0.0,
                "k_progress": 0.0,
                "max_cross_track": 10.0,
                "heading_failure_limit": 2.0,
                "failure_guard_penalty": 2500.0,
            },
            clearance_cfg={
                "clearance_range": (6.0, 10.0),
                "critical_threshold": 2.0,
                "max_reward": 0.0,
            },
            obstacle_cfg={},
            target_clearance=8.0,
            accept_rad=1.0,
        )

        action = np.zeros(3, dtype=np.float32)
        safe = reward_model.compute(
            {
                "cross_track_error": 5.0,
                "chi_error": 1.0,
                "progress": 0.0,
                "clearance": 8.0,
            },
            action,
        )
        cross_track_failed = reward_model.compute(
            {
                "cross_track_error": 10.0,
                "chi_error": 1.0,
                "progress": 0.0,
                "clearance": 8.0,
            },
            action,
        )
        heading_failed = reward_model.compute(
            {
                "cross_track_error": 5.0,
                "chi_error": 2.0,
                "progress": 0.0,
                "clearance": 8.0,
            },
            action,
        )
        clearance_failed = reward_model.compute(
            {
                "cross_track_error": 5.0,
                "chi_error": 1.0,
                "progress": 0.0,
                "clearance": 2.0,
            },
            action,
        )

        assert safe["failure_guard"] == pytest.approx(0.0)
        assert cross_track_failed["failure_guard"] == pytest.approx(-2500.0)
        assert heading_failed["failure_guard"] == pytest.approx(-2500.0)
        assert clearance_failed["failure_guard"] == pytest.approx(-2500.0)

    @pytest.mark.unit
    def test_progress_reward_uses_arc_length_meters(self, reward_model):
        """地形进度奖励使用米制弧长，由配置权重控制量级。"""
        action = np.array([0.5, 0.0, 0.0])
        reward_model.reset()

        components = reward_model.compute(
            {
                "cross_track_error": 0.0,
                "chi_error": 0.0,
                "upsilon_error": 0.0,
                "progress": 20.0,
                "clearance": 8.0,
            },
            action,
        )

        # tracking 只包含米制进度项：20m * k_progress(5.0)
        assert components["tracking"] == pytest.approx(100.0)


class TestWaypointNavReward:
    """WaypointNav 奖励计算器测试。"""

    def _make_reward(self):
        from gym_ocean.envs.waypoint_nav.rewards import WaypointNavReward

        return WaypointNavReward(
            progress_cfg={"speed_target": 1.5, "speed_scale": 1.0},
            proximity_cfg={"scale_dist": 30.0},
            n_waypoints=3,
            waypoint_threshold=0.1,
            max_leg_distance=150.0,
        )

    @pytest.mark.unit
    def test_speed_reward_uses_true_waypoint_distance_gate(self):
        reward_model = self._make_reward()
        action = np.array([0.5, 0.0, 0.0])
        base_state = {
            "wp_direction": np.array([1.0, 0.0, 0.0]),  # env 提供单位方向
            "velocity": np.array([1.5, 0.0, 0.0]),
            "attitude": np.array([0.0, 0.0, 0.0]),
            "wp_just_reached": False,
            "all_reached": False,
        }

        far_components, _ = reward_model.compute(
            {**base_state, "wp_distance": 100.0},
            action,
        )

        reward_model.reset()
        near_components, _ = reward_model.compute(
            {**base_state, "wp_distance": 1.0},
            action,
        )

        assert far_components["speed"] < near_components["speed"]
        assert far_components["speed"] == pytest.approx(0.5 + 0.5 * np.exp(-100.0 / 30.0))

    @pytest.mark.unit
    def test_progress_reward_is_distance_delta_and_time_is_separate(self):
        from gym_ocean.envs.waypoint_nav.rewards import WaypointNavReward

        reward_model = WaypointNavReward(
            progress_cfg={"clip": 5.0},
            time_cfg={"step_penalty": -0.02},
            n_waypoints=3,
        )
        action = np.zeros(3, dtype=np.float32)
        base_state = {
            "wp_direction": np.array([1.0, 0.0, 0.0]),
            "velocity": np.zeros(3),
            "attitude": np.zeros(3),
            "wp_just_reached": False,
            "all_reached": False,
        }

        first_components, first_info = reward_model.compute(
            {**base_state, "wp_distance": 20.0},
            action,
        )
        second_components, second_info = reward_model.compute(
            {**base_state, "wp_distance": 15.0},
            action,
        )

        assert first_components["progress"] == pytest.approx(0.0)
        assert first_components["time"] == pytest.approx(-0.02)
        assert first_info["step_progress"] == pytest.approx(0.0)
        assert second_components["progress"] == pytest.approx(5.0)
        assert second_components["time"] == pytest.approx(-0.02)
        assert second_info["step_progress"] == pytest.approx(5.0)

    @pytest.mark.unit
    def test_proximity_reward_requires_positive_progress(self):
        from gym_ocean.envs.waypoint_nav.rewards import WaypointNavReward

        reward_model = WaypointNavReward(
            proximity_cfg={"scale_dist": 30.0, "progress_scale": 0.5},
            n_waypoints=3,
        )
        action = np.zeros(3, dtype=np.float32)
        base_state = {
            "wp_direction": np.array([1.0, 0.0, 0.0]),
            "velocity": np.zeros(3),
            "attitude": np.zeros(3),
            "wp_just_reached": False,
            "all_reached": False,
        }

        reward_model.compute({**base_state, "wp_distance": 5.0}, action)
        stalled_components, stalled_info = reward_model.compute(
            {**base_state, "wp_distance": 5.0},
            action,
        )
        approaching_components, approaching_info = reward_model.compute(
            {**base_state, "wp_distance": 4.75},
            action,
        )

        assert stalled_components["proximity"] == pytest.approx(0.0)
        assert stalled_info["proximity_progress_gate"] == pytest.approx(0.0)
        assert approaching_components["proximity"] > 0.0
        assert approaching_info["proximity_progress_gate"] == pytest.approx(0.5)

    @pytest.mark.unit
    def test_clearance_reward_penalizes_low_seafloor_clearance(self):
        reward_model = self._make_reward()
        components, info = reward_model.compute(
            {
                "wp_distance": 20.0,
                "wp_direction": np.array([1.0, 0.0, 0.0]),
                "velocity": np.array([0.0, 0.0, 0.0]),
                "attitude": np.array([0.0, 0.0, 0.0]),
                "seafloor_clearance": 4.0,
            },
            np.zeros(3, dtype=np.float32),
        )

        assert info["seafloor_clearance"] == pytest.approx(4.0)
        assert components["clearance"] < 0.0

    @pytest.mark.unit
    def test_control_effort_can_ignore_thrust_channel(self):
        from gym_ocean.envs.waypoint_nav.rewards import WaypointNavReward

        reward_model = WaypointNavReward(
            control_effort_cfg={"ignore_indices": [0], "deadband": 0.1},
            n_waypoints=3,
        )
        components, info = reward_model.compute(
            {
                "wp_distance": 20.0,
                "wp_direction": np.array([1.0, 0.0, 0.0]),
                "velocity": np.zeros(3),
                "attitude": np.zeros(3),
            },
            np.array([1.0, 0.6, -0.4], dtype=np.float32),
        )

        expected_effort = ((0.6 - 0.1) ** 2 + (0.4 - 0.1) ** 2) / 2.0
        assert info["control_effort"] == pytest.approx(expected_effort)
        assert components["control_effort"] == pytest.approx(-expected_effort)

    @pytest.mark.unit
    def test_attitude_guard_penalizes_near_limit_attitude(self):
        from gym_ocean.envs.waypoint_nav.rewards import WaypointNavReward

        reward_model = WaypointNavReward(
            attitude_guard_cfg={"soft_ratio": 0.7, "exponent": 2.0},
            max_roll=1.0,
            max_pitch=2.0,
            n_waypoints=3,
        )
        base_state = {
            "wp_distance": 20.0,
            "wp_direction": np.array([1.0, 0.0, 0.0]),
            "velocity": np.zeros(3),
        }
        action = np.zeros(3, dtype=np.float32)

        safe_components, safe_info = reward_model.compute(
            {**base_state, "attitude": np.array([0.5, 0.0, 0.0])},
            action,
        )
        guarded_components, guarded_info = reward_model.compute(
            {**base_state, "attitude": np.array([0.85, 0.0, 0.0])},
            action,
        )
        limit_components, limit_info = reward_model.compute(
            {**base_state, "attitude": np.array([0.0, 2.0, 0.0])},
            action,
        )
        overshoot_components, overshoot_info = reward_model.compute(
            {**base_state, "attitude": np.array([2.0, 0.0, 0.0])},
            action,
        )

        assert safe_components["attitude_guard"] == pytest.approx(0.0)
        assert safe_info["attitude_guard_ratio"] == pytest.approx(0.5)
        assert guarded_info["attitude_guard_ratio"] == pytest.approx(0.85)
        assert guarded_components["attitude_guard"] == pytest.approx(-0.25)
        assert limit_info["attitude_guard_ratio"] == pytest.approx(1.0)
        assert limit_components["attitude_guard"] == pytest.approx(-1.0)
        assert overshoot_info["attitude_guard_ratio"] == pytest.approx(2.0)
        assert overshoot_components["attitude_guard"] == pytest.approx(-1.0)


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
