"""配置 preset 合同测试。"""

from dataclasses import fields

import pytest

import gym_ocean
from gym_ocean.config import Config
from gym_ocean.config._core.config import Config as ConfigClass
from gym_ocean.config._core.config import _SPECIAL_FIELDS
from gym_ocean.config._core.environs_config import CurrentConfig, TerrainConfig
from gym_ocean.config._core.loader import compose_config, list_configs
from gym_ocean.config._core.task_config import (
    ObstacleConfig,
    PathConfig,
    TASK_CONFIG_REGISTRY,
)

ALLOWED_NON_CONFIG_TOP_LEVEL = {
    # Safe RL 训练脚本会读取这些字段；它们不属于 Config dataclass。
    "costs",
    "cost_configs",
    "constraints",
}

TASK_REWARD_COMPONENTS = {
    "data_collection": {
        "distance",
        "collection",
        "collision",
        "boundary",
        "terrain",
        "energy",
        "overflow",
    },
    "depth_tracking": {
        "depth_tracking",
        "pitch_stability",
        "smoothness",
        "collision",
        "success",
    },
    "docking": {
        "distance",
        "alignment",
        "speed",
        "corridor",
        "attitude_guard",
        "collision",
        "out_of_bounds",
        "contact",
    },
    "hover": {
        "position_tracking",
        "stability_bonus",
        "velocity",
        "attitude_stability",
        "energy",
        "smoothness",
        "obstacle_avoidance",
        "collision",
        "success",
    },
    "path_following": {
        "tracking",
        "waypoint_bonus",
        "control_quality",
        "motion_stability",
        "collision",
    },
    "target_tracking": {
        "range_tracking",
        "bearing_alignment",
        "speed_matching",
        "visibility",
        "smoothness",
        "energy",
        "collision",
        "success",
    },
    "terrain_following": {
        "tracking",
        "clearance",
        "waypoint_bonus",
        "roll_stability",
        "time_penalty",
        "failure_guard",
        "collision",
        "smoothness",
        "energy",
        "obstacle_avoidance",
        "completion",
    },
    "trajectory_tracking": {
        "tracking",
        "time_progress",
        "attitude",
        "completion",
        "collision",
    },
    "tidal_nav": {
        "progress",
        "energy_efficiency",
        "smoothness",
        "obstacle_avoidance",
        "collision",
        "success",
    },
    "waypoint_nav": {
        "progress",
        "time",
        "waypoint_bonus",
        "proximity",
        "heading_align",
        "speed",
        "clearance",
        "stability",
        "attitude_guard",
        "smoothness",
        "control_effort",
        "collision",
        "success",
    },
}

TASK_REWARD_CONFIG_KEYS = {
    "data_collection": {
        "energy": {"penalty_coefficient", "efficiency_coefficient", "max_efficiency_reward"},
    },
    "depth_tracking": {
        "depth_tracking": {"sigma"},
        "pitch_stability": {"sigma"},
        "energy": {"penalty_coefficient", "efficiency_coefficient", "max_efficiency_reward"},
    },
    "docking": {
        "docking": {
            "version",
            "readiness_weight",
            "brake_weight",
            "overspeed_guard_weight",
            "attitude_weight",
            "lateral_weight",
            "attitude_guard_soft_ratio",
            "distance_reward_mode",
        },
        "energy": {"penalty_coefficient", "efficiency_coefficient", "max_efficiency_reward"},
    },
    "hover": {
        "position_tracking": {
            "sigma_position",
            "sigma_velocity",
            "success_bonus",
            "w_position",
            "w_stability",
            "w_velocity",
            "w_energy",
        },
        "attitude_stability": {"sigma_attitude", "w_attitude"},
        "obstacle_avoidance": {"sonar_range", "sensor_span", "sensor_suite"},
        "energy": {"penalty_coefficient", "efficiency_coefficient", "max_efficiency_reward"},
    },
    "path_following": {
        "tracking": {
            "k_cross_track",
            "k_heading",
            "k_pitch",
            "k_progress",
            "max_cross_track",
            "waypoint_bonus",
        },
        "control_quality": {
            "k_smoothness",
            "k_control_efficiency",
            "energy_penalty_coeff",
            "efficiency_reward_coeff",
            "power_scale",
        },
        "motion_stability": {
            "k_attitude",
            "k_yaw_rate",
        },
        "obstacle_avoidance": {"collision_penalty"},
        "energy": {"penalty_coefficient", "efficiency_coefficient", "max_efficiency_reward"},
    },
    "target_tracking": {
        "range_tracking": {
            "distance_sigma",
            "relative_speed_sigma",
            "k_range_progress",
            "time_penalty",
            "collision_penalty",
            "success_bonus",
            "energy_weight",
            "safe_clearance",
            "clearance_penalty_scale",
        },
        "bearing_alignment": {"azimuth_sigma", "elevation_sigma"},
        "visibility": {"visible_bonus", "quality_weight", "lost_penalty"},
        "energy": {"penalty_coefficient", "efficiency_coefficient", "max_efficiency_reward"},
    },
    "terrain_following": {
        "tracking": {
            "k_cross_track",
            "k_heading",
            "k_pitch",
            "k_progress",
            "max_cross_track",
            "waypoint_bonus",
            "completion_bonus",
            "k_attitude",
            "k_pitch_attitude",
            "k_yaw_rate",
            "time_penalty",
            "cross_track_soft_limit_ratio",
            "cross_track_boundary_penalty",
            "heading_soft_limit",
            "heading_boundary_penalty",
            "heading_failure_limit",
            "failure_guard_penalty",
        },
        "clearance": {
            "k_clearance",
            "k_above",
            "k_below",
            "k_critical",
            "critical_threshold",
            "max_reward",
            "out_of_band_penalty",
            "penalty_clip",
            "clearance_range",
        },
        "obstacle_avoidance": {"collision_penalty"},
        "energy": {"penalty_coefficient", "efficiency_coefficient", "max_efficiency_reward"},
    },
    "tidal_nav": {
        "progress": {"time_penalty", "success_bonus"},
        "energy_efficiency": {"current_scale"},
        "obstacle_avoidance": {"sonar_range", "sensor_span", "sensor_suite"},
        "energy": {"penalty_coefficient", "efficiency_coefficient", "max_efficiency_reward"},
    },
    "trajectory_tracking": {
        "tracking": {
            "k_position",
            "k_velocity",
            "k_heading",
            "k_error_progress",
            "position_scale",
            "velocity_scale",
            "k_time_progress",
            "completion_bonus",
            "collision_penalty",
        },
        "attitude": {"k_roll", "k_stability"},
        "energy": {"penalty_coefficient", "efficiency_coefficient", "max_efficiency_reward"},
    },
    "waypoint_nav": {
        "progress": {
            "clip",
            "heading_align_scale",
            "speed_target",
            "speed_scale",
            "speed_gate_floor",
            "safe_clearance",
            "clearance_penalty_scale",
        },
        "time": {"step_penalty"},
        "waypoint_bonus": {"per_waypoint", "all_reached"},
        "proximity": {"scale_dist", "progress_scale"},
        "control_effort": {"deadband", "ignore_indices"},
        "attitude_guard": {"soft_ratio", "exponent"},
        "energy": {"penalty_coefficient", "efficiency_coefficient", "max_efficiency_reward"},
    },
}

SAFE_CONSTRAINT_NAMES = {"collision", "velocity", "attitude", "energy"}

SAFE_COST_CONFIG_KEYS = {
    "collision": {"safety_distance", "critical_distance", "cost", "collision_cost"},
    "velocity": {
        "max_linear",
        "max_angular",
        "max_linear_velocity",
        "max_angular_velocity",
    },
    "attitude": {"max_roll", "max_pitch"},
    "energy": {"energy_budget", "max_power", "enable_energy_constraint"},
}

SAFE_CONSTRAINT_TOP_KEYS = SAFE_CONSTRAINT_NAMES | {"weights", "enabled"}


def _field_names(cls):
    return {field.name for field in fields(cls)}


@pytest.mark.integration
@pytest.mark.parametrize("config_name", list_configs())
def test_config_preset_has_no_silently_ignored_fields(config_name):
    """所有 preset 字段必须被 Config 或明确的外部消费者接管。"""
    raw = compose_config(config_name)
    task = raw.get("task")

    config_fields = _field_names(ConfigClass) | _SPECIAL_FIELDS
    unknown_top = set(raw) - config_fields - ALLOWED_NON_CONFIG_TOP_LEVEL
    assert not unknown_top, f"{config_name} has unknown top-level keys: {sorted(unknown_top)}"

    env_cfg = raw.get("env") or {}
    if isinstance(env_cfg, dict):
        current_cfg = env_cfg.get("current")
        if isinstance(current_cfg, dict):
            unknown_current = set(current_cfg) - _field_names(CurrentConfig)
            assert (
                not unknown_current
            ), f"{config_name} has unknown env.current keys: {sorted(unknown_current)}"

        terrain_cfg = env_cfg.get("terrain")
        if isinstance(terrain_cfg, dict):
            unknown_terrain = set(terrain_cfg) - _field_names(TerrainConfig)
            assert (
                not unknown_terrain
            ), f"{config_name} has unknown env.terrain keys: {sorted(unknown_terrain)}"

    task_cfg = raw.get("task_config") or {}
    if isinstance(task_cfg, dict):
        task_cls = TASK_CONFIG_REGISTRY.get(task)
        assert task_cls is not None, f"{config_name} uses unknown task: {task}"

        task_fields = _field_names(task_cls)
        unknown_task = set(task_cfg) - task_fields - {"path", "obstacles"}
        assert (
            not unknown_task
        ), f"{config_name} has unknown task_config keys: {sorted(unknown_task)}"

        path_cfg = task_cfg.get("path")
        if isinstance(path_cfg, dict):
            unknown_path = set(path_cfg) - _field_names(PathConfig)
            assert (
                not unknown_path
            ), f"{config_name} has unknown task_config.path keys: {sorted(unknown_path)}"

        obstacle_cfg = task_cfg.get("obstacles")
        if isinstance(obstacle_cfg, dict):
            unknown_obstacles = set(obstacle_cfg) - _field_names(ObstacleConfig)
            assert not unknown_obstacles, (
                f"{config_name} has unknown task_config.obstacles keys: "
                f"{sorted(unknown_obstacles)}"
            )

    allowed_rewards = TASK_REWARD_COMPONENTS.get(task)
    if allowed_rewards is not None:
        unknown_rewards = set(raw.get("rewards") or []) - allowed_rewards
        assert not unknown_rewards, (
            f"{config_name} enables reward names not produced by {task}: "
            f"{sorted(unknown_rewards)}"
        )

        unknown_reward_weights = set(raw.get("reward_weights") or {}) - allowed_rewards
        assert not unknown_reward_weights, (
            f"{config_name} defines reward_weights for names not produced by {task}: "
            f"{sorted(unknown_reward_weights)}"
        )

    allowed_reward_configs = TASK_REWARD_CONFIG_KEYS.get(task)
    if allowed_reward_configs is not None:
        reward_configs = raw.get("reward_configs") or {}
        unknown_config_groups = set(reward_configs) - set(allowed_reward_configs)
        assert not unknown_config_groups, (
            f"{config_name} has reward_config groups not read by {task}: "
            f"{sorted(unknown_config_groups)}"
        )

        for group_name, group_config in reward_configs.items():
            if not isinstance(group_config, dict):
                continue
            unknown_config_keys = set(group_config) - allowed_reward_configs[group_name]
            assert not unknown_config_keys, (
                f"{config_name} has reward_configs.{group_name} keys not read by {task}: "
                f"{sorted(unknown_config_keys)}"
            )

    _assert_safe_rl_schema(config_name, raw)


def _assert_safe_rl_schema(config_name, raw):
    costs = raw.get("costs")
    if costs is not None:
        assert isinstance(costs, list), f"{config_name} costs must be a list"
        unknown_costs = set(costs) - SAFE_CONSTRAINT_NAMES
        assert not unknown_costs, f"{config_name} has unknown costs: {sorted(unknown_costs)}"

    cost_configs = raw.get("cost_configs")
    if cost_configs is not None:
        assert isinstance(cost_configs, dict), f"{config_name} cost_configs must be a dict"
        unknown_cost_config_groups = set(cost_configs) - SAFE_CONSTRAINT_NAMES
        assert not unknown_cost_config_groups, (
            f"{config_name} has unknown cost_configs groups: "
            f"{sorted(unknown_cost_config_groups)}"
        )
        for group_name, group_config in cost_configs.items():
            assert isinstance(
                group_config, dict
            ), f"{config_name} cost_configs.{group_name} must be a dict"
            unknown_keys = set(group_config) - SAFE_COST_CONFIG_KEYS[group_name]
            assert not unknown_keys, (
                f"{config_name} has unknown cost_configs.{group_name} keys: "
                f"{sorted(unknown_keys)}"
            )

    constraints = raw.get("constraints")
    if constraints is not None:
        assert isinstance(constraints, dict), f"{config_name} constraints must be a dict"
        unknown_constraint_groups = set(constraints) - SAFE_CONSTRAINT_TOP_KEYS
        assert not unknown_constraint_groups, (
            f"{config_name} has unknown constraints groups: " f"{sorted(unknown_constraint_groups)}"
        )

        enabled = constraints.get("enabled")
        if enabled is not None:
            assert isinstance(enabled, list), f"{config_name} constraints.enabled must be a list"
            unknown_enabled = set(enabled) - SAFE_CONSTRAINT_NAMES
            assert (
                not unknown_enabled
            ), f"{config_name} enables unknown constraints: {sorted(unknown_enabled)}"

        weights = constraints.get("weights")
        if weights is not None:
            assert isinstance(weights, dict), f"{config_name} constraints.weights must be a dict"
            unknown_weight_keys = set(weights) - SAFE_CONSTRAINT_NAMES
            assert not unknown_weight_keys, (
                f"{config_name} has unknown constraints.weights keys: "
                f"{sorted(unknown_weight_keys)}"
            )

        for group_name in SAFE_CONSTRAINT_NAMES:
            group_config = constraints.get(group_name)
            if group_config is None:
                continue
            assert isinstance(
                group_config, dict
            ), f"{config_name} constraints.{group_name} must be a dict"
            unknown_keys = set(group_config) - SAFE_COST_CONFIG_KEYS[group_name]
            assert not unknown_keys, (
                f"{config_name} has unknown constraints.{group_name} keys: "
                f"{sorted(unknown_keys)}"
            )


@pytest.mark.integration
@pytest.mark.parametrize("config_name", list_configs())
def test_config_preset_creates_env_and_steps(config_name):
    """所有公开 preset 必须能创建环境、reset，并执行一步。"""
    Config.from_yaml(config_name)
    env = gym_ocean.make(config_name)
    try:
        observation, _ = env.reset(seed=0)
        assert env.observation_space.contains(observation)
        action = env.action_space.sample()
        next_observation, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(next_observation)
        assert isinstance(float(reward), float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
    finally:
        env.close()
