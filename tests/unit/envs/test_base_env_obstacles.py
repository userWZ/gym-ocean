"""BaseAUVEnv 障碍物初始化顺序测试。"""

from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
import pytest

from gym_ocean.config import Config
from gym_ocean.config._core.environs_config import BoundsConfig
from gym_ocean.config._core.task_config import HoverTaskConfig, ObstacleConfig
from gym_ocean.envs.base_env import BaseAUVEnv
from gym_ocean.envs.components.observation import ObsBounds


class _DummyVehicle:
    """用于 BaseAUVEnv reset 单测的轻量级载具桩。"""

    def __init__(self) -> None:
        self.config = SimpleNamespace(safety_radius=1.0)
        self.state = np.zeros(12, dtype=float)
        self.position = self.state[:3]
        self.velocity = self.state[6:9]
        self.attitude = self.state[3:6]
        self.relative_velocity = self.velocity
        self.angular_velocity = self.state[9:12]
        self.roll = 0.0
        self.pitch = 0.0
        self.heading = 0.0

    def reset(self, state: np.ndarray) -> None:
        self.state = np.asarray(state, dtype=float).copy()
        self.position = self.state[:3]
        self.velocity = self.state[6:9]
        self.attitude = self.state[3:6]
        self.relative_velocity = self.velocity
        self.angular_velocity = self.state[9:12]
        self.roll = float(self.attitude[0])
        self.pitch = float(self.attitude[1])
        self.heading = float(self.attitude[2])

    def validate_action(self, action: np.ndarray) -> np.ndarray:
        return np.asarray(action, dtype=np.float32)

    def step(self, action: np.ndarray, dt: float, current_velocity: np.ndarray) -> None:
        pass


class _DummyTerminationTracker:
    """提供 reset 所需最小接口。"""

    def reset(self) -> None:
        pass

    def get_termination_info(self):
        return SimpleNamespace(
            to_dict=lambda: {
                "reason": "not_terminated",
                "reason_category": "other",
                "details": {},
            }
        )


class _DummyConstraintEvaluator:
    """提供 BaseAUVEnv 所需最小接口。"""

    def evaluate_all_constraints(self, vessel, action, **kwargs):
        return {
            "costs": {},
            "total_cost": 0.0,
            "any_violation": False,
            "violation_count": 0,
        }


class _DummyResetEnv(BaseAUVEnv):
    """用于验证 reset 阶段障碍物初始化顺序的测试环境。"""

    task_name = "hover"

    def __init__(self):
        self.task_reset_called = False
        super().__init__(
            env_config=Config(
                task="hover",
                observe_current=False,
                energy_enabled=False,
                task_config=HoverTaskConfig(
                    obstacles=ObstacleConfig(
                        preset="dense",
                        placement="around_goal",
                    )
                ),
            ),
            render_mode=None,
        )

    def _initialize_vehicle(self) -> None:
        self.vehicle = _DummyVehicle()

    def _initialize_episode_state(self) -> None:
        self.max_steps = 10
        self.min_reward = -100.0
        self.step_count = 0
        self.cumulative_reward = 0.0
        self.last_action = None

    def _initialize_safety(self) -> None:
        self.collision_detector = SimpleNamespace(
            check_collisions=lambda *args, **kwargs: {
                "collided": False,
                "closest_distance": float("inf"),
                "min_obstacle_clearance": float("inf"),
                "seafloor_collision": False,
                "seafloor_clearance": float("inf"),
            }
        )
        self.termination_tracker = _DummyTerminationTracker()
        self._max_roll = 1.05
        self._max_pitch = 1.22

    def _initialize_runtime_monitors(self) -> None:
        self.energy_monitor = None
        self.constraint_evaluator = _DummyConstraintEvaluator()

    def _initialize_thrust_controller(self) -> None:
        self.thrust_controller = None

    def _setup_spaces(self) -> None:
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        task_bounds = ObsBounds(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
        )
        self.observation_space = self._build_obs_space(task_bounds)

    def _task_reset(self) -> Dict[str, Any]:
        self.task_reset_called = True
        self._target = np.array([6.0, 4.0, -11.0])
        return {"task_name": self.task_name}

    def _initialize_vehicle_state(self) -> np.ndarray:
        state = np.zeros(12, dtype=float)
        state[:3] = np.array([1.0, 2.0, -9.0])
        return state

    def _get_obstacle_generation_context(self) -> Dict[str, Any]:
        return {
            "reference_points": np.asarray([self._target]),
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {}

    def _build_task_observation(self) -> list:
        return [np.zeros(1, dtype=np.float32)]

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        return 0.0, {}

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        return 0.0, {}

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        return False


@pytest.fixture
def world_stub():
    """构造最小世界桩。"""
    return SimpleNamespace(
        current=None,
        terrain=None,
        bounds=BoundsConfig(),
    )


@pytest.mark.unit
def test_reset_generates_obstacles_after_task_scene_and_spawn_setup(world_stub):
    """障碍物生成应在任务场景和出生点确定后，使用显式上下文。"""
    env = _DummyResetEnv()
    env._environs_generator = SimpleNamespace(generate=lambda cfg, **kwargs: world_stub)

    captured: Dict[str, Optional[np.ndarray]] = {}

    def fake_generate(
        config,
        *,
        bounds,
        terrain,
        spawn_position,
        reference_path,
        reference_points,
        rng,
    ):
        captured["spawn_position"] = spawn_position
        captured["reference_path"] = reference_path
        captured["reference_points"] = reference_points
        return ["generated-obstacle"]

    env.obstacle_generator = SimpleNamespace(generate=fake_generate)

    try:
        env.reset(seed=7)
        assert env.task_reset_called is True
        np.testing.assert_allclose(captured["spawn_position"], np.array([1.0, 2.0, -9.0]))
        assert captured["reference_path"] is None
        np.testing.assert_allclose(captured["reference_points"], np.asarray([env._target]))
        assert env.obstacles == ["generated-obstacle"]
    finally:
        env.close()
