"""
数据采集（Data Collection）环境。

目标：AUV 前往目标传感器节点收集数据。
成功：成功到达目标节点并收集数据。
失败：碰撞、越界或超时。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from ..components import TerminationReason
from ..components.observation import ObsBounds
from ...utils import ssa
from .rewards import DataCollectionReward


@dataclass
class SensorNodeConfig:
    """传感器节点配置。"""

    n_nodes: int = 10
    lambda_options: List[int] = field(default_factory=lambda: [4, 6, 9, 12])
    buffer_capacity: float = 5000.0
    collection_radius: float = 15.0
    frequency_khz: float = 20.0
    bandwidth: float = 1.0
    transmit_power: float = 9e-2


class SensorNode:
    """传感器节点，模拟数据缓冲和收集。"""

    def __init__(
        self,
        position: np.ndarray,
        lambda_rate: float,
        buffer_capacity: float = 5000.0,
    ):
        self.position = np.asarray(position, dtype=np.float64)
        self.lambda_rate = lambda_rate
        self.buffer_capacity = buffer_capacity
        self.buffer_size = 0.0
        self.overflowed = False

    def update(self, np_random=None) -> float:
        rng = np_random if np_random is not None else np.random
        new_data = rng.poisson(self.lambda_rate)
        self.buffer_size += new_data
        if self.buffer_size >= self.buffer_capacity:
            self.buffer_size = self.buffer_capacity
            self.overflowed = True
        return new_data

    def collect_data(self) -> float:
        collected = self.buffer_size
        self.buffer_size = 0.0
        self.overflowed = False
        return collected

    @property
    def buffer_ratio(self) -> float:
        return self.buffer_size / self.buffer_capacity

    @property
    def priority(self) -> float:
        return self.lambda_rate * self.buffer_ratio


class DataCollectionEnv(BaseAUVEnv):
    """
    数据采集任务环境（单 AUV）。

    Configuration (via config dict):
        border_x: 200.0
        border_y: 200.0
        border_z: 100.0
        safe_dist: 10.0
        n_nodes: 10
        collection_radius: 15.0
        max_collections: 5
    """

    task_name = "data_collection"

    REWARD_SCHEMA = {
        "distance": (5.0, True),
        "collection": (20.0, False),
        "collision": (10.0, True),
        "boundary": (3.0, True),
        "terrain": (5.0, True),
        "energy": (0.05, True),
        "overflow": (2.0, True),
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._safe_dist = self.task_config.safe_dist
        self._n_nodes = self.task_config.n_nodes
        self._lambda_options = self.task_config.lambda_options
        self._buffer_capacity = self.task_config.buffer_capacity
        self._collection_radius = self.task_config.collection_radius
        self._freq_khz = self.task_config.frequency_khz
        self._bandwidth = self.task_config.bandwidth
        self._transmit_power = self.task_config.transmit_power
        self._max_collections = self.task_config.max_collections
        self._target_selection_lambda = self.task_config.target_selection_lambda

        self._reward_weights = self._load_reward_weights()
        self.reward_model = None

        self._sensor_nodes: List[SensorNode] = []
        self._target_node_idx: int = 0
        self._collection_count: int = 0
        self._overflow_count: int = 0
        self._current_velocity_h: np.ndarray = np.zeros(2)

        self._init_fls()
        self._init_dvl()

        _PI = float(np.pi)
        _INF = 500.0  # reasonable spatial bound
        task_bounds = ObsBounds(
            low=np.array(
                [
                    -_INF,
                    -_INF,
                    -_INF,  # rel_to_target (m)
                    -_INF,
                    -_INF,
                    -_INF,  # position (m)
                    0.0,  # terrain_clearance (m)
                    0.0,
                    0.0,  # collection_progress, overflow_ratio [0,1]
                    0.0,  # buffer_ratio [0,1]
                    -_PI,  # heading_error (rad)
                    0.0,  # remaining [0,1]
                ],
                dtype=np.float32,
            ),
            high=np.array(
                [
                    _INF,
                    _INF,
                    _INF,
                    _INF,
                    _INF,
                    _INF,
                    200.0,
                    1.0,
                    1.0,
                    1.0,
                    _PI,
                    1.0,
                ],
                dtype=np.float32,
            ),
        )
        self.observation_space = self._build_obs_space(task_bounds)

    def _load_reward_weights(self) -> Dict[str, float]:
        config_weights = self.env_config.reward_weights or {}
        weights = {}
        for name, (default, is_penalty) in self.REWARD_SCHEMA.items():
            value = config_weights.get(name, default)
            weights[name] = -abs(value) if is_penalty else abs(value)
        return weights

    def _initialize_vehicle_state(self) -> np.ndarray:
        state = np.zeros(12)

        if hasattr(self, "bounds") and self.bounds is not None:
            x_min, x_max = self.bounds.x_bounds
            y_min, y_max = self.bounds.y_bounds
            z_min, z_max = self.bounds.z_bounds
        else:
            x_min, x_max = -100.0, 100.0
            y_min, y_max = -100.0, 100.0
            z_min, z_max = -50.0, 0.0

        safe_dist = getattr(self, "_safe_dist", 10.0)
        x = self.np_random.uniform(x_min + safe_dist, x_max - safe_dist)
        y = self.np_random.uniform(y_min + safe_dist, y_max - safe_dist)

        if hasattr(self, "terrain") and self.terrain is not None:
            terrain_z = self.terrain.get_seafloor_z(x, y)
            z = terrain_z + self.np_random.uniform(10, 25)
        else:
            z = z_min + self.np_random.uniform(15, abs(z_min) * 0.5)

        state[0:3] = [x, y, z]
        state[5] = self.np_random.uniform(-np.pi, np.pi)
        state[6] = 0.5
        return state

    def _task_reset(self) -> Dict[str, Any]:
        if self.bounds is not None:
            self._x_min, self._x_max = self.bounds.x_bounds
            self._y_min, self._y_max = self.bounds.y_bounds
            self._z_min, self._z_max = self.bounds.z_bounds
        elif self.terrain is not None:
            self._x_min = self.terrain.x_min
            self._x_max = self.terrain.x_max
            self._y_min = self.terrain.y_min
            self._y_max = self.terrain.y_max
            self._z_min = self.terrain.terrain_data.min()
            self._z_max = 0
        else:
            self._x_min, self._x_max = -100.0, 100.0
            self._y_min, self._y_max = -100.0, 100.0
            self._z_min, self._z_max = -50.0, 0.0

        self._border_x = self._x_max - self._x_min
        self._border_y = self._y_max - self._y_min
        self._border_z = abs(self._z_min)
        self._border = np.array([self._border_x, self._border_y, self._border_z])

        if self.reward_model is None:
            self.reward_model = DataCollectionReward(
                weights=self._reward_weights,
                x_min=self._x_min,
                x_max=self._x_max,
                y_min=self._y_min,
                y_max=self._y_max,
                border=self._border,
                safe_dist=self._safe_dist,
                n_nodes=self._n_nodes,
                terrain=self.terrain,
            )
        else:
            self.reward_model.update_bounds(
                x_min=self._x_min,
                x_max=self._x_max,
                y_min=self._y_min,
                y_max=self._y_max,
                border=self._border,
            )
            self.reward_model.update_terrain(self.terrain)

        self._collection_count = 0
        self._overflow_count = 0
        self._current_velocity_h = np.zeros(2)
        self.reward_model.reset()
        if self.fls is not None:
            self.fls.reset()
        if self.dvl is not None:
            self.dvl.reset(seed=self._get_component_seed("dvl"))
        self._sonar_ranges = None

        self._sensor_nodes = self._generate_sensor_nodes()
        self._target_node_idx = 0

        return {
            "task_name": self.task_name,
            "n_nodes": self._n_nodes,
            "collection_radius": self._collection_radius,
            "max_collections": self._max_collections,
        }

    def _on_reset_complete(self) -> None:
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )
        self._target_node_idx = self._select_target_node()

    def _generate_sensor_nodes(self) -> List[SensorNode]:
        nodes = []
        for _ in range(self._n_nodes):
            x = self.np_random.uniform(self._x_min + self._safe_dist, self._x_max - self._safe_dist)
            y = self.np_random.uniform(self._y_min + self._safe_dist, self._y_max - self._safe_dist)

            if self.terrain is not None:
                terrain_z = self.terrain.get_seafloor_z(x, y)
                z = terrain_z + 1.5
            else:
                z = self._z_min + 5

            lambda_rate = self.np_random.choice(self._lambda_options)
            buffer_size = self.np_random.uniform(0, self._buffer_capacity * 0.2)
            node = SensorNode(
                position=np.array([x, y, z]),
                lambda_rate=lambda_rate,
                buffer_capacity=self._buffer_capacity,
            )
            node.buffer_size = buffer_size
            nodes.append(node)
        return nodes

    def _select_target_node(self, exclude_idx: Optional[int] = None) -> int:
        position = self.vehicle.position
        scores = []
        for i, node in enumerate(self._sensor_nodes):
            if exclude_idx is not None and i == exclude_idx:
                scores.append(-np.inf)
                continue
            dist = np.linalg.norm(node.position - position)
            scores.append(node.priority - self._target_selection_lambda * dist)
        return int(np.argmax(scores))

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        overflow_this_step = 0
        for node in self._sensor_nodes:
            node.update(self.np_random)
            if node.overflowed:
                overflow_this_step += 1
        self._overflow_count = overflow_this_step

        target_node = self._sensor_nodes[self._target_node_idx]
        distance_to_target = float(np.linalg.norm(self.vehicle.position - target_node.position))

        collected = False
        data_collected = 0.0
        data_rate = 0.0

        if distance_to_target < self._collection_radius:
            data_collected = target_node.collect_data()
            data_rate = self._calc_data_rate(distance_to_target)
            collected = True
            self._collection_count += 1
            self._target_node_idx = self._select_target_node(exclude_idx=self._target_node_idx)

        if self.current is not None:
            current_vel = self.current(self.vehicle.state)
            self._current_velocity_h = current_vel[:2]

        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )

        progress = self._collection_count / self._max_collections

        return progress, {
            "target_node": self._target_node_idx,
            "target_position": target_node.position,
            "distance_to_target": distance_to_target,
            "collected": collected,
            "data_collected": data_collected,
            "data_rate": data_rate,
            "collection_count": self._collection_count,
            "overflow_count": self._overflow_count,
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        target_position = task_step_info.get("target_position", np.zeros(3))
        if isinstance(target_position, np.ndarray):
            target_position = target_position.copy()
        else:
            target_position = np.asarray(target_position)

        return {
            "target_position": target_position,
            "target_node": task_step_info.get("target_node", 0),
            "distance_to_target": task_step_info.get("distance_to_target", 0.0),
            "collected": task_step_info.get("collected", False),
            "data_collected": task_step_info.get("data_collected", 0.0),
            "collection_count": task_step_info.get("collection_count", 0),
            "overflow_count": task_step_info.get("overflow_count", 0),
            "progress": progress,
        }

    def _build_task_observation(self) -> list:
        position = self.vehicle.position
        target_node = self._sensor_nodes[self._target_node_idx]
        target_position = target_node.position

        task_obs = []
        rel_to_target = target_position - position
        task_obs.extend(rel_to_target.tolist())
        task_obs.extend(position.tolist())

        if self.terrain is not None:
            terrain_z = self.terrain.get_seafloor_z(position[0], position[1])
            terrain_clearance = position[2] - terrain_z
        else:
            terrain_clearance = 50.0

        task_obs.append(float(terrain_clearance))

        collection_progress = self._collection_count / self._max_collections
        overflow_ratio = self._overflow_count / self._n_nodes
        task_obs.extend([collection_progress, overflow_ratio])
        task_obs.append(target_node.buffer_ratio)

        desired_heading = np.arctan2(
            target_position[1] - position[1],
            target_position[0] - position[0],
        )
        heading_error = ssa(desired_heading - self.vehicle.attitude[2])
        task_obs.append(float(heading_error))

        task_obs.append(max(0.0, 1.0 - collection_progress))

        return [np.array(task_obs, dtype=np.float32)]

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        return self.reward_model.compute(state_dict, action)

    def _calc_data_rate(self, distance: float) -> float:
        f = self._freq_khz
        b = self._bandwidth
        d = max(distance, 0.1)

        f1 = f - b / 2
        lg_nt = 17 - 30 * math.log10(f1)
        lg_ns = 40 + 26 * math.log10(f1) - 60 * math.log10(f + 0.03)
        lg_nw = 50 + 20 * math.log10(f1) - 40 * math.log10(f + 0.4)
        lg_nth = -15 + 20 * math.log10(f1)

        nl = 10 * math.log10(
            1000
            * b
            * (10 ** (lg_nt / 10) + 10 ** (lg_ns / 10) + 10 ** (lg_nw / 10) + 10 ** (lg_nth / 10))
        )

        alpha = (
            0.11 * (f1**2) / (1 + f1**2) + 44 * (f1**2) / (4100 + f1**2) + 2.75e-4 * (f1**2) + 0.003
        )
        tl = 15 * math.log10(d) + alpha * 0.001 * d
        sl = 10 * math.log10(self._transmit_power) + 170.77
        rate = 0.001 * b * math.log(1 + 10 ** ((sl - tl - nl) / 10), 2)
        return max(rate, 0.0)

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        if self._collection_count >= self._max_collections:
            self.termination_tracker.set_success(
                collection_count=self._collection_count,
                max_collections=self._max_collections,
            )
            return True
        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        position = state_dict.get("position", np.zeros(3))
        if self._is_out_of_bounds(position):
            self.termination_tracker.set_truncated(
                TerminationReason.OUT_OF_BOUNDS,
                position=list(position),
            )
            return True
        return self._check_base_truncation(state_dict)

    def _is_out_of_bounds(self, position: np.ndarray) -> bool:
        if position[0] < self._x_min or position[0] > self._x_max:
            return True
        if position[1] < self._y_min or position[1] > self._y_max:
            return True
        return False

    def get_sensor_nodes_info(self) -> List[Dict[str, Any]]:
        return [
            {
                "position": node.position.tolist(),
                "buffer_ratio": node.buffer_ratio,
                "lambda_rate": node.lambda_rate,
                "overflowed": node.overflowed,
            }
            for node in self._sensor_nodes
        ]

    def get_target_node_info(self) -> Dict[str, Any]:
        node = self._sensor_nodes[self._target_node_idx]
        return {
            "index": self._target_node_idx,
            "position": node.position.tolist(),
            "buffer_ratio": node.buffer_ratio,
            "lambda_rate": node.lambda_rate,
        }
