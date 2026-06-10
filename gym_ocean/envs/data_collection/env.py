"""
数据采集（Data Collection）环境。

目标：AUV 前往目标传感器节点收集数据。
成功：成功到达目标节点并收集数据。
失败：碰撞、越界或超时。

任务机制：
- 每个 SensorNode 以 Poisson(lambda_rate) 产生数据并累积到 buffer。
- AUV 进入 collection_radius 后收集当前目标节点的数据，并切换到下一个优先节点。
- 节点优先级由 lambda_rate 和 buffer_ratio 决定；高产且快满的节点更容易成为目标。
- overflow_count 用于惩罚“没有及时采集导致缓存满”的调度失败。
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
        """推进一个仿真步的数据产生过程。"""
        rng = np_random if np_random is not None else np.random
        # Poisson 到达过程近似离散数据包产生；lambda_rate 越大，节点越紧急。
        new_data = rng.poisson(self.lambda_rate)
        self.buffer_size += new_data
        if self.buffer_size >= self.buffer_capacity:
            self.buffer_size = self.buffer_capacity
            self.overflowed = True
        return new_data

    def collect_data(self) -> float:
        """清空节点缓存并返回本次采集的数据量。"""
        collected = self.buffer_size
        self.buffer_size = 0.0
        self.overflowed = False
        return collected

    @property
    def buffer_ratio(self) -> float:
        return self.buffer_size / self.buffer_capacity

    @property
    def priority(self) -> float:
        # 选择目标时用 priority - lambda * distance，在紧急程度和路径代价之间折中。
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

        # task_config 中的通信/缓存参数集中缓存；reward 和节点生成都从这些值派生。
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
        # _target_node_idx 指当前策略需要前往的节点；采集成功后会立即重选。
        self._target_node_idx: int = 0
        self._collection_count: int = 0
        self._overflow_count: int = 0
        self._current_velocity_h: np.ndarray = np.zeros(2)

        self._init_fls()
        self._init_dvl()

        _PI = float(np.pi)
        _INF = float(np.inf)
        # 任务观测（raw 物理量）：目标相对位置(3,m) + 车辆绝对位置(3,m) +
        # 地形净空(1,m,可负) + 采集计数 + 溢出计数 + 缓存占用率[0,1] +
        # 航向误差(rad) + 剩余采集计数。通用 vehicle/current/FLS/DVL 由基类追加。
        task_bounds = ObsBounds(
            low=np.array(
                [
                    -_INF, -_INF, -_INF,   # rel_to_target (m)
                    -_INF, -_INF, -_INF,   # position (m)
                    -_INF,                 # terrain_clearance (m, 可负)
                    0.0,                   # collection_count (≥0)
                    0.0,                   # overflow_count (≥0)
                    0.0,                   # buffer_ratio [0,1]
                    -_PI,                  # heading_error (rad)
                    0.0,                   # remaining count (≥0)
                ],
                dtype=np.float32,
            ),
            high=np.array(
                [
                    _INF, _INF, _INF,
                    _INF, _INF, _INF,
                    _INF,
                    _INF,
                    _INF,
                    1.0,
                    _PI,
                    _INF,
                ],
                dtype=np.float32,
            ),
        )
        self.observation_space = self._build_obs_space(task_bounds)

    def _load_reward_weights(self) -> Dict[str, float]:
        """按 REWARD_SCHEMA 加载奖励权重，并统一惩罚项符号。"""
        config_weights = self.env_config.reward_weights or {}
        weights = {}
        for name, (default, is_penalty) in self.REWARD_SCHEMA.items():
            value = config_weights.get(name, default)
            weights[name] = -abs(value) if is_penalty else abs(value)
        return weights

    def _initialize_vehicle_state(self) -> np.ndarray:
        """在任务区域内随机出生，并与海底保持安全距离。"""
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
        # safe_dist 同时用于边界采样和 reward 中的边界惩罚护栏。
        x = self.np_random.uniform(x_min + safe_dist, x_max - safe_dist)
        y = self.np_random.uniform(y_min + safe_dist, y_max - safe_dist)

        if hasattr(self, "terrain") and self.terrain is not None:
            terrain_z = self.terrain.get_seafloor_z(x, y)
            # 数据节点通常贴近海底，AUV 出生点抬高 10-25m，避免初始碰撞。
            z = terrain_z + self.np_random.uniform(10, 25)
        else:
            z = z_min + self.np_random.uniform(15, abs(z_min) * 0.5)

        state[0:3] = [x, y, z]
        state[5] = self.np_random.uniform(-np.pi, np.pi)
        state[6] = 0.5
        return state

    def _task_reset(self) -> Dict[str, Any]:
        """初始化边界、奖励模型、节点集合与目标节点。"""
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
            # reward_model 需要边界和 terrain；这些只有 reset 生成世界后才稳定。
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
            self.dvl.reset()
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
        # 车辆出生点确定后再选择目标节点，距离项才有意义。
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
        """在任务边界内随机生成贴近海底的传感器节点。"""
        nodes = []
        for _ in range(self._n_nodes):
            x = self.np_random.uniform(self._x_min + self._safe_dist, self._x_max - self._safe_dist)
            y = self.np_random.uniform(self._y_min + self._safe_dist, self._y_max - self._safe_dist)

            if self.terrain is not None:
                terrain_z = self.terrain.get_seafloor_z(x, y)
                # 节点布置在海底上方 1.5m，模拟底部传感器/基站。
                z = terrain_z + 1.5
            else:
                z = self._z_min + 5

            lambda_rate = self.np_random.choice(self._lambda_options)
            # 初始 buffer 给少量随机占用，避免所有节点优先级完全相同。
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
        """按“节点紧急度 - 距离代价”选择下一目标。"""
        position = self.vehicle.position
        scores = []
        for i, node in enumerate(self._sensor_nodes):
            if exclude_idx is not None and i == exclude_idx:
                # 刚采集过的节点可临时排除，避免立刻重复选择空 buffer 节点。
                scores.append(-np.inf)
                continue
            dist = np.linalg.norm(node.position - position)
            scores.append(node.priority - self._target_selection_lambda * dist)
        return int(np.argmax(scores))

    def _update_task(self, base_state: Dict[str, Any]) -> Dict[str, Any]:
        """推进节点数据产生、执行采集判定并返回任务状态。"""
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
            # 进入半径后一次性清空目标节点 buffer；data_rate 记录的是通信链路
            # 在当前距离下的理论速率，供 reward/info 使用。
            data_collected = target_node.collect_data()
            data_rate = self._calc_data_rate(distance_to_target)
            collected = True
            self._collection_count += 1
            self._target_node_idx = self._select_target_node(exclude_idx=self._target_node_idx)

        if self.current is not None:
            # 水平海流用于 DataCollectionReward 中的运动/能耗诊断。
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

        return {
            "progress": self._collection_count / self._max_collections,
            # target_node 为切换后的新目标索引，target_position 为本步采集的旧节点位置
            "target_node": self._target_node_idx,
            "target_position": target_node.position.copy(),
            "distance_to_target": distance_to_target,
            "collected": collected,
            "data_collected": data_collected,
            "data_rate": data_rate,
            "collection_count": self._collection_count,
            "overflow_count": self._overflow_count,
        }

    def _build_task_observation(self) -> list:
        """构造目标相对位置、节点状态和采集进度观测。"""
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

        # 约定（2026-06）：环境只输出 raw 物理量。进度用原始计数替代 count/max 比例；
        # buffer_ratio 是节点缓存占用率（天然 [0,1] 的真实物理量，类比 USBL quality），保留。
        task_obs.extend([float(self._collection_count), float(self._overflow_count)])
        task_obs.append(target_node.buffer_ratio)

        desired_heading = np.arctan2(
            target_position[1] - position[1],
            target_position[0] - position[0],
        )
        heading_error = ssa(desired_heading - self.vehicle.attitude[2])
        # heading_error 给策略一个直接转向目标节点的角度提示。
        task_obs.append(float(heading_error))

        remaining = float(max(self._max_collections - self._collection_count, 0))
        task_obs.append(remaining)

        return [np.array(task_obs, dtype=np.float32)]

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        return self.reward_model.compute(state_dict, action)

    def _calc_data_rate(self, distance: float) -> float:
        """按水声通信经验公式估算当前距离下的数据率。"""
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
            # Thorp-like 吸收项，频率越高、距离越远，传输损耗越大。
            0.11 * (f1**2) / (1 + f1**2) + 44 * (f1**2) / (4100 + f1**2) + 2.75e-4 * (f1**2) + 0.003
        )
        tl = 15 * math.log10(d) + alpha * 0.001 * d
        sl = 10 * math.log10(self._transmit_power) + 170.77
        rate = 0.001 * b * math.log(1 + 10 ** ((sl - tl - nl) / 10), 2)
        return max(rate, 0.0)

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """达到最大采集次数即成功。"""
        if self._collection_count >= self._max_collections:
            self.termination_tracker.set_success(
                collection_count=self._collection_count,
                max_collections=self._max_collections,
            )
            return True
        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """越界或通用安全条件触发时截断。"""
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
