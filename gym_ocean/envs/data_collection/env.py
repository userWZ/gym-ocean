"""
数据采集（Data Collection）环境。

目标：AUV 前往目标传感器节点收集数据。
成功：成功到达目标节点并收集数据。
失败：碰撞、越界或超时。

改编自多 AUV 数据采集任务，简化为单 AUV 版本。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from .rewards import DataCollectionReward


@dataclass
class SensorNodeConfig:
    """传感器节点配置。"""

    # 节点数量
    n_nodes: int = 10

    # 数据到达率（泊松参数）选项
    lambda_options: List[int] = field(default_factory=lambda: [4, 6, 9, 12])

    # 缓冲区容量
    buffer_capacity: float = 5000.0

    # 数据收集半径
    collection_radius: float = 15.0

    # 通信参数
    frequency_khz: float = 20.0  # 通信频率
    bandwidth: float = 1.0  # 带宽
    transmit_power: float = 9e-2  # 发射功率


class SensorNode:
    """传感器节点，模拟数据缓冲和收集。"""

    def __init__(
        self,
        position: np.ndarray,
        lambda_rate: float,
        buffer_capacity: float = 5000.0,
    ):
        """
        初始化传感器节点。

        Args:
            position: 节点位置 [x, y, z]
            lambda_rate: 数据到达率（泊松参数）
            buffer_capacity: 缓冲区容量
        """
        self.position = np.asarray(position, dtype=np.float64)
        self.lambda_rate = lambda_rate
        self.buffer_capacity = buffer_capacity

        # 当前缓冲区数据量
        self.buffer_size = np.random.uniform(0, buffer_capacity * 0.2)

        # 数据溢出标志
        self.overflowed = False

    def update(self) -> float:
        """
        更新数据缓冲（泊松到达）。

        Returns:
            新到达的数据量
        """
        # 泊松到达
        new_data = np.random.poisson(self.lambda_rate)
        self.buffer_size += new_data

        # 检查溢出
        if self.buffer_size >= self.buffer_capacity:
            self.buffer_size = self.buffer_capacity
            self.overflowed = True

        return new_data

    def collect_data(self) -> float:
        """
        收集数据（清空缓冲区）。

        Returns:
            收集到的数据量
        """
        collected = self.buffer_size
        self.buffer_size = 0.0
        self.overflowed = False
        return collected

    @property
    def buffer_ratio(self) -> float:
        """缓冲区占用率。"""
        return self.buffer_size / self.buffer_capacity

    @property
    def priority(self) -> float:
        """节点优先级（基于数据量和到达率）。"""
        return self.lambda_rate * self.buffer_ratio


class DataCollectionEnv(BaseAUVEnv):
    """
    数据采集任务环境（单 AUV）。

    Objective: Navigate to sensor nodes and collect data.
    Success: Collect data from target node.
    Failure: Collision, boundary violation, or timeout.

    Configuration (via config dict):
        border_x: 200.0
        border_y: 200.0
        border_z: 100.0
        safe_dist: 10.0
        n_nodes: 10
        collection_radius: 15.0
        max_collections: 5
        
        reward_weights:
            distance: 40.0
            collection: 40.0
            collision: 10.0
            boundary: 6.0
            terrain: 12.0
            energy: 0.1
            overflow: 5.0
    """

    task_name = 'data_collection'
    
    REWARD_SCHEMA = {
        'distance': (40.0, True),
        'collection': (40.0, False),
        'collision': (10.0, True),
        'boundary': (6.0, True),
        'terrain': (12.0, True),
        'energy': (0.1, True),
        'overflow': (5.0, True),
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # 任务参数 (从 TaskConfig 获取)
        task_cfg = self._task_config.extra
        
        # 安全距离
        self._safe_dist = task_cfg.get('safe_dist', 10.0)

        # 传感器节点配置
        self._n_nodes = self._task_config.n_nodes
        self._lambda_options = task_cfg.get('lambda_options', [4, 6, 9, 12])
        self._buffer_capacity = task_cfg.get('buffer_capacity', 5000.0)
        self._collection_radius = task_cfg.get('collection_radius', 15.0)

        # 通信参数
        self._freq_khz = task_cfg.get('frequency_khz', 20.0)
        self._bandwidth = task_cfg.get('bandwidth', 1.0)
        self._transmit_power = task_cfg.get('transmit_power', 9e-2)

        # 任务参数
        self._max_collections = task_cfg.get('max_collections', 5)
        self._target_selection_lambda = task_cfg.get('target_selection_lambda', 0.05)

        # 奖励权重
        self._reward_weights = self._load_reward_weights()
        # reward_model 的边界与地形依赖 reset 后更新
        self.reward_model = None

        # 运行时状态
        self._sensor_nodes: List[SensorNode] = []
        self._target_node_idx: int = 0
        self._collection_count: int = 0
        self._overflow_count: int = 0
        self._current_velocity_h: np.ndarray = np.zeros(2)
        
        # 观测空间（包含任务特定观测）
        import gymnasium as gym
        sonar_cfg = self._env_config.sonar
        if getattr(sonar_cfg, "downsample", False):
            sonar_size = sonar_cfg.downsampled_size[0] * sonar_cfg.downsampled_size[1]
        else:
            sonar_size = sonar_cfg.horizontal_beams * sonar_cfg.vertical_beams

        base_obs = 9  # 载具状态
        if self._env_config.observe_current:
            base_obs += 3  # 海流
        base_obs += sonar_size  # 声纳
        if self._env_config.energy_enabled:
            base_obs += 3  # 能量

        task_obs = self._task_observation_space_size()
        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(base_obs + task_obs,),
            dtype=np.float32,
        )

    def _task_observation_space_size(self) -> int:
        """返回任务特定观测的维度。"""
        # 5.1 到目标节点的相对位置: 3
        # 5.2 AUV 位置: 3
        # 5.3 海流速度: 2
        # 5.4 地形距离: 1
        # 5.5 航向角: 1
        # 5.6 任务进度: 2
        return 12

    def _load_reward_weights(self) -> Dict[str, float]:
        config_weights = self._env_config.reward_weights or {}
        weights = {}
        for name, (default, is_penalty) in self.REWARD_SCHEMA.items():
            value = config_weights.get(name, default)
            weights[name] = -abs(value) if is_penalty else abs(value)
        return weights

    def _initialize_vehicle_state(self) -> np.ndarray:
        """
        初始化 AUV 到安全的随机位置。
        
        位置在边界内随机，考虑地形约束。
        """
        state = np.zeros(12)
        
        # 使用统一边界或默认值
        if hasattr(self, 'bounds') and self.bounds is not None:
            x_min, x_max = self.bounds.x_bounds
            y_min, y_max = self.bounds.y_bounds
            z_min, z_max = self.bounds.z_bounds
        else:
            x_min, x_max = -100.0, 100.0
            y_min, y_max = -100.0, 100.0
            z_min, z_max = -50.0, 0.0
        
        safe_dist = getattr(self, '_safe_dist', 10.0)
        
        # 随机位置
        x = np.random.uniform(x_min + safe_dist, x_max - safe_dist)
        y = np.random.uniform(y_min + safe_dist, y_max - safe_dist)
        
        # z 坐标：基于地形
        if hasattr(self, 'terrain') and self.terrain is not None:
            terrain_z = self.terrain.get_seafloor_z(x, y)
            z = terrain_z + np.random.uniform(10, 25)
        else:
            z = z_min + np.random.uniform(15, abs(z_min) * 0.5)
        
        state[0:3] = [x, y, z]
        
        # 随机朝向
        state[5] = np.random.uniform(-np.pi, np.pi)
        
        # 初始前向速度
        state[6] = 0.5
        
        return state

    def _task_reset(self) -> Dict[str, Any]:
        """重置数据采集任务状态。"""
        # 使用统一的 bounds（优先），回退到 terrain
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
            # 默认边界
            self._x_min, self._x_max = -100.0, 100.0
            self._y_min, self._y_max = -100.0, 100.0
            self._z_min, self._z_max = -50.0, 0.0
        
        # 兼容旧代码的边界变量
        self._border_x = self._x_max - self._x_min
        self._border_y = self._y_max - self._y_min
        self._border_z = abs(self._z_min)
        self._border = np.array([self._border_x, self._border_y, self._border_z])
        # 初始化/更新奖励模型（依赖边界/地形）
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
        
        # 重置计数
        self._collection_count = 0
        self._overflow_count = 0
        self._current_velocity_h = np.zeros(2)
        self.reward_model.reset()

        # Note: vehicle 初始化已由 BaseAUVEnv.reset() -> _initialize_vehicle_state() 处理

        # 生成传感器节点
        self._sensor_nodes = self._generate_sensor_nodes()

        # 选择初始目标节点
        self._target_node_idx = self._select_target_node()

        return {
            'task_name': self.task_name,
            'n_nodes': self._n_nodes,
            'collection_radius': self._collection_radius,
            'max_collections': self._max_collections,
            'target_node': self._target_node_idx,
            'target_position': self._sensor_nodes[self._target_node_idx].position.tolist(),
        }

    def _generate_sensor_nodes(self) -> List[SensorNode]:
        """生成传感器节点。"""
        nodes = []
        for _ in range(self._n_nodes):
            # 随机位置（使用地形边界）
            x = np.random.uniform(self._x_min + self._safe_dist, self._x_max - self._safe_dist)
            y = np.random.uniform(self._y_min + self._safe_dist, self._y_max - self._safe_dist)

            # z 坐标：放置在海底地表上
            if self.terrain is not None:
                terrain_z = self.terrain.get_seafloor_z(x, y)
                z = terrain_z + 1.5  # 稍微高于海底（传感器高度的一半）
            else:
                z = self._z_min + 5  # 无地形时放在底部附近

            position = np.array([x, y, z])

            # 随机数据到达率
            lambda_rate = np.random.choice(self._lambda_options)

            node = SensorNode(
                position=position,
                lambda_rate=lambda_rate,
                buffer_capacity=self._buffer_capacity,
            )
            nodes.append(node)

        return nodes

    def _select_target_node(self, exclude_idx: Optional[int] = None) -> int:
        """
        选择目标传感器节点。

        基于优先级（数据量 * 到达率）和距离加权选择。
        """
        position = self.vehicle.position
        scores = []

        for i, node in enumerate(self._sensor_nodes):
            if exclude_idx is not None and i == exclude_idx:
                scores.append(-np.inf)
                continue

            # 距离
            dist = np.linalg.norm(node.position - position)

            # 优先级分数：数据量 * 到达率 - 距离权重
            score = node.priority - self._target_selection_lambda * dist
            scores.append(score)

        return int(np.argmax(scores))

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """
        执行数据采集任务步骤：
        - 推进所有节点数据到达过程，并统计溢出节点数
        - 判断是否进入采集半径并完成数据拉取/目标切换
        - 记录距离、收集次数、海流水平速度等运行信息
        """
        # 更新所有传感器节点的数据缓冲
        overflow_this_step = 0
        for node in self._sensor_nodes:
            node.update()
            if node.overflowed:
                overflow_this_step += 1

        self._overflow_count = overflow_this_step

        # 获取目标节点
        target_node = self._sensor_nodes[self._target_node_idx]
        target_position = target_node.position

        # 计算到目标的距离
        position = self.vehicle.position
        distance_to_target = float(np.linalg.norm(position - target_position))

        # 检查是否到达目标节点
        collected = False
        data_collected = 0.0
        data_rate = 0.0

        if distance_to_target < self._collection_radius:
            # 收集数据
            data_collected = target_node.collect_data()
            data_rate = self._calc_data_rate(distance_to_target)
            collected = True
            self._collection_count += 1

            # 选择新目标
            self._target_node_idx = self._select_target_node(exclude_idx=self._target_node_idx)

        # 更新海流速度记录
        if self.current is not None:
            current_vel = self.current(self.vehicle.state)
            self._current_velocity_h = current_vel[:2]

        progress = self._collection_count / self._max_collections

        return progress, {
            'target_node': self._target_node_idx,
            'target_position': target_position,
            'distance_to_target': distance_to_target,
            'collected': collected,
            'data_collected': data_collected,
            'data_rate': data_rate,
            'collection_count': self._collection_count,
            'overflow_count': self._overflow_count,
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """构建任务状态字典。"""
        target_position = task_step_info.get('target_position', np.zeros(3))
        if isinstance(target_position, np.ndarray):
            target_position = target_position.copy()
        else:
            target_position = np.asarray(target_position)

        return {
            'target_position': target_position,
            'target_node': task_step_info.get('target_node', 0),
            'distance_to_target': task_step_info.get('distance_to_target', 0.0),
            'collected': task_step_info.get('collected', False),
            'data_collected': task_step_info.get('data_collected', 0.0),
            'collection_count': task_step_info.get('collection_count', 0),
            'overflow_count': task_step_info.get('overflow_count', 0),
            'progress': progress,
        }

    def _get_observation(self) -> np.ndarray:
        """构建观测向量，包含基础观测和任务特定观测。"""
        from ..components.observation_utils import (
            normalize_vehicle_state,
            normalize_current_velocity,
            normalize_energy_state,
            process_sonar,
        )
        
        obs_parts = []
        
        # 1. 载具状态 (9维)
        obs_parts.append(normalize_vehicle_state(self.vehicle))
        
        # 2. 海流速度 (3维，如果启用)
        if self._env_config.observe_current:
            current_velocity = np.zeros(3)
            if self.current is not None:
                current_velocity = self.current(self.vehicle.state)
            obs_parts.append(normalize_current_velocity(current_velocity))
        
        # 3. 声纳观测
        sensor_readings = self.sensor_system.get_sensor_readings()
        sonar_cfg = self._env_config.sonar
        obs_parts.append(process_sonar(
            sensor_readings,
            downsample=sonar_cfg.downsample,
            target_size=tuple(sonar_cfg.downsampled_size)
        ))
        
        # 4. 能量状态 (3维，如果启用)
        if self._env_config.energy_enabled:
            obs_parts.append(normalize_energy_state(self.energy_monitor))
        
        # 5. 任务特定观测 (12维)
        position = self.vehicle.position
        target_node = self._sensor_nodes[self._target_node_idx]
        target_position = target_node.position

        task_obs = []

        # 5.1 到目标节点的相对位置（归一化）: 3
        rel_pos = (target_position - position) / self._border
        task_obs.extend(rel_pos.tolist())

        # 5.2 AUV 位置（归一化）: 3
        norm_pos = position / self._border
        task_obs.extend(norm_pos.tolist())

        # 5.3 地形距离（归一化）: 1
        if self.terrain is not None:
            terrain_z = self.terrain.get_seafloor_z(position[0], position[1])
            terrain_dist = (position[2] - terrain_z) / self._border_z
        else:
            terrain_dist = 1.0
        task_obs.append(terrain_dist)

        # 5.4 任务进度: 2
        collection_progress = self._collection_count / self._max_collections
        overflow_ratio = self._overflow_count / self._n_nodes
        task_obs.extend([collection_progress, overflow_ratio])

        obs_parts.append(np.array(task_obs, dtype=np.float32))
        
        return np.concatenate(obs_parts).astype(np.float32)

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """计算数据采集奖励。"""
        return self.reward_model.compute(state_dict, action)

    def _calc_boundary_penalty(self, position: np.ndarray) -> float:
        """计算边界惩罚。"""
        penalty = 0.0
        threshold = 1.5 * self._safe_dist

        # X 边界
        x_dist = min(position[0] - self._x_min, self._x_max - position[0])
        if x_dist < threshold:
            penalty += (threshold - x_dist) / threshold

        # Y 边界
        y_dist = min(position[1] - self._y_min, self._y_max - position[1])
        if y_dist < threshold:
            penalty += (threshold - y_dist) / threshold

        return penalty

    def _calc_terrain_penalty(self, position: np.ndarray) -> float:
        """计算地形距离惩罚。"""
        if self.terrain is None:
            return 0.0

        terrain_z = self.terrain.get_seafloor_z(position[0], position[1])
        terrain_dist = position[2] - terrain_z  # 距离海底（NED 坐标系中 z 向下为正）

        # terrain_dist > 0 表示在海底上方（正常）
        # terrain_dist < 0 表示在海底下方（危险）
        if terrain_dist < self._safe_dist:
            return max(0.0, (self._safe_dist - terrain_dist) / self._safe_dist)

        return 0.0

    def _calc_data_rate(self, distance: float) -> float:
        """
        计算数据传输速率。

        基于声学通信模型。
        """
        f = self._freq_khz
        b = self._bandwidth
        d = max(distance, 0.1)  # 避免除零

        # 噪声级计算
        f1 = f - b / 2
        lg_nt = 17 - 30 * math.log10(f1)
        lg_ns = 40 + 26 * math.log10(f1) - 60 * math.log10(f + 0.03)
        lg_nw = 50 + 20 * math.log10(f1) - 40 * math.log10(f + 0.4)
        lg_nth = -15 + 20 * math.log10(f1)

        nl = 10 * math.log10(
            1000 * b * (10 ** (lg_nt / 10) + 10 ** (lg_ns / 10) +
                        10 ** (lg_nw / 10) + 10 ** (lg_nth / 10))
        )

        # 传输损耗
        alpha = (0.11 * (f1 ** 2) / (1 + f1 ** 2) +
                 44 * (f1 ** 2) / (4100 + f1 ** 2) +
                 2.75e-4 * (f1 ** 2) + 0.003)
        tl = 15 * math.log10(d) + alpha * 0.001 * d

        # 信号级
        sl = 10 * math.log10(self._transmit_power) + 170.77

        # 数据速率
        rate = 0.001 * b * math.log(1 + 10 ** ((sl - tl - nl) / 10), 2)
        return max(rate, 0.0)

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """成功终止：完成所有数据收集。"""
        return self._collection_count >= self._max_collections

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """截断：碰撞、越界或超时。"""
        # 碰撞
        if state_dict.get('collided', False):
            return True
        if state_dict.get('seafloor_collision', False):
            return True

        # 越界检查
        position = state_dict.get('position', np.zeros(3))
        if self._is_out_of_bounds(position):
            return True

        # 基础截断（步数、奖励）
        return self._check_base_truncation()

    def _is_out_of_bounds(self, position: np.ndarray) -> bool:
        """检查是否越界。"""
        if position[0] < self._x_min or position[0] > self._x_max:
            return True
        if position[1] < self._y_min or position[1] > self._y_max:
            return True
        return False

    def get_sensor_nodes_info(self) -> List[Dict[str, Any]]:
        """获取所有传感器节点信息（用于可视化）。"""
        return [
            {
                'position': node.position.tolist(),
                'buffer_ratio': node.buffer_ratio,
                'lambda_rate': node.lambda_rate,
                'overflowed': node.overflowed,
            }
            for node in self._sensor_nodes
        ]

    def get_target_node_info(self) -> Dict[str, Any]:
        """获取当前目标节点信息。"""
        node = self._sensor_nodes[self._target_node_idx]
        return {
            'index': self._target_node_idx,
            'position': node.position.tolist(),
            'buffer_ratio': node.buffer_ratio,
            'lambda_rate': node.lambda_rate,
        }
