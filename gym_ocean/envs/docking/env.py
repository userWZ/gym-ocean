"""
对接任务环境 v3。

目标：接近并与目标站对接。
成功：以正确的对准角度和安全速度（≤ max_contact_velocity）进入对接区域。
失败：碰撞、距离过远、或超速接触。

v3 改进（基于 Palomeras & Ridao 2024 论文）：
- 漏斗几何对接质量评估（基于 Esteba et al. 2021 的几何度量）
- 接触速度约束（max_contact_velocity，默认 0.3 m/s）
- 区分「成功对接」与「超速碰撞对接站」
- 改进的奖励函数：用几何质量替代固定对接奖金

保留特性（v2）：
- AcousticBeacon (USBL) 声学定位
- 体坐标系下的接近速度分解
- 距离感知的对准惩罚
- 进近走廊信息
- 难度分级初始化
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from ...utils import geomutils, Rzyx
from .rewards import DockingReward
from ..components.observation import (
    ForwardLookingSonar,
    FLSConfig,
    AcousticBeacon,
    AcousticBeaconConfig,
    normalize_vehicle_state,
    normalize_current_velocity,
    normalize_energy_state,
)


class DockingEnv(BaseAUVEnv):
    """
    对接任务环境 v3（含漏斗几何质量评估 + 接触速度约束）。

    观测空间 (~22D without FLS, ~46D with FLS):
        - 载具状态 (9D): 线速度 + 姿态 + 角速度
        - 声学信标 (4D): range + azimuth + elevation + quality
        - 接近速度 (2D): 纵向速度 + 横向速度
        - 走廊偏差 (1D): 偏离接近锥角度
        - 归一化距离 (1D): distance / max_distance
        - 海流速度 (3D, optional)
        - FLS 声纳 (24D, optional)
        - 能量状态 (3D, optional)

    对接成功条件:
        - 距离 ≤ docking_distance
        - 对准误差 ≤ alignment_threshold
        - 接触速度 ≤ max_contact_velocity (默认 0.3 m/s)
    """

    task_name = 'docking'

    REWARD_SCHEMA = {
        'distance': (3.0, False),
        'alignment': (1.0, True),
        'speed': (0.3, True),
        'corridor': (0.5, False),
        'collision': (20.0, True),
        'contact': (200.0, False),
    }

    def __init__(self, docking_position: Optional[np.ndarray] = None, *args, **kwargs):
        self._external_docking_position = docking_position
        super().__init__(*args, **kwargs)

        tc = self._task_config

        self._docking_distance_threshold = tc.docking_distance
        self._alignment_threshold = np.deg2rad(tc.alignment_threshold)
        self._max_distance = tc.max_distance
        self._cruise_speed = tc.cruise_speed
        self._max_contact_velocity = getattr(tc, 'max_contact_velocity', 0.3)
        self._difficulty = getattr(tc, 'difficulty', 'medium')
        self._enable_fls = getattr(tc, 'enable_fls', True)

        self._reward_weights = self._load_reward_weights()

        cone_cfg = tc.approach_cone or {}
        cone_angle = cone_cfg.get('angle', 30) if isinstance(cone_cfg, dict) else 30

        funnel_cfg = getattr(tc, 'funnel', None) or {}
        funnel_half_length = funnel_cfg.get('half_length', 2.0)
        funnel_half_width = funnel_cfg.get('half_width', 0.5)

        self.reward_model = DockingReward(
            weights=self._reward_weights,
            docking_distance_threshold=self._docking_distance_threshold,
            alignment_threshold=self._alignment_threshold,
            max_distance=self._max_distance,
            cruise_speed=self._cruise_speed,
            max_contact_velocity=self._max_contact_velocity,
            approach_cone_angle=cone_angle,
            funnel_half_length=funnel_half_length,
            funnel_half_width=funnel_half_width,
        )

        self._docking_position = self._external_docking_position
        self._approach_phase = 'approach'

        # Sensors
        beacon_preset = getattr(tc, 'beacon_noise', 'no_noise')
        beacon_cfg = AcousticBeaconConfig.from_dict({'preset': beacon_preset})
        self.beacon = AcousticBeacon(beacon_cfg)

        if self._enable_fls:
            self.fls = ForwardLookingSonar(FLSConfig.obstacle_avoidance())
        else:
            self.fls = None

        # Observation space
        import gymnasium as gym
        obs_dim = 9   # vehicle state
        obs_dim += 4  # beacon (range, azimuth, elevation, quality)
        obs_dim += 2  # approach speed (along, lateral)
        obs_dim += 1  # cone deviation
        obs_dim += 1  # normalized distance
        if self._env_config.observe_current:
            obs_dim += 3
        if self.fls is not None:
            obs_dim += self.fls.n_beams
        if self._env_config.energy_enabled:
            obs_dim += 3

        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32,
        )

        self._sonar_ranges: Optional[np.ndarray] = None
        self._corridor_info: Dict[str, float] = {}
        self._load_docking_station_config()

    def _initialize_vehicle_state(self) -> np.ndarray:
        state = np.zeros(12)

        if self._docking_position is None:
            state[0:3] = [0, 0, -10]
            state[6] = 0.5
            return state

        approach_dir = self.docking_station['approach_direction']

        # Difficulty-dependent initialization
        if self._difficulty == 'easy':
            distance = self.np_random.uniform(5, 12)
            lateral_offset = self.np_random.uniform(-2, 2)
            heading_offset = self.np_random.uniform(-np.pi / 6, np.pi / 6)
        elif self._difficulty == 'hard':
            distance = self.np_random.uniform(20, 40)
            lateral_offset = self.np_random.uniform(-10, 10)
            heading_offset = self.np_random.uniform(-np.pi, np.pi)
        else:  # medium (default)
            distance = self.np_random.uniform(10, 25)
            lateral_offset = self.np_random.uniform(-5, 5)
            heading_offset = self.np_random.uniform(-np.pi / 3, np.pi / 3)

        base_pos = self._docking_position - approach_dir * distance

        if np.isclose(approach_dir[0], 0) and np.isclose(approach_dir[1], 0):
            perpendicular = np.array([1.0, 0.0, 0.0])
        else:
            perpendicular = np.array([-approach_dir[1], approach_dir[0], 0.0])
        perpendicular = perpendicular / (np.linalg.norm(perpendicular) + 1e-8)
        base_pos += perpendicular * lateral_offset

        state[0:3] = base_pos

        # Heading roughly toward the dock (not completely random)
        ideal_heading = np.arctan2(approach_dir[1], approach_dir[0])
        state[5] = ideal_heading + heading_offset

        state[6] = 0.5  # initial surge velocity
        return state

    def _load_docking_station_config(self) -> None:
        station_config = self._task_config.docking_station or {}

        self.docking_station = {
            'type': station_config.get('type', 'cylinder'),
            'radius': station_config.get('radius', 3.0),
            'height': station_config.get('height', 2.0),
            'dock_opening': station_config.get('dock_opening', {
                'radius': 1.5, 'depth': 2.0,
            }),
            'approach_cone': self._task_config.approach_cone or station_config.get('approach_cone', {
                'length': 15.0, 'angle': 30, 'visible': True,
            }),
            'beacons': self._task_config.beacons or station_config.get('beacons', {
                'count': 4, 'radius': 0.4, 'color': 'yellow',
            }),
            'approach_direction': np.array([1, 0, 0]),
            'randomization': self._task_config.randomization or station_config.get('randomization', {
                'enabled': False,
                'position': {'x_range': [30, 100], 'y_range': [-50, 50], 'z_range': [-40, -15]},
                'direction': {'mode': 'fixed', 'fixed_direction': [1, 0, 0]},
            }),
        }

    def _load_reward_weights(self) -> Dict[str, float]:
        config_weights = self._env_config.reward_weights or {}
        weights = {}
        for name, (default, is_penalty) in self.REWARD_SCHEMA.items():
            value = config_weights.get(name, default)
            weights[name] = -abs(value) if is_penalty else abs(value)
        return weights

    def _task_reset(self) -> Dict[str, Any]:
        self._randomize_docking_station()
        self._approach_phase = 'approach'
        self.reward_model.reset()
        self.beacon.reset()
        self._corridor_info = {}
        self._sonar_ranges = None
        if self.fls is not None:
            self.fls.reset()

        return {
            'task_name': self.task_name,
            'docking_position': self._docking_position.tolist(),
            'docking_distance_threshold': self._docking_distance_threshold,
            'alignment_threshold': np.rad2deg(self._alignment_threshold),
            'max_distance': self._max_distance,
            'approach_direction': self.docking_station['approach_direction'].tolist(),
            'difficulty': self._difficulty,
        }

    def _randomize_docking_station(self) -> None:
        rand_config = self.docking_station.get('randomization', {})

        if self._external_docking_position is not None:
            self._docking_position = np.asarray(self._external_docking_position)
        elif rand_config.get('enabled', False):
            pos_config = rand_config.get('position', {})
            x = self.np_random.uniform(*pos_config.get('x_range', [30, 100]))
            y = self.np_random.uniform(*pos_config.get('y_range', [-50, 50]))
            z = self.np_random.uniform(*pos_config.get('z_range', [-40, -15]))
            self._docking_position = np.array([x, y, z])
        elif self.path is not None and hasattr(self.path, 'waypoints'):
            self._docking_position = np.asarray(self.path.waypoints[-1])
        else:
            self._docking_position = np.zeros(3)

        if rand_config.get('enabled', False):
            dir_config = rand_config.get('direction', {})
            mode = dir_config.get('mode', 'fixed')
            if mode == 'random_horizontal':
                angle = self.np_random.uniform(0, 2 * np.pi)
                self.docking_station['approach_direction'] = np.array([np.cos(angle), np.sin(angle), 0])
            elif mode == 'random_3d':
                yaw = self.np_random.uniform(0, 2 * np.pi)
                pitch_range = dir_config.get('pitch_range', [-15, 15])
                pitch = np.deg2rad(self.np_random.uniform(*pitch_range))
                self.docking_station['approach_direction'] = np.array([
                    np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch),
                ])
            else:
                self.docking_station['approach_direction'] = np.array(
                    dir_config.get('fixed_direction', [1, 0, 0])
                )
        else:
            self.docking_station['approach_direction'] = np.array([1, 0, 0])

    def _on_reset_complete(self) -> None:
        self._corridor_info = self._compute_approach_corridor_info()
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position, self.vehicle.attitude,
                self.terrain, self.obstacles, self.np_random,
            )

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        distance = float(np.linalg.norm(self.vehicle.position - self._docking_position))
        alignment_error = self._compute_alignment_error()

        self._corridor_info = self._compute_approach_corridor_info()

        # Phase transitions
        if distance <= self._docking_distance_threshold * 3 and alignment_error <= self._alignment_threshold * 2:
            self._approach_phase = 'alignment'
        if distance <= self._docking_distance_threshold * 1.5 and alignment_error <= self._alignment_threshold * 1.5:
            self._approach_phase = 'docking'

        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position, self.vehicle.attitude,
                self.terrain, self.obstacles, self.np_random,
            )

        contact_speed = float(np.linalg.norm(self.vehicle.relative_velocity[:3]))
        entry_angle = self._compute_entry_angle()

        max_dist = max(distance, self._max_distance)
        progress = max(0.0, 1 - distance / max(1.0, max_dist))

        return progress, {
            'docking_distance': distance,
            'docking_alignment': alignment_error,
            'approach_phase': self._approach_phase,
            'approach_speed': self._corridor_info.get('approach_speed', 0.0),
            'lateral_speed': self._corridor_info.get('lateral_speed', 0.0),
            'cone_deviation': self._corridor_info.get('cone_deviation', np.pi),
            'along_distance': self._corridor_info.get('along_distance', distance),
            'lateral_distance': self._corridor_info.get('lateral_distance', 0.0),
            'contact_speed': contact_speed,
            'entry_angle': entry_angle,
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            'docking_distance': task_step_info.get('docking_distance', 0.0),
            'docking_alignment': task_step_info.get('docking_alignment', 0.0),
            'docking_position': self._docking_position,
            'progress': progress,
            'approach_phase': task_step_info.get('approach_phase', 'approach'),
            'approach_speed': task_step_info.get('approach_speed', 0.0),
            'lateral_speed': task_step_info.get('lateral_speed', 0.0),
            'cone_deviation': task_step_info.get('cone_deviation', np.pi),
            'contact_speed': task_step_info.get('contact_speed', 0.0),
            'along_distance': task_step_info.get('along_distance', 0.0),
            'lateral_distance': task_step_info.get('lateral_distance', 0.0),
            'entry_angle': task_step_info.get('entry_angle', 0.0),
        }

    def _get_observation(self) -> np.ndarray:
        obs_parts = []

        # 1. Vehicle state (9D)
        obs_parts.append(normalize_vehicle_state(self.vehicle))

        # 2. Acoustic beacon measurement (4D): range, azimuth, elevation, quality
        if self._docking_position is not None:
            beacon_obs = self.beacon.to_observation(
                self.vehicle.position,
                self.vehicle.attitude,
                self._docking_position,
                self.np_random,
            )
        else:
            beacon_obs = np.zeros(self.beacon.observation_size, dtype=np.float32)
        obs_parts.append(beacon_obs)

        # 3. Approach speed decomposition (2D)
        approach_speed = self._corridor_info.get('approach_speed', 0.0)
        lateral_speed = self._corridor_info.get('lateral_speed', 0.0)
        obs_parts.append(np.array([
            np.clip(approach_speed / max(self._cruise_speed, 0.1), -1, 1),
            np.clip(lateral_speed / max(self._cruise_speed, 0.1), -1, 1),
        ], dtype=np.float32))

        # 4. Cone deviation (1D)
        cone_dev = self._corridor_info.get('cone_deviation', np.pi)
        obs_parts.append(np.array([
            np.clip(cone_dev / np.pi, -1, 1),
        ], dtype=np.float32))

        # 5. Normalized distance (1D)
        distance = float(np.linalg.norm(
            self._docking_position - self.vehicle.position
        )) if self._docking_position is not None else self._max_distance
        obs_parts.append(np.array([
            np.clip(distance / max(self._max_distance, 1.0), 0, 1) * 2 - 1,
        ], dtype=np.float32))

        # 6. Current velocity (3D, optional)
        if self._env_config.observe_current:
            current_velocity = np.zeros(3)
            if self.current is not None:
                current_velocity = self.current(self.vehicle.state)
            obs_parts.append(normalize_current_velocity(current_velocity))

        # 7. FLS sonar ranges (optional)
        if self.fls is not None:
            if self._sonar_ranges is not None:
                obs_parts.append(self.fls.ranges_to_distances_normalized(self._sonar_ranges))
            else:
                obs_parts.append(np.ones(self.fls.n_beams, dtype=np.float32))

        # 8. Energy state (3D, optional)
        if self._env_config.energy_enabled:
            obs_parts.append(normalize_energy_state(self.energy_monitor))

        return np.concatenate(obs_parts).astype(np.float32)

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        return self.reward_model.compute(state_dict, action)

    def _compute_alignment_error(self) -> float:
        if self._docking_position is None:
            return 0.0
        direction = self._docking_position - self.vehicle.position
        horizontal = np.linalg.norm(direction[:2]) + 1e-8
        desired_heading = np.arctan2(direction[1], direction[0])
        desired_pitch = np.arctan2(-direction[2], horizontal)

        heading_error = abs(geomutils.ssa(self.vehicle.heading - desired_heading))
        pitch_error = abs(geomutils.ssa(self.vehicle.pitch - desired_pitch))
        return max(heading_error, pitch_error)

    def _compute_approach_corridor_info(self) -> Dict[str, float]:
        """计算 AUV 相对理想进近走廊的位置和速度信息。"""
        if self._docking_position is None:
            return {
                'cone_deviation': np.pi,
                'approach_speed': 0.0,
                'lateral_speed': 0.0,
                'along_distance': 0.0,
                'lateral_distance': 0.0,
            }

        rel = self._docking_position - self.vehicle.position
        approach_dir = self.docking_station['approach_direction']

        along = float(np.dot(rel, approach_dir))
        lateral_vec = rel - along * approach_dir
        lateral_dist = float(np.linalg.norm(lateral_vec))

        if along > 0:
            cone_deviation = np.arctan2(lateral_dist, along)
        else:
            cone_deviation = np.pi

        R = Rzyx(*self.vehicle.attitude)
        vel_world = R @ self.vehicle.relative_velocity[:3]
        approach_speed = float(np.dot(vel_world, approach_dir))
        lateral_vel = vel_world - approach_speed * approach_dir
        lateral_speed = float(np.linalg.norm(lateral_vel))

        return {
            'cone_deviation': cone_deviation,
            'approach_speed': approach_speed,
            'lateral_speed': lateral_speed,
            'along_distance': along,
            'lateral_distance': lateral_dist,
        }

    def _compute_entry_angle(self) -> float:
        """
        计算 AUV 航向相对漏斗中轴的入射角 (rad)。

        入射角 = 0 表示完美沿进近方向入射；
        绝对值越大表示偏离越严重。
        """
        if self._docking_position is None:
            return 0.0
        approach_dir = self.docking_station['approach_direction']
        heading = self.vehicle.heading
        approach_heading = np.arctan2(approach_dir[1], approach_dir[0])
        return float(geomutils.ssa(heading - approach_heading))

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        distance = state_dict.get('docking_distance', float('inf'))
        alignment = state_dict.get('docking_alignment', float('inf'))
        contact_speed = state_dict.get('contact_speed', float('inf'))

        in_dock_zone = (
            distance <= self._docking_distance_threshold
            and alignment <= self._alignment_threshold
        )
        if not in_dock_zone:
            return False

        return contact_speed <= self._max_contact_velocity

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        if state_dict.get('docking_distance', 0.0) > self._max_distance:
            return True

        distance = state_dict.get('docking_distance', float('inf'))
        alignment = state_dict.get('docking_alignment', float('inf'))
        contact_speed = state_dict.get('contact_speed', float('inf'))
        in_dock_zone = (
            distance <= self._docking_distance_threshold
            and alignment <= self._alignment_threshold
        )
        if in_dock_zone and contact_speed > self._max_contact_velocity:
            return True

        return self._check_base_truncation(state_dict)

    def get_termination_info(self) -> Dict[str, Any]:
        """返回终止/截断的详细原因（无参，从实例状态推导）。"""
        if self._docking_position is None:
            return {'reason': 'unknown', 'success': False}

        distance = float(np.linalg.norm(self.vehicle.position - self._docking_position))
        alignment = self._compute_alignment_error()
        contact_speed = float(np.linalg.norm(self.vehicle.relative_velocity[:3]))

        in_dock_zone = (
            distance <= self._docking_distance_threshold
            and alignment <= self._alignment_threshold
        )

        if in_dock_zone and contact_speed <= self._max_contact_velocity:
            return {'reason': 'docked', 'success': True, 'contact_speed': contact_speed}
        if in_dock_zone and contact_speed > self._max_contact_velocity:
            return {
                'reason': 'overspeed_contact',
                'success': False,
                'contact_speed': contact_speed,
                'max_contact_velocity': self._max_contact_velocity,
            }
        if distance > self._max_distance:
            return {'reason': 'max_distance_exceeded', 'success': False}
        return {'reason': 'max_steps', 'success': False}
