"""
动态目标追踪环境。

任务目标：AUV 在复杂海洋环境中追踪一个自主运动目标，
保持期望跟踪距离，并尽量让目标维持在载体前方可观测区域内。

设计原则：
- 不复用 trajectory/path 参考，而是引入独立运动目标
- 观测以 USBL 相对测量为主，可选叠加 FLS 与能量信息
- 任务复杂度控制在 benchmark 友好范围，不引入额外估计器链路
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from ..base_env import BaseAUVEnv
from ..components import TerminationReason
from ..components.observation import (
    FLS,
    FLSConfig,
    USBL,
    normalize_current_velocity,
    normalize_energy_state,
    normalize_vehicle_state,
)
from ...config import USBLConfig
from ...utils import Rzyx
from .rewards import TargetTrackingReward


class TargetTrackingEnv(BaseAUVEnv):
    """动态目标追踪任务环境。"""

    task_name = 'target_tracking'
    _default_config_yaml = 'target_tracking/default'

    def __init__(self, env_config=None, *args, **kwargs):
        if env_config is None:
            try:
                from ...config import Config
                env_config = Config.from_yaml(self._default_config_yaml)
            except Exception:
                pass

        super().__init__(env_config=env_config, *args, **kwargs)

        cfg = self._env_config
        tc = self._task_config

        self._target_distance = tc.target_distance
        self._distance_tolerance = tc.distance_tolerance
        self._max_distance = tc.max_distance
        self._hold_duration = tc.hold_duration
        self._lost_steps_limit = tc.lost_steps_limit
        self._spawn_radius = tc.spawn_radius
        self._target_speed = tc.target_speed
        self._max_target_speed = tc.max_target_speed
        self._motion_pattern = tc.motion_pattern
        self._heading_noise_std = tc.heading_noise_std
        self._turn_rate = tc.turn_rate
        self._vertical_rate = tc.vertical_rate
        self._target_collision_distance = tc.target_collision_distance
        self._azimuth_tolerance = np.deg2rad(tc.azimuth_tolerance_deg)
        self._elevation_tolerance = np.deg2rad(tc.elevation_tolerance_deg)

        self.usbl = USBL(cfg.usbl if isinstance(cfg.usbl, USBLConfig) else USBLConfig())

        self._enable_fls = getattr(tc, 'enable_fls', True)
        if self._enable_fls:
            fls_raw = getattr(tc, 'fls', None) or {}
            if isinstance(fls_raw, dict) and fls_raw:
                self.fls = FLS(FLSConfig.from_dict(fls_raw))
            else:
                self.fls = FLS(FLSConfig.obstacle_avoidance())
        else:
            self.fls = None

        reward_configs = cfg.reward_configs
        self.reward_model = TargetTrackingReward(
            range_cfg=reward_configs.get('range_tracking', {}),
            bearing_cfg=reward_configs.get('bearing_alignment', {}),
            visibility_cfg=reward_configs.get('visibility', {}),
            max_distance=self._max_distance,
        )

        obs_dim = 9
        if cfg.observe_current:
            obs_dim += 3
        obs_dim += self.usbl.observation_size
        obs_dim += 3  # relative velocity in body frame
        obs_dim += 1  # normalized distance error
        obs_dim += 1  # normalized closing speed
        obs_dim += 1  # stable progress
        if self.fls is not None:
            obs_dim += self.fls.n_beams
        if cfg.energy_enabled:
            obs_dim += 3

        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32,
        )

        self._target_position = np.zeros(3, dtype=np.float64)
        self._target_velocity = np.zeros(3, dtype=np.float64)
        self._target_heading = 0.0
        self._target_phase = 0.0
        self._tracking_stable_steps = 0
        self._lost_target_steps = 0
        self._target_measurement: Optional[Dict[str, float]] = None
        self._target_collision = False
        self._closing_speed = 0.0
        self._relative_speed = 0.0
        self._distance_to_target = float('inf')
        self._distance_error = float('inf')
        self._sonar_ranges: Optional[np.ndarray] = None

    def _initialize_vehicle_state(self) -> np.ndarray:
        state = np.zeros(12)

        heading_unit = np.array([
            np.cos(self._target_heading),
            np.sin(self._target_heading),
            0.0,
        ])
        lateral_unit = np.array([
            -heading_unit[1],
            heading_unit[0],
            0.0,
        ])

        spawn_distance = self._target_distance + self.np_random.uniform(-2.0, 2.0)
        lateral_offset = self.np_random.uniform(-4.0, 4.0)

        vehicle_pos = (
            self._target_position
            - heading_unit * spawn_distance
            + lateral_unit * lateral_offset
        )
        vehicle_pos[2] = self._target_position[2] + self.np_random.uniform(-1.5, 1.5)
        vehicle_pos = self._clip_position_to_world(vehicle_pos)

        state[0:3] = vehicle_pos
        state[5] = self._target_heading + self.np_random.uniform(-0.25, 0.25)
        state[6] = np.clip(self._target_speed, 0.3, 1.5)
        return state

    def _task_reset(self) -> Dict[str, Any]:
        self._generate_obstacles()

        self._target_phase = float(self.np_random.uniform(0.0, 2.0 * np.pi))
        self._target_heading = float(self.np_random.uniform(-np.pi, np.pi))

        self._target_position = self._sample_target_position()
        self._target_velocity = self._compute_target_velocity(phase=self._target_phase)

        self._tracking_stable_steps = 0
        self._lost_target_steps = 0
        self._target_measurement = None
        self._target_collision = False
        self._distance_to_target = float('inf')
        self._distance_error = float('inf')
        self._closing_speed = 0.0
        self._relative_speed = 0.0
        self._sonar_ranges = None

        self.usbl.reset()
        if self.fls is not None:
            self.fls.reset()
        self.reward_model.reset()

        return {
            'task_name': self.task_name,
            'target_distance': self._target_distance,
            'distance_tolerance': self._distance_tolerance,
            'max_distance': self._max_distance,
            'motion_pattern': self._motion_pattern,
        }

    def _on_reset_complete(self) -> None:
        self._refresh_tracking_state()
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        self._advance_target()
        self._refresh_tracking_state()

        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )

        return self.current_time, {
            'target_position': self._target_position.copy(),
            'target_velocity': self._target_velocity.copy(),
            'distance_to_target': self._distance_to_target,
            'distance_error': self._distance_error,
            'target_detected': bool(self._target_measurement and self._target_measurement['detected']),
            'target_quality': 0.0 if self._target_measurement is None else self._target_measurement['quality'],
            'tracking_stable_steps': self._tracking_stable_steps,
            'lost_target_steps': self._lost_target_steps,
            'closing_speed': self._closing_speed,
            'relative_speed': self._relative_speed,
            'target_collision': self._target_collision,
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        measurement = self._target_measurement or {
            'range': 1.0,
            'azimuth': 0.0,
            'elevation': 0.0,
            'quality': 0.0,
            'detected': False,
        }

        tracking_success = self._tracking_stable_steps >= self._hold_duration

        return {
            'progress': progress,
            'target_position': task_step_info['target_position'],
            'target_velocity': task_step_info['target_velocity'],
            'distance_to_target': task_step_info['distance_to_target'],
            'distance_error': task_step_info['distance_error'],
            'target_detected': task_step_info['target_detected'],
            'target_quality': task_step_info['target_quality'],
            'azimuth_error': float(measurement['azimuth']),
            'elevation_error': float(measurement['elevation']),
            'relative_speed': task_step_info['relative_speed'],
            'closing_speed': task_step_info['closing_speed'],
            'tracking_stable_steps': task_step_info['tracking_stable_steps'],
            'lost_target_steps': task_step_info['lost_target_steps'],
            'tracking_success': tracking_success,
            'target_collision': task_step_info['target_collision'],
        }

    def _get_observation(self) -> np.ndarray:
        obs_parts = [normalize_vehicle_state(self.vehicle)]

        if self._env_config.observe_current:
            current_velocity = np.zeros(3)
            if self.current is not None:
                current_velocity = self.current(self.vehicle.state)
            obs_parts.append(normalize_current_velocity(current_velocity))

        if self._target_measurement is None:
            obs_parts.append(np.array([-1.0, 0.0, 0.0, -1.0], dtype=np.float32))
        else:
            measurement = self._target_measurement
            obs_parts.append(np.array([
                measurement['range'] * 2 - 1,
                np.clip(measurement['azimuth'] / np.pi, -1.0, 1.0),
                np.clip(measurement['elevation'] / (np.pi / 2), -1.0, 1.0),
                measurement['quality'] * 2 - 1,
            ], dtype=np.float32))

        rel_vel_body = self._compute_relative_velocity_body()
        obs_parts.append(
            np.clip(rel_vel_body / max(self._max_target_speed, 1e-6), -1.0, 1.0).astype(np.float32)
        )

        distance_error_norm = np.clip(
            self._distance_error / max(self._distance_tolerance, 1e-6), -1.0, 1.0
        )
        obs_parts.append(np.array([distance_error_norm], dtype=np.float32))

        closing_speed_norm = np.clip(
            self._closing_speed / max(self._max_target_speed, 1e-6), -1.0, 1.0
        )
        obs_parts.append(np.array([closing_speed_norm], dtype=np.float32))

        stable_progress = min(self._tracking_stable_steps / max(self._hold_duration, 1), 1.0)
        obs_parts.append(np.array([stable_progress], dtype=np.float32))

        if self.fls is not None:
            if self._sonar_ranges is not None:
                obs_parts.append(self.fls.ranges_to_distances_normalized(self._sonar_ranges))
            else:
                obs_parts.append(np.ones(self.fls.n_beams, dtype=np.float32))

        if self._env_config.energy_enabled:
            obs_parts.append(normalize_energy_state(self.energy_monitor))

        return np.concatenate(obs_parts).astype(np.float32)

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        reward_components, detail_info = self.reward_model.compute(
            state_dict,
            action,
            energy_monitor=self.energy_monitor,
        )

        reward_weights = self._env_config.reward_weights or {}

        total_reward = 0.0
        reward_info: Dict[str, float] = {}

        for component_name, component_value in reward_components.items():
            weight = reward_weights.get(component_name, 1.0)
            weighted_value = component_value * weight
            total_reward += weighted_value
            reward_info[f'r_{component_name}'] = weighted_value
            reward_info[f'r_{component_name}_raw'] = component_value

        reward_info.update(detail_info)
        reward_info['total'] = total_reward
        return total_reward, reward_info

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        self.termination_tracker.set_step_count(self._step_count)

        if self._tracking_stable_steps >= self._hold_duration:
            self.termination_tracker.set_success(
                distance_to_target=state_dict.get('distance_to_target', 0.0),
                stable_steps=self._tracking_stable_steps,
            )
            return True

        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        self.termination_tracker.set_step_count(self._step_count)

        if state_dict.get('distance_to_target', float('inf')) > self._max_distance:
            self.termination_tracker._set_truncated(
                TerminationReason.OUT_OF_BOUNDS,
                distance_to_target=state_dict.get('distance_to_target', float('inf')),
                max_distance=self._max_distance,
            )
            return True

        if self._lost_target_steps > self._lost_steps_limit:
            self.termination_tracker._set_truncated(
                TerminationReason.PROGRESS_STALLED,
                lost_target_steps=self._lost_target_steps,
                lost_steps_limit=self._lost_steps_limit,
            )
            return True

        if state_dict.get('target_collision', False):
            self.termination_tracker._set_truncated(
                TerminationReason.COLLISION_OBSTACLE,
                distance_to_target=state_dict.get('distance_to_target', 0.0),
                target_collision_distance=self._target_collision_distance,
            )
            return True

        return self._check_base_truncation(state_dict)

    def get_termination_reason(self) -> 'TerminationReason':
        return self.termination_tracker.reason

    def get_termination_info(self) -> Dict[str, Any]:
        return self.termination_tracker.get_termination_info().to_dict()

    # ------------------------------------------------------------------
    # 目标状态更新
    # ------------------------------------------------------------------

    def _sample_target_position(self) -> np.ndarray:
        if self.bounds is not None:
            x_min, x_max = self.bounds.x_bounds
            y_min, y_max = self.bounds.y_bounds
            z_min, z_max = self.bounds.operational_z_range
        else:
            x_min, x_max = -150.0, 150.0
            y_min, y_max = -150.0, 150.0
            z_min, z_max = -50.0, -5.0

        margin = max(self._spawn_radius + self._max_distance * 0.5, 20.0)
        x = self.np_random.uniform(x_min + margin, x_max - margin)
        y = self.np_random.uniform(y_min + margin, y_max - margin)
        z = self.np_random.uniform(z_min + 3.0, z_max - 1.0)

        pos = np.array([x, y, z], dtype=np.float64)
        return self._clip_position_to_world(pos)

    def _compute_target_velocity(self, phase: Optional[float] = None) -> np.ndarray:
        phase = self._target_phase if phase is None else phase

        speed_mod = 0.15 * np.sin(phase)
        speed = np.clip(self._target_speed + speed_mod, 0.3, self._max_target_speed)

        if self._motion_pattern == 'patrol':
            heading = self._target_heading + 0.35 * np.sin(phase)
        else:
            heading = self._target_heading

        vertical_velocity = self._vertical_rate * np.sin(0.5 * phase)

        return np.array([
            speed * np.cos(heading),
            speed * np.sin(heading),
            vertical_velocity,
        ], dtype=np.float64)

    def _advance_target(self) -> None:
        dt = self._env_config.step_size
        self._target_phase += dt

        self._target_heading += self.np_random.normal(0.0, self._heading_noise_std) * dt
        self._target_velocity = self._compute_target_velocity()
        self._target_position = self._target_position + self._target_velocity * dt
        self._target_position, self._target_velocity = self._apply_target_bounds(
            self._target_position,
            self._target_velocity,
        )
        self._target_heading = float(np.arctan2(self._target_velocity[1], self._target_velocity[0]))

    def _apply_target_bounds(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        pos = np.array(position, copy=True, dtype=np.float64)
        vel = np.array(velocity, copy=True, dtype=np.float64)

        if self.bounds is not None:
            x_min, x_max = self.bounds.x_bounds
            y_min, y_max = self.bounds.y_bounds
            z_min, z_max = self.bounds.operational_z_range
        else:
            x_min, x_max = -150.0, 150.0
            y_min, y_max = -150.0, 150.0
            z_min, z_max = -50.0, -5.0

        if pos[0] < x_min or pos[0] > x_max:
            pos[0] = np.clip(pos[0], x_min, x_max)
            vel[0] *= -1.0
        if pos[1] < y_min or pos[1] > y_max:
            pos[1] = np.clip(pos[1], y_min, y_max)
            vel[1] *= -1.0

        min_z = z_min
        if self.terrain is not None:
            seafloor_z = self.terrain.get_seafloor_z(pos[0], pos[1])
            min_z = max(min_z, seafloor_z + 3.0)

        if pos[2] < min_z or pos[2] > z_max:
            pos[2] = np.clip(pos[2], min_z, z_max)
            vel[2] *= -1.0

        return pos, vel

    def _clip_position_to_world(self, position: np.ndarray) -> np.ndarray:
        pos = np.array(position, copy=True, dtype=np.float64)

        if self.bounds is not None:
            x_min, x_max = self.bounds.x_bounds
            y_min, y_max = self.bounds.y_bounds
            z_min, z_max = self.bounds.operational_z_range
            pos[0] = np.clip(pos[0], x_min, x_max)
            pos[1] = np.clip(pos[1], y_min, y_max)
            pos[2] = np.clip(pos[2], z_min, z_max)

        if self.terrain is not None:
            seafloor_z = self.terrain.get_seafloor_z(pos[0], pos[1])
            pos[2] = max(pos[2], seafloor_z + 3.0)

        return pos

    def _refresh_tracking_state(self) -> None:
        self._target_measurement = self.usbl.measure(
            self.vehicle.position,
            self.vehicle.attitude,
            self._target_position,
            self.np_random,
        )

        rel_world = self._target_position - self.vehicle.position
        self._distance_to_target = float(np.linalg.norm(rel_world))
        self._distance_error = self._distance_to_target - self._target_distance
        self._relative_speed = float(np.linalg.norm(self._compute_relative_velocity_world()))

        if self._distance_to_target > 1e-6:
            self._closing_speed = float(
                np.dot(self._compute_relative_velocity_world(), rel_world) / self._distance_to_target
            )
        else:
            self._closing_speed = 0.0

        self._target_collision = self._distance_to_target <= self._target_collision_distance

        if self._target_measurement['detected']:
            self._lost_target_steps = 0
        else:
            self._lost_target_steps += 1

        if self._is_tracking_stable():
            self._tracking_stable_steps += 1
        else:
            self._tracking_stable_steps = 0

    def _is_tracking_stable(self) -> bool:
        if self._target_measurement is None or not self._target_measurement['detected']:
            return False

        if abs(self._distance_error) > self._distance_tolerance:
            return False

        if abs(self._target_measurement['azimuth']) > self._azimuth_tolerance:
            return False

        if abs(self._target_measurement['elevation']) > self._elevation_tolerance:
            return False

        return True

    def _compute_relative_velocity_world(self) -> np.ndarray:
        R = Rzyx(*self.vehicle.attitude)
        vehicle_velocity_world = R @ self.vehicle.relative_velocity[:3]
        return self._target_velocity - vehicle_velocity_world

    def _compute_relative_velocity_body(self) -> np.ndarray:
        R = Rzyx(*self.vehicle.attitude)
        return R.T @ self._compute_relative_velocity_world()
