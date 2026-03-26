"""
深度跟踪环境

任务目标：AUV 跟踪时变深度剖面（或保持恒定深度），
聚焦垂直通道控制能力。

支持三种深度剖面：
- constant:    保持固定深度
- sinusoidal:  锯齿形/正弦周期升降（Yo-Yo 采样）
- step:        阶跃深度变化（考验响应速度）

观测空间 (~12-18 维)：
    [0:9]   normalize_vehicle_state    速度+姿态+角速度
    [9]     depth_error_norm           归一化深度误差
    [10]    target_depth_rate_norm     目标深度变化速率
    [11:14] current_velocity           洋流速度（如启用）
    [14:17] energy_state               能量状态（如启用）
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import gymnasium as gym

from ..base_env import BaseAUVEnv
from .rewards import DepthTrackingReward
from ..components.observation import (
    normalize_vehicle_state,
    normalize_current_velocity,
    normalize_energy_state,
    ForwardLookingSonar,
    FLSConfig,
    DVL,
    DVLConfig,
)


class DepthTrackingEnv(BaseAUVEnv):
    """
    深度跟踪任务环境。

    配置文件：gym_ocean/config/depth_tracking/default.yaml
    """

    task_name = 'depth_tracking'
    _default_config_yaml = 'depth_tracking/default'

    def __init__(self, env_config=None, *args, **kwargs):
        if env_config is None:
            try:
                from ...config import Config
                env_config = Config.from_yaml('depth_tracking/default')
            except Exception:
                pass

        super().__init__(env_config=env_config, *args, **kwargs)

        cfg = self._env_config
        tc = self._task_config

        self._profile = tc.profile
        self._target_depth_const = tc.target_depth
        self._depth_range = tuple(tc.depth_range)
        self._amplitude = tc.amplitude
        self._period_steps = tc.period_steps
        self._step_interval = tc.step_interval
        self._max_depth_error = tc.max_depth_error
        self._hold_duration = tc.hold_duration
        self._spawn_x_range = tuple(tc.spawn_x_range)

        self._enable_fls = getattr(self._task_config, 'enable_fls', False)
        if self._enable_fls:
            self.fls = ForwardLookingSonar(FLSConfig.obstacle_avoidance())
        else:
            self.fls = None
        self._sonar_ranges: Optional[np.ndarray] = None

        self._enable_dvl = getattr(self._task_config, 'enable_dvl', False)
        if self._enable_dvl:
            dvl_raw = getattr(self._task_config, 'dvl', None) or {}
            self.dvl = DVL(DVLConfig.from_dict(dvl_raw))
        else:
            self.dvl = None

        reward_configs = cfg.reward_configs
        self.reward_model = DepthTrackingReward(
            depth_cfg=reward_configs.get('depth_tracking', {}),
            pitch_cfg=reward_configs.get('pitch_stability', {}),
            max_depth_error=self._max_depth_error,
        )

        obs_dim = 9 + 2
        if cfg.observe_current:
            obs_dim += 3
        if self.fls is not None:
            obs_dim += self.fls.n_beams
        if self.dvl is not None:
            obs_dim += self.dvl.observation_size
        if cfg.energy_enabled:
            obs_dim += 3

        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32,
        )

        # 任务状态
        self._target_depth: float = self._target_depth_const
        self._prev_target_depth: float = self._target_depth_const
        self._consecutive_on_target: int = 0
        self._depth_center: float = self._target_depth_const
        self._step_depths: list = []

    # ------------------------------------------------------------------
    # 深度剖面生成
    # ------------------------------------------------------------------

    def _get_target_depth(self, step: int) -> float:
        """根据 profile 类型返回当前步的目标深度。"""
        z_lo, z_hi = self._depth_range  # z_lo 更深(更负), z_hi 更浅

        if self._profile == 'constant':
            return self._target_depth_const

        elif self._profile == 'sinusoidal':
            phase = 2 * np.pi * step / self._period_steps
            return self._depth_center + self._amplitude * np.sin(phase)

        elif self._profile == 'step':
            idx = step // self._step_interval
            if idx < len(self._step_depths):
                return self._step_depths[idx]
            return self._step_depths[-1] if self._step_depths else self._target_depth_const

        return self._target_depth_const

    def _generate_step_depths(self) -> list:
        """为 step 模式生成一系列随机深度阶跃。"""
        z_lo, z_hi = self._depth_range
        max_steps = self._env_config.max_steps
        n_steps = max_steps // self._step_interval + 1
        return [
            float(self.np_random.uniform(z_lo, z_hi))
            for _ in range(n_steps)
        ]

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def _initialize_vehicle_state(self) -> np.ndarray:
        state = np.zeros(12)
        x = self.np_random.uniform(*self._spawn_x_range)
        y = self.np_random.uniform(-20.0, 20.0)
        state[0:3] = [x, y, self._target_depth]
        return state

    def _task_reset(self) -> Dict[str, Any]:
        self._generate_obstacles()

        z_lo, z_hi = self._depth_range
        self._depth_center = float(self.np_random.uniform(
            z_lo + self._amplitude, z_hi - self._amplitude
        ))

        if self._profile == 'constant':
            self._target_depth_const = float(self.np_random.uniform(z_lo, z_hi))
        elif self._profile == 'step':
            self._step_depths = self._generate_step_depths()

        self._target_depth = self._get_target_depth(0)
        self._prev_target_depth = self._target_depth
        self._consecutive_on_target = 0
        self._sonar_ranges = None
        if self.fls is not None:
            self.fls.reset()
        if self.dvl is not None:
            self.dvl.reset()
        self.reward_model.reset()

        return {
            'task_name': self.task_name,
            'profile': self._profile,
            'target_depth': self._target_depth,
            'depth_range': list(self._depth_range),
        }

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position, self.vehicle.attitude,
                self.terrain, self.obstacles, self.np_random,
            )

        self._prev_target_depth = self._target_depth
        self._target_depth = self._get_target_depth(self._step_count)

        current_z = self.vehicle.position[2]
        depth_error = abs(current_z - self._target_depth)

        if depth_error < 1.0:
            self._consecutive_on_target += 1
        else:
            self._consecutive_on_target = 0

        return depth_error, {
            'depth_error': depth_error,
            'target_depth': self._target_depth,
            'current_depth': float(current_z),
            'on_target_steps': self._consecutive_on_target,
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        pitch = float(self.vehicle.attitude[1]) if hasattr(self.vehicle, 'attitude') else 0.0

        current_vel_ned = np.zeros(3)
        if self.current is not None:
            current_vel_ned = self.current.get_velocity(self.vehicle.position)

        return {
            **base_state,
            **task_step_info,
            'pitch': pitch,
            'current_velocity_ned': current_vel_ned,
            'progress': progress,
        }

    # ------------------------------------------------------------------
    # 观测
    # ------------------------------------------------------------------

    def _get_observation(self) -> np.ndarray:
        obs_parts = []

        obs_parts.append(normalize_vehicle_state(self.vehicle))

        current_z = self.vehicle.position[2]
        depth_error = (current_z - self._target_depth) / self._max_depth_error
        depth_error_clipped = float(np.clip(depth_error, -1.0, 1.0))

        dt = self._env_config.step_size
        target_rate = (self._target_depth - self._prev_target_depth) / dt
        target_rate_norm = float(np.clip(target_rate / 2.0, -1.0, 1.0))

        obs_parts.append(np.array([depth_error_clipped, target_rate_norm], dtype=np.float32))

        if self.fls is not None:
            if self._sonar_ranges is not None:
                obs_parts.append(self.fls.ranges_to_distances_normalized(self._sonar_ranges))
            else:
                obs_parts.append(np.ones(self.fls.n_beams, dtype=np.float32))

        if self.dvl is not None:
            obs_parts.append(self.dvl.to_observation(self.vehicle, self.terrain))

        if self._env_config.observe_current:
            if self.current is not None:
                cv = self.current.get_velocity(self.vehicle.position)
            else:
                cv = np.zeros(3)
            obs_parts.append(normalize_current_velocity(cv))

        if self._env_config.energy_enabled:
            obs_parts.append(normalize_energy_state(self.energy_monitor))

        return np.concatenate(obs_parts).astype(np.float32)

    # ------------------------------------------------------------------
    # 奖励
    # ------------------------------------------------------------------

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        reward_components, detail_info = self.reward_model.compute(
            state_dict, action, energy_monitor=self.energy_monitor,
        )

        reward_weights = self._env_config.reward_weights or {}
        enabled_rewards = set(self._env_config.rewards or [])

        total_reward = 0.0
        reward_info = {}

        for name, value in reward_components.items():
            if name in ('collision', 'success'):
                weight = reward_weights.get(name, 1.0)
            elif name not in enabled_rewards:
                weight = 0.0
            else:
                weight = reward_weights.get(name, 1.0)

            weighted = value * weight
            total_reward += weighted
            reward_info[f'r_{name}'] = weighted
            reward_info[f'r_{name}_raw'] = value

        reward_info.update(detail_info)
        reward_info['total'] = total_reward
        return total_reward, reward_info

    # ------------------------------------------------------------------
    # 终止/截断
    # ------------------------------------------------------------------

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        if self._profile == 'constant':
            return self._consecutive_on_target >= self._hold_duration
        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        depth_error = state_dict.get('depth_error', 0.0)
        if depth_error > self._max_depth_error:
            return True
        return self._check_base_truncation(state_dict)

    def get_termination_info(self) -> Dict[str, Any]:
        if self._profile == 'constant' and self._consecutive_on_target >= self._hold_duration:
            reason = 'success'
        elif self._step_count >= self._env_config.max_steps:
            reason = 'max_steps'
        else:
            reason = 'truncated'

        return {
            'reason': reason,
            'profile': self._profile,
            'target_depth': self._target_depth,
            'final_depth': float(self.vehicle.position[2]),
            'final_depth_error': abs(float(self.vehicle.position[2]) - self._target_depth),
            'on_target_steps': self._consecutive_on_target,
            'steps': self._step_count,
        }
