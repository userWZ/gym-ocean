"""
深度跟踪环境

任务目标：AUV 跟踪时变深度剖面（或保持恒定深度），
聚焦垂直通道控制能力。

支持三种深度剖面：
- constant:    保持固定深度
- sinusoidal:  锯齿形/正弦周期升降（Yo-Yo 采样）
- step:        阶跃深度变化（考验响应速度）

观测空间 (~12-18 维)：
    [0:9]   vehicle_state              速度+姿态+角速度 (m/s, rad, rad/s)
    [9]     depth_error                深度误差 (m)
    [10]    target_depth_rate          目标深度变化速率 (m/step)
    [11:14] current_velocity           洋流速度 (NED m/s, 如启用)
    [14:17] energy_state               能量状态 (W, J, ratio, 如启用)
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from ..base_env import BaseAUVEnv
from ..components import TerminationReason
from .rewards import DepthTrackingReward
from ..components.observation import ObsBounds


class DepthTrackingEnv(BaseAUVEnv):
    """
    深度跟踪任务环境。

    配置文件：gym_ocean/config/depth_tracking/default.yaml
    """

    task_name = "depth_tracking"
    _default_config_yaml = "depth_tracking/default"

    def __init__(self, env_config=None, *args, **kwargs):
        if env_config is None:
            try:
                from ...config import Config

                env_config = Config.from_yaml("depth_tracking/default")
            except Exception:
                pass

        super().__init__(env_config=env_config, *args, **kwargs)

        self._profile = self.task_config.profile
        self._target_depth_const = self.task_config.target_depth
        self._depth_range = tuple(self.task_config.depth_range)
        self._amplitude = self.task_config.amplitude
        self._period_steps = self.task_config.period_steps
        self._step_interval = self.task_config.step_interval
        self._max_depth_error = self.task_config.max_depth_error
        self._hold_duration = self.task_config.hold_duration
        self._spawn_x_range = tuple(self.task_config.spawn_x_range)

        self._init_fls()
        self._init_dvl()

        reward_configs = self.env_config.reward_configs
        self.reward_model = DepthTrackingReward(
            depth_cfg=reward_configs.get("depth_tracking", {}),
            pitch_cfg=reward_configs.get("pitch_stability", {}),
            max_depth_error=self._max_depth_error,
        )

        depth_error_bound = self._depth_error_obs_bound()
        target_rate_bound = self._target_rate_obs_bound()
        task_bounds = ObsBounds(
            low=np.array([-depth_error_bound, -target_rate_bound], dtype=np.float32),
            high=np.array([depth_error_bound, target_rate_bound], dtype=np.float32),
        )
        self.observation_space = self._build_obs_space(task_bounds)

        # 任务状态
        self._target_depth: float = self._target_depth_const
        self._prev_target_depth: float = self._target_depth_const
        self._consecutive_on_target: int = 0
        self._depth_center: float = self._target_depth_const
        self._step_depths: list = []

    def _depth_error_obs_bound(self) -> float:
        """返回覆盖终止前合法观测的深度误差上界。"""
        target_extent = max(abs(float(depth)) for depth in self._depth_range)
        terrain_cfg = getattr(getattr(self.env_config, "env", None), "terrain", None)
        base_depth = getattr(terrain_cfg, "base_depth", None)

        if base_depth is None:
            return float(max(self._max_depth_error, target_extent * 2.0))

        # 终止在 step 末尾判定，观测需要覆盖表层与海底附近的过渡状态。
        return float(max(self._max_depth_error, target_extent + abs(float(base_depth))))

    def _target_rate_obs_bound(self) -> float:
        """返回目标深度变化率的保守上界。"""
        dt = float(self.env_config.step_size)
        z_lo, z_hi = self._depth_range

        sinusoidal_rate = 0.0
        if self._period_steps > 0:
            sinusoidal_rate = abs(self._amplitude) * (2.0 * np.pi / self._period_steps) / dt

        step_rate = abs(z_hi - z_lo) / dt
        return float(max(1e-6, sinusoidal_rate, step_rate))

    # ------------------------------------------------------------------
    # 深度剖面生成
    # ------------------------------------------------------------------

    def _get_target_depth(self, step: int) -> float:
        """根据 profile 类型返回当前步的目标深度。"""
        z_lo, z_hi = self._depth_range  # z_lo 更深(更负), z_hi 更浅

        if self._profile == "constant":
            return self._target_depth_const

        elif self._profile == "sinusoidal":
            phase = 2 * np.pi * step / self._period_steps
            return self._depth_center + self._amplitude * np.sin(phase)

        elif self._profile == "step":
            idx = step // self._step_interval
            if idx < len(self._step_depths):
                return self._step_depths[idx]
            return self._step_depths[-1] if self._step_depths else self._target_depth_const

        return self._target_depth_const

    def _generate_step_depths(self) -> list:
        """为 step 模式生成一系列随机深度阶跃。"""
        z_lo, z_hi = self._depth_range
        max_steps = self.env_config.max_steps
        n_steps = max_steps // self._step_interval + 1
        return [float(self.np_random.uniform(z_lo, z_hi)) for _ in range(n_steps)]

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
        z_lo, z_hi = self._depth_range
        self._depth_center = float(
            self.np_random.uniform(z_lo + self._amplitude, z_hi - self._amplitude)
        )

        if self._profile == "constant":
            self._target_depth_const = float(self.np_random.uniform(z_lo, z_hi))
        elif self._profile == "step":
            self._step_depths = self._generate_step_depths()

        self._target_depth = self._get_target_depth(0)
        self._prev_target_depth = self._target_depth
        self._consecutive_on_target = 0
        self._sonar_ranges = None
        if self.fls is not None:
            self.fls.reset()
        if self.dvl is not None:
            self.dvl.reset(seed=self._get_component_seed("dvl"))
        self.reward_model.reset()

        return {
            "task_name": self.task_name,
            "profile": self._profile,
            "target_depth": self._target_depth,
            "depth_range": list(self._depth_range),
        }

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )

        self._prev_target_depth = self._target_depth
        self._target_depth = self._get_target_depth(self.step_count)

        current_z = self.vehicle.position[2]
        depth_error = abs(current_z - self._target_depth)

        if depth_error < 1.0:
            self._consecutive_on_target += 1
        else:
            self._consecutive_on_target = 0

        return depth_error, {
            "depth_error": depth_error,
            "target_depth": self._target_depth,
            "current_depth": float(current_z),
            "on_target_steps": self._consecutive_on_target,
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            **base_state,
            **task_step_info,
            "pitch": float(self.vehicle.attitude[1]),
            "progress": progress,
        }

    # ------------------------------------------------------------------
    # 观测
    # ------------------------------------------------------------------

    def _build_task_observation(self) -> list:
        raw_depth_error = self.vehicle.position[2] - self._target_depth
        dt = self.env_config.step_size
        target_rate = (self._target_depth - self._prev_target_depth) / dt
        return [
            np.array(
                [
                    float(raw_depth_error),
                    float(target_rate),
                ],
                dtype=np.float32,
            )
        ]

    # ------------------------------------------------------------------
    # 奖励
    # ------------------------------------------------------------------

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

        reward_weights = self.env_config.reward_weights or {}
        enabled_rewards = set(self.env_config.rewards or [])

        total_reward = 0.0
        reward_info = {}

        for name, value in reward_components.items():
            if name in ("collision", "success"):
                weight = reward_weights.get(name, 1.0)
            elif name not in enabled_rewards:
                weight = 0.0
            else:
                weight = reward_weights.get(name, 1.0)

            weighted = value * weight
            total_reward += weighted
            reward_info[f"r_{name}"] = weighted
            reward_info[f"r_{name}_raw"] = value

        reward_info.update(detail_info)
        reward_info["total"] = total_reward
        return total_reward, reward_info

    # ------------------------------------------------------------------
    # 终止/截断
    # ------------------------------------------------------------------

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        # 之前的实现把 success 判定限定为 profile == "constant"，但 default 配置使用
        # sinusoidal，导致 sinusoidal / step 下永远不可能 success。_consecutive_on_target
        # 的累加（depth_error<1m 时 +1）对所有 profile 都生效，因此用统一阈值即可：
        # 持续 hold_duration 步保持深度跟随误差 < 1m 即视为成功。
        if self._consecutive_on_target >= self._hold_duration:
            self.termination_tracker.set_success(
                profile=self._profile,
                target_depth=self._target_depth,
                final_depth=float(self.vehicle.position[2]),
                on_target_steps=self._consecutive_on_target,
            )
            return True
        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        depth_error = state_dict.get("depth_error", 0.0)
        if depth_error > self._max_depth_error:
            self.termination_tracker.set_truncated(
                TerminationReason.ALTITUDE_EXCEEDED,
                depth_error=depth_error,
                max_depth_error=self._max_depth_error,
                target_depth=self._target_depth,
            )
            return True
        return self._check_base_truncation(state_dict)
