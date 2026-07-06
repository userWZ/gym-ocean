"""
航点导航环境

任务目标：AUV 自主依次到达随机生成的 N 个 3D 航点。

与 PathFollowingEnv 的核心区别：
- 不走 QPMI 平滑路径，直接点到点导航
- 观测仅包含当前目标航点方向/距离 + 进度，不含路径误差
- 更适合作为纯导航能力的 benchmark

观测空间 (~17-20 维)：
    [0:9]   vehicle_state              速度+姿态+角速度 (m/s, rad, rad/s)
    [9:12]  wp_direction               当前航点 3D 单位方向向量
    [12]    wp_distance                当前航点距离 (m)
    [13:14] waypoint_progress          (当前索引/总数, 剩余/总数)
    [...]   current_velocity           洋流速度 (m/s, 如启用)
    [...]   energy_state               能量状态 (W, J, ratio, 如启用)

实现约定：
- waypoints[0] 是出生点/链条起点，第一步真正追踪的是 waypoints[1]。
- wp_distance 表示“到达判定前”的当前目标距离，wp_direction 表示“索引推进后”
  下一目标方向；这样刚越过一个航点时，奖励能看到刚到达，策略观测能立即指向下一点。
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from .rewards import WaypointNavReward
from ..components.observation import ObsBounds
from ..components.generation import generate_chain_waypoints


class WaypointNavEnv(BaseAUVEnv):
    """
    航点导航任务环境。

    AUV 依次到达 N 个随机生成的 3D 航点，全部到达即成功。

    配置文件：gym_ocean/config/waypoint_nav/default.yaml
    """

    task_name = "waypoint_nav"
    _default_config_yaml = "waypoint_nav/default"

    def __init__(self, env_config=None, *args, **kwargs):
        if env_config is None:
            try:
                from ...config import Config

                env_config = Config.from_yaml("waypoint_nav/default")
            except Exception:
                pass

        super().__init__(env_config=env_config, *args, **kwargs)

        # 航点任务不维护连续路径，只维护离散目标链。因此 max_leg_distance
        # 既是采样约束，也是 observation_space 里 wp_distance 的物理上界。
        self._n_waypoints = self.task_config.n_waypoints
        self._wp_threshold = self.task_config.waypoint_threshold
        self._max_leg_distance = self.task_config.max_leg_distance
        self._leg_distance_range = tuple(self.task_config.leg_distance_range)
        self._depth_range = tuple(self.task_config.depth_range)

        self._init_fls()
        self._init_dvl()

        reward_configs = self.env_config.reward_configs
        # progress/proximity/waypoint_bonus 分开，便于诊断策略是“不靠近”
        # 还是“靠近但不会稳定穿过阈值”。
        self.reward_model = WaypointNavReward(
            progress_cfg=reward_configs.get("progress", {}),
            time_cfg=reward_configs.get("time", {}),
            waypoint_cfg=reward_configs.get("waypoint_bonus", {}),
            proximity_cfg=reward_configs.get("proximity", {}),
            control_effort_cfg=reward_configs.get("control_effort", {}),
            attitude_guard_cfg=reward_configs.get("attitude_guard", {}),
            n_waypoints=self._n_waypoints,
            waypoint_threshold=self._wp_threshold,
            max_leg_distance=self._max_leg_distance,
            max_roll=self.max_roll,
            max_pitch=self.max_pitch,
        )

        inf = float(np.inf)
        task_bounds = ObsBounds(
            # 任务观测顺序：wp_relative_position(3, m) + wp_distance(1, m, ≥0)
            # + progress 计数 reached/remaining(2, ≥0)。均为 raw 物理量。
            low=np.array([-inf, -inf, -inf, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([inf, inf, inf, inf, inf, inf], dtype=np.float32),
        )
        self.observation_space = self._build_obs_space(task_bounds)

        self.waypoints: List[np.ndarray] = []
        self._current_wp_idx: int = 0
        self._all_reached: bool = False

    def _on_reset_complete(self) -> None:
        # 首帧 FLS 依赖车辆出生点和障碍物，需在 BaseAUVEnv reset 后半段补扫。
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def _initialize_vehicle_state(self) -> np.ndarray:
        """从第一个航点附近出发，朝向第二个航点。"""
        state = np.zeros(12)
        if self.waypoints:
            # waypoints[0] 作为出生点，避免第一步目标距离为 0 导致 reward
            # 在 reset 后立即触发到达。
            state[0:3] = self.waypoints[0].copy()
            if len(self.waypoints) > 1:
                delta = self.waypoints[1] - self.waypoints[0]
                if np.linalg.norm(delta[:2]) > 1e-3:
                    state[5] = float(np.arctan2(delta[1], delta[0]))
        else:
            state[0:3] = np.array([0.0, 0.0, -20.0])
        return state

    # ------------------------------------------------------------------
    # Episode Reset
    # ------------------------------------------------------------------

    def _task_reset(self) -> Dict[str, Any]:
        """生成本回合离散航点链，并重置索引状态。"""
        x_bounds = (-200.0, 200.0)
        y_bounds = (-200.0, 200.0)
        if self.bounds is not None:
            x_bounds = self.bounds.x_bounds
            y_bounds = self.bounds.y_bounds

        self.waypoints = generate_chain_waypoints(
            self.np_random,
            n_waypoints=self._n_waypoints,
            leg_distance_range=self._leg_distance_range,
            depth_range=self._depth_range,
            x_bounds=x_bounds,
            y_bounds=y_bounds,
            terrain=self.terrain,
        )
        self._current_wp_idx = 1
        # _all_reached 只在最后一个航点通过后置 True；它是 terminated 的唯一
        # 成功来源。
        self._all_reached = False
        self._sonar_ranges = None
        if self.fls is not None:
            self.fls.reset()
        if self.dvl is not None:
            self.dvl.reset()
        self.reward_model.reset()

        return {
            "task_name": self.task_name,
            "n_waypoints": len(self.waypoints),
            "waypoints": [wp.tolist() for wp in self.waypoints],
            "waypoint_threshold": self._wp_threshold,
        }

    # ------------------------------------------------------------------
    # Step 逻辑
    # ------------------------------------------------------------------

    def _update_task(self, base_state: Dict[str, Any]) -> Dict[str, Any]:
        """检查是否到达当前目标航点，到达则推进索引，返回任务状态。"""
        if self._all_reached or self._current_wp_idx >= len(self.waypoints):
            # 已完成时保持零方向/零距离，避免观测出现上一目标残留。
            return {
                "progress": 0.0,
                "wp_distance": 0.0,
                "wp_just_reached": False,
                "all_reached": True,
                "current_wp_idx": self._current_wp_idx,
                "wp_direction": np.zeros(3),
            }

        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )

        target = self.waypoints[self._current_wp_idx]
        # wp_distance 指向到达前的当前目标
        wp_distance = float(np.linalg.norm(self.vehicle.position - target))

        wp_just_reached = wp_distance <= self._wp_threshold
        if wp_just_reached:
            # 推进索引发生在返回 state 前；reward 可通过 wp_just_reached 发奖金，
            # observation 则会指向推进后的新目标。
            self._current_wp_idx += 1
            if self._current_wp_idx >= len(self.waypoints):
                self._all_reached = True

        # wp_direction 指向推进后的当前目标（与到达判定后的索引一致）
        if not self._all_reached and self._current_wp_idx < len(self.waypoints):
            delta = self.waypoints[self._current_wp_idx] - self.vehicle.position
            dist = float(np.linalg.norm(delta))
            wp_dir = delta / dist if dist > 1e-6 else np.zeros(3)
        else:
            wp_dir = np.zeros(3)

        return {
            # 本任务以到当前航点距离作为 progress 标量
            "progress": wp_distance,
            "wp_distance": wp_distance,
            "wp_just_reached": wp_just_reached,
            "all_reached": self._all_reached,
            "current_wp_idx": self._current_wp_idx,
            "wp_direction": wp_dir,
        }

    # ------------------------------------------------------------------
    # 观测
    # ------------------------------------------------------------------

    def _get_obstacle_generation_context(self) -> Dict[str, Any]:
        # 障碍物生成器可用完整航点链避开关键航段或沿航段布障。
        return {
            "reference_points": np.asarray(self.waypoints) if self.waypoints else None,
        }

    def _build_task_observation(self) -> list:
        """构造当前航点相对位置、距离和离散进度观测。

        约定（2026-06）：环境只输出 raw 物理量，归一化交给训练侧。
        - 相对位置 ``delta``（米）替代原单位方向向量；
        - 进度用原始计数 ``reached`` / ``remaining`` 替代 ``idx/n`` 比例。
        """
        pos = self.vehicle.position
        if not self._all_reached and self._current_wp_idx < len(self.waypoints):
            target = self.waypoints[self._current_wp_idx]
            delta = (target - pos).astype(np.float32)
            dist = float(np.linalg.norm(delta))
        else:
            delta = np.zeros(3, dtype=np.float32)
            dist = 0.0

        n = len(self.waypoints)
        reached = float(min(self._current_wp_idx, n))
        remaining = float(max(n - self._current_wp_idx, 0))
        return [
            np.array([delta[0], delta[1], delta[2], dist], dtype=np.float32),
            np.array([reached, remaining], dtype=np.float32),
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
                # collision/success 是安全和终局事件，即使不在 rewards 列表里也保留。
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
        if self._all_reached:
            self.termination_tracker.set_success(
                waypoints_reached=len(self.waypoints),
                total_waypoints=len(self.waypoints),
                current_wp_distance=0.0,
            )
            return True
        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        return self._check_base_truncation(state_dict)
