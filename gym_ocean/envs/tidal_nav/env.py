"""
目标点导航环境（潮流场）

任务目标：AUV 在潮流场中，从起点自主导航至目标点。

与 HoverEnv 的核心区别：
- 不要求悬停，到达即成功
- 能量效率奖励鼓励借洋流节省推力
- 起点和目标点随机生成（支持难度参数化）

观测空间 (~18 维)：
    [0:9]   vehicle_state              速度+姿态+角速度 (m/s, rad, rad/s)
    [9:11]  goal_dir_xy               目标水平方向单位向量
    [11]    goal_distance              目标距离 (m)
    [12:15] current_velocity           洋流速度 (NED m/s)

实现要点：
- 本任务不要求悬停；一旦距离小于 goal_threshold 即成功。
- Reward 会读取 current_velocity_ned 与 goal_direction 的投影，用来奖励“借流”
  或少用推力的路径选择。
- 起点/目标点采样时会避开边界和海底，避免 reset 生成不可行动的 episode。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from .rewards import TidalNavReward
from ..components.observation import ObsBounds


class TidalNavEnv(BaseAUVEnv):
    """
    目标点导航任务环境（潮流感知）。

    奖励组件（TidalNavReward.compute 返回）：
        - progress:          每步靠近目标的距离（密集信号）
        - energy_efficiency: 洋流在前进方向的助力分量
        - smoothness:        动作平滑
        - obstacle_avoidance: 避障（如启用声纳）
        - collision:         碰撞惩罚
        - success:           到达目标大额奖励

    配置文件：gym_ocean/config/tidal_nav/default.yaml
    """

    task_name = "tidal_nav"

    # 默认 YAML 配置路径（相对于 gym_ocean/config/）
    _default_config_yaml = "tidal_nav/default"

    def __init__(self, env_config=None, *args, **kwargs):
        # 如未提供 env_config，自动加载任务专属默认配置
        if env_config is None:
            try:
                from ...config import Config

                env_config = Config.from_yaml("tidal_nav/default")
            except Exception:
                pass  # 回退到 base_env 默认 Config()

        super().__init__(env_config=env_config, *args, **kwargs)

        # goal_threshold 是成功半径；max_goal_distance 同时作为采样和观测距离上界。
        self._goal_threshold = self.task_config.goal_threshold
        self._max_goal_distance = self.task_config.max_goal_distance
        self._spawn_distance_range = tuple(self.task_config.spawn_distance_range)

        self._init_fls()
        self._init_dvl()

        reward_configs = self.env_config.reward_configs
        # TidalNavReward 需要 goal_direction、goal_distance、current_velocity_ned
        # 以及 vehicle_velocity_ned，这些都由 _update_task() 汇总进 state_dict。
        self.reward_model = TidalNavReward(
            progress_cfg=reward_configs.get("progress", {}),
            energy_cfg=reward_configs.get("energy_efficiency", {}),
            obstacle_cfg=reward_configs.get("obstacle_avoidance", {}),
            goal_threshold=self._goal_threshold,
            max_distance=self._max_goal_distance,
        )

        inf = float(np.inf)
        task_bounds = ObsBounds(
            # 任务观测：水平 goal 相对位置(2, m) + goal distance(1, m, ≥0)。
            # 均为 raw 物理量；当前速度作为通用 current 组件暴露，不在这里重复。
            low=np.array([-inf, -inf, 0.0], dtype=np.float32),
            high=np.array([inf, inf, inf], dtype=np.float32),
        )
        self.observation_space = self._build_obs_space(task_bounds)

        # 内部任务状态
        self._goal_position: Optional[np.ndarray] = None
        self._start_position: Optional[np.ndarray] = None
        self._reached_goal: bool = False

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def _initialize_vehicle_state(self) -> np.ndarray:
        """从随机起点出发，面向目标方向初始化。"""
        state = np.zeros(12)
        if self._start_position is not None:
            state[0:3] = self._start_position.copy()
        else:
            state[0:3] = np.array([0.0, 0.0, -20.0])

        # 初始朝向目标（yaw）
        if self._goal_position is not None and self._start_position is not None:
            delta = self._goal_position - self._start_position
            if np.linalg.norm(delta[:2]) > 1e-3:
                # 起步朝向目标能降低随机探索难度；策略仍需根据海流和深度修正路径。
                state[5] = float(np.arctan2(delta[1], delta[0]))  # 目标方位角
        return state

    # ------------------------------------------------------------------
    # Episode Reset
    # ------------------------------------------------------------------

    def _task_reset(self) -> Dict[str, Any]:
        """随机生成起点和目标点，确保合法（不穿地形、在边界内）。"""
        # 生成合法的起点 & 目标点
        self._start_position, self._goal_position = self._sample_start_goal()
        self._reached_goal = False
        self._sonar_ranges = None
        if self.fls is not None:
            self.fls.reset()
        if self.dvl is not None:
            self.dvl.reset()
        self.reward_model.reset()

        return {
            "task_name": self.task_name,
            "start_position": self._start_position.tolist(),
            "goal_position": self._goal_position.tolist(),
            "goal_threshold": self._goal_threshold,
            "spawn_distance": float(np.linalg.norm(self._goal_position - self._start_position)),
        }

    def _sample_start_goal(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        随机生成起点和目标点。

        策略：
        - 起点在区域中心附近随机
        - 目标点在起点指定距离范围内随机
        - 两点都满足地形约束和边界约束
        """
        if self.bounds is not None:
            x_min, x_max = self.bounds.x_bounds
            y_min, y_max = self.bounds.y_bounds
            z_min, z_max = self.bounds.operational_z_range
        else:
            x_min, x_max = -200.0, 200.0
            y_min, y_max = -200.0, 200.0
            z_min, z_max = -60.0, -5.0

        margin = 30.0  # 边界护栏

        def _sample_valid_pos(hint_x=None, hint_y=None, radius=None) -> np.ndarray:
            """在约束内采样一个合法位置，地形穿透时自动重试。"""
            for _ in range(50):
                if hint_x is not None and radius is not None:
                    # 目标点围绕起点按 spawn_distance_range 采样，保证任务难度
                    # 与配置显式绑定。
                    dist = self.np_random.uniform(radius[0], radius[1])
                    angle = self.np_random.uniform(0, 2 * np.pi)
                    x = hint_x + dist * np.cos(angle)
                    y = hint_y + dist * np.sin(angle)
                else:
                    x = self.np_random.uniform(x_min + margin, x_max - margin)
                    y = self.np_random.uniform(y_min + margin, y_max - margin)

                x = np.clip(x, x_min + margin, x_max - margin)
                y = np.clip(y, y_min + margin, y_max - margin)

                z = self.np_random.uniform(z_min * 0.3, z_max * 0.8)
                if self.terrain is not None:
                    seafloor_z = self.terrain.get_seafloor_z(x, y)
                    if z < seafloor_z + 5.0:
                        # 给海底至少 5m 安全间隙，避免 reset 后立即触底。
                        z = seafloor_z + 5.0
                    if z > z_max:
                        continue
                z = np.clip(z, z_min, z_max)

                if x_min + margin <= x <= x_max - margin and y_min + margin <= y <= y_max - margin:
                    return np.array([x, y, z])

            return np.array(
                [
                    # 兜底返回一个边界内位置，避免极端地形下 reset 直接失败。
                    np.clip(hint_x if hint_x else 0, x_min + margin, x_max - margin),
                    np.clip(hint_y if hint_y else 0, y_min + margin, y_max - margin),
                    (z_min + z_max) / 2,
                ]
            )

        start = _sample_valid_pos()
        goal = _sample_valid_pos(
            hint_x=start[0],
            hint_y=start[1],
            radius=self._spawn_distance_range,
        )
        return start, goal

    # ------------------------------------------------------------------
    # Step 逻辑
    # ------------------------------------------------------------------

    def _update_task(self, base_state: Dict[str, Any]) -> Dict[str, Any]:
        """计算到目标的距离、方向与洋流，返回任务状态。"""
        pos = self.vehicle.position

        # 目标距离与方向（NED 单位向量）
        if self._goal_position is not None:
            delta = self._goal_position - pos
            goal_distance = float(np.linalg.norm(delta))
            goal_dir = delta / goal_distance if goal_distance > 1e-6 else np.zeros(3)
        else:
            goal_distance = self._max_goal_distance
            goal_dir = np.zeros(3)

        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )

        reached = goal_distance <= self._goal_threshold
        if reached:
            # _reached_goal 是回合内锁存状态，避免到达瞬间之后因数值积分离开阈值
            # 而丢失成功事件。
            self._reached_goal = True

        # 当前 NED 洋流速度（用于 energy_efficiency 计算）
        current_vel_ned = np.zeros(3)
        if self.current is not None:
            current_vel_ned = self.current.get_velocity(pos)

        return {
            # 本任务以到目标距离作为 progress 标量
            "progress": goal_distance,
            "goal_distance": goal_distance,
            # goal_direction 是 3D 单位向量，reward 可用它与当前/车辆速度做投影。
            "goal_direction": goal_dir,
            "reached_goal": reached,
            "current_velocity_ned": current_vel_ned,
            "vehicle_velocity_ned": self.vehicle.velocity[:3],
        }

    # ------------------------------------------------------------------
    # 观测
    # ------------------------------------------------------------------

    def _build_task_observation(self) -> list:
        """构造水平目标相对位置和目标距离观测。

        约定（2026-06）：环境只输出 raw 物理量。用水平相对位置 ``delta_xy``
        （米）替代原单位方向向量；策略只看水平分量，深度调节通过 vehicle_state
        和地形/安全约束间接学习。
        """
        pos = self.vehicle.position
        if self._goal_position is not None:
            delta = self._goal_position - pos
            dist = float(np.linalg.norm(delta))
            delta_xy = delta[:2].astype(np.float32)
        else:
            delta_xy = np.zeros(2, dtype=np.float32)
            dist = float(self._max_goal_distance)

        return [np.array([delta_xy[0], delta_xy[1], dist], dtype=np.float32)]

    # ------------------------------------------------------------------
    # 奖励
    # ------------------------------------------------------------------

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        """加权汇总各奖励组件。"""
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
                # 终局事件不受 rewards 开关过滤，避免配置漏写导致安全/成功信号消失。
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
        """到达目标即成功终止。"""
        if state_dict.get("reached_goal", False):
            goal_dist = (
                float(np.linalg.norm(self.vehicle.position - self._goal_position))
                if self._goal_position is not None
                else 0.0
            )
            self.termination_tracker.set_success(
                final_goal_distance=goal_dist,
            )
            return True
        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """超步、碰撞、姿态异常则截断。"""
        return self._check_base_truncation(state_dict)
