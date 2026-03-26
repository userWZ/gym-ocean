"""
目标点导航环境（潮流场）

任务目标：AUV 在潮流场中，从起点自主导航至目标点。

与 HoverEnv 的核心区别：
- 不要求悬停，到达即成功
- 能量效率奖励鼓励借洋流节省推力
- 起点和目标点随机生成（支持课程学习）

观测空间 (~18 维)：
    [0:9]   normalize_vehicle_state    速度+姿态+角速度
    [9:11]  goal_dir_xy               归一化目标方向（NED x,y）
    [11]    goal_dist_norm            归一化目标距离
    [12:15] current_velocity_norm     洋流速度
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import gymnasium as gym

from ..base_env import BaseAUVEnv
from .rewards import TidalNavReward
from ..components.observation import (
    normalize_vehicle_state,
    normalize_current_velocity,
    normalize_energy_state,
    ForwardLookingSonar,
    FLSConfig,
    DVL,
    DVLConfig,
)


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

    task_name = 'tidal_nav'

    # 默认 YAML 配置路径（相对于 gym_ocean/config/）
    _default_config_yaml = 'tidal_nav/default'

    def __init__(self, env_config=None, *args, **kwargs):
        # 如未提供 env_config，自动加载任务专属默认配置
        if env_config is None:
            try:
                from ...config import Config
                env_config = Config.from_yaml('tidal_nav/default')
            except Exception:
                pass  # 回退到 base_env 默认 Config()

        super().__init__(env_config=env_config, *args, **kwargs)

        cfg = self._env_config

        # 任务参数（从 TidalNavTaskConfig 获取）
        self._goal_threshold = self._task_config.goal_threshold
        self._max_goal_distance = self._task_config.max_goal_distance
        self._spawn_distance_range = tuple(self._task_config.spawn_distance_range)

        # FLS 声纳（可通过 task_config.enable_fls 控制）
        self._enable_fls = getattr(self._task_config, 'enable_fls', False)
        if self._enable_fls:
            self.fls = ForwardLookingSonar(FLSConfig.obstacle_avoidance())
        else:
            self.fls = None
        self._sonar_ranges: Optional[np.ndarray] = None

        # DVL（可选）
        self._enable_dvl = getattr(self._task_config, 'enable_dvl', False)
        if self._enable_dvl:
            dvl_raw = getattr(self._task_config, 'dvl', None) or {}
            self.dvl = DVL(DVLConfig.from_dict(dvl_raw))
        else:
            self.dvl = None

        # 奖励模型
        reward_configs = cfg.reward_configs
        self.reward_model = TidalNavReward(
            progress_cfg=reward_configs.get('progress', {}),
            energy_cfg=reward_configs.get('energy_efficiency', {}),
            obstacle_cfg=reward_configs.get('obstacle_avoidance', {}),
            goal_threshold=self._goal_threshold,
            max_distance=self._max_goal_distance,
        )

        # 观测空间
        # 9 (vehicle) + 3 (goal dir+dist) + 3 (current) [+ 3 energy]
        obs_dim = 9 + 3
        if cfg.observe_current:
            obs_dim += 3
        if self.fls is not None:
            obs_dim += self.fls.n_beams
        if self.dvl is not None:
            obs_dim += self.dvl.observation_size
        if cfg.energy_enabled:
            obs_dim += 3

        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(obs_dim,),
            dtype=np.float32,
        )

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
                state[5] = float(np.arctan2(delta[1], delta[0]))  # 目标方位角
        return state

    # ------------------------------------------------------------------
    # Episode Reset
    # ------------------------------------------------------------------

    def _task_reset(self) -> Dict[str, Any]:
        """随机生成起点和目标点，确保合法（不穿地形、在边界内）。"""
        self._generate_obstacles()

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
            'task_name': self.task_name,
            'start_position': self._start_position.tolist(),
            'goal_position': self._goal_position.tolist(),
            'goal_threshold': self._goal_threshold,
            'spawn_distance': float(np.linalg.norm(
                self._goal_position - self._start_position
            )),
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
                        z = seafloor_z + 5.0
                    if z > z_max:
                        continue
                z = np.clip(z, z_min, z_max)

                if x_min + margin <= x <= x_max - margin and y_min + margin <= y <= y_max - margin:
                    return np.array([x, y, z])

            return np.array([
                np.clip(hint_x if hint_x else 0, x_min + margin, x_max - margin),
                np.clip(hint_y if hint_y else 0, y_min + margin, y_max - margin),
                (z_min + z_max) / 2,
            ])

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

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """计算到目标的距离，判断是否到达。"""
        if self._goal_position is not None:
            goal_distance = float(np.linalg.norm(
                self.vehicle.position - self._goal_position
            ))
        else:
            goal_distance = self._max_goal_distance

        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position, self.vehicle.attitude,
                self.terrain, self.obstacles, self.np_random,
            )

        reached = goal_distance <= self._goal_threshold
        if reached:
            self._reached_goal = True

        return goal_distance, {
            'goal_distance': goal_distance,
            'reached_goal': reached,
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """聚合任务状态，供奖励和终止判定使用。"""
        pos = self.vehicle.position

        # 目标方向（NED 单位向量）
        if self._goal_position is not None:
            delta = self._goal_position - pos
            dist = float(np.linalg.norm(delta))
            goal_dir = delta / dist if dist > 1e-6 else np.zeros(3)
        else:
            delta = np.zeros(3)
            dist = self._max_goal_distance
            goal_dir = np.zeros(3)

        # 当前 NED 洋流速度（用于 energy_efficiency 计算）
        current_vel_ned = np.zeros(3)
        if self.current is not None:
            current_vel_ned = self.current.get_velocity(pos)

        # 载具 NED 速度（Vehicle.velocity 接口约定返回 world frame）
        vehicle_vel_ned = np.zeros(3)
        if hasattr(self.vehicle, 'velocity'):
            vehicle_vel_ned = np.array(self.vehicle.velocity[:3], dtype=float)

        return {
            **base_state,
            'goal_distance': task_step_info.get('goal_distance', dist),
            'goal_direction': goal_dir,
            'reached_goal': task_step_info.get('reached_goal', False),
            'current_velocity_ned': current_vel_ned,
            'vehicle_velocity_ned': vehicle_vel_ned,
            'progress': progress,
        }

    # ------------------------------------------------------------------
    # 观测
    # ------------------------------------------------------------------

    def _get_observation(self) -> np.ndarray:
        """
        构建观测向量。

        格式：
            [0:9]   vehicle state (速度+姿态+角速度)
            [9:11]  goal direction xy (NED, 归一化)
            [11]    goal distance (归一化)
            [12:15] current velocity (如启用)
            [...]   energy state (如启用)
        """
        obs_parts = []

        # 1. 载具状态（9维）
        obs_parts.append(normalize_vehicle_state(self.vehicle))

        # 2. 目标方向和距离（3维）
        pos = self.vehicle.position
        if self._goal_position is not None:
            delta = self._goal_position - pos
            dist = float(np.linalg.norm(delta))
            if dist > 1e-6:
                dir_xy = delta[:2] / max(dist, 1e-6)  # 归一化 x,y 方向
            else:
                dir_xy = np.zeros(2)
            dist_norm = np.clip(dist / self._max_goal_distance, 0.0, 1.0)
        else:
            dir_xy = np.zeros(2)
            dist_norm = 1.0

        obs_parts.append(np.array([dir_xy[0], dir_xy[1], dist_norm], dtype=np.float32))

        # 3. FLS 声纳距离
        if self.fls is not None:
            if self._sonar_ranges is not None:
                obs_parts.append(self.fls.ranges_to_distances_normalized(self._sonar_ranges))
            else:
                obs_parts.append(np.ones(self.fls.n_beams, dtype=np.float32))

        # 3.5 DVL 速度（+ 可选 altitude）
        if self.dvl is not None:
            obs_parts.append(self.dvl.to_observation(self.vehicle, self.terrain))

        # 4. 洋流速度（3维）
        if self._env_config.observe_current:
            if self.current is not None:
                current_velocity = self.current.get_velocity(pos)
            else:
                current_velocity = np.zeros(3)
            obs_parts.append(normalize_current_velocity(current_velocity))

        # 5. 能量状态（3维，如启用）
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
        """加权汇总各奖励组件。"""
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
        """到达目标即成功终止。"""
        return bool(state_dict.get('reached_goal', False))

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """超步、碰撞、姿态异常则截断。"""
        return self._check_base_truncation(state_dict)

    def get_termination_info(self) -> Dict[str, Any]:
        """回合结束时的终止信息（供 base_env.step 调用）。"""
        if self._reached_goal:
            reason = 'success'
        elif self._step_count >= self._env_config.max_steps:
            reason = 'max_steps'
        else:
            reason = 'truncated'

        goal_dist = float('inf')
        if self._goal_position is not None:
            goal_dist = float(np.linalg.norm(
                self.vehicle.position - self._goal_position
            ))

        return {
            'reason': reason,
            'reached_goal': self._reached_goal,
            'final_goal_distance': goal_dist,
            'steps': self._step_count,
        }
