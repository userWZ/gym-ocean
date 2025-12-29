"""
可视化配置模块。

包含可视化系统的通用配置和数据历史记录类。
"""

from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque
import numpy as np


@dataclass
class VisualizationConfig:
    """可视化配置。"""
    
    colors: Dict[str, str] = field(default_factory=lambda: {
        'path': '#16a34a',
        'trajectory': '#dc2626',
        'obstacle': '#7c3aed',
        'terrain': '#6b7280',
        'current': '#0891b2',
        'vehicle': '#f59e0b',
        'start': '#22c55e',
        'goal': '#ef4444',
        'water_surface': '#60a5fa',
        'target': '#FF6600',
        'dock': '#8B0000',
        'sensor_target': '#FFD700',
        'sensor_normal': '#00CED1',
    })
    figsize: Tuple[int, int] = (14, 10)
    history_length: int = 10000


class DataHistory:
    """
    Episode 数据历史容器。
    
    存储 episode 过程中的状态、动作、误差等数据，
    用于 rollout 后的分析和可视化。
    """
    
    def __init__(self, maxlen: int = 10000):
        self.maxlen = maxlen
        self._task_visualizer = None
        self.reset()
    
    def reset(self):
        """重置历史数据。"""
        self.time = deque(maxlen=self.maxlen)
        self.position = deque(maxlen=self.maxlen)
        self.velocity = deque(maxlen=self.maxlen)
        self.attitude = deque(maxlen=self.maxlen)
        self.action = deque(maxlen=self.maxlen)
        self.actuators = deque(maxlen=self.maxlen)
        self.errors = deque(maxlen=self.maxlen)
        self.cumulative_reward = deque(maxlen=self.maxlen)

        # 路径相关
        self.reference_path = None
        self.path_waypoints = None

        # 任务相关
        self.task_name = None
        self.task_data = deque(maxlen=self.maxlen)

        # 环境相关
        self.terrain = None
        self.obstacles = None
        self.bounds = None

    def set_task_visualizer(self, visualizer) -> None:
        """设置任务可视化器。"""
        self._task_visualizer = visualizer

    def update(self, env, action: np.ndarray) -> None:
        """
        使用当前状态更新历史记录。

        Args:
            env: 环境实例
            action: 当前动作
        """
        step_size = env.config.get('step_size', 0.1) if hasattr(env, 'config') else 0.1
        self.time.append(len(self.time) * step_size)

        # 记录任务类型
        task_name = getattr(env, 'task_name', '')
        if self.task_name is None:
            self.task_name = task_name

        # 记录路径信息
        if task_name not in ('hover', 'docking') and self.reference_path is None:
            if hasattr(env, 'path') and env.path is not None:
                self.reference_path = env.path
                if hasattr(env.path, 'waypoints'):
                    self.path_waypoints = np.asarray(env.path.waypoints).copy()

        # 记录环境信息（仅第一次）
        if self.terrain is None and hasattr(env, 'terrain'):
            self.terrain = env.terrain
        if self.obstacles is None and hasattr(env, 'obstacles'):
            # 深拷贝障碍物列表（因为障碍物可能移动）
            self.obstacles = list(env.obstacles) if env.obstacles else []
        if self.bounds is None and hasattr(env, 'bounds'):
            self.bounds = env.bounds

        # 记录车辆状态
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            self.position.append(env.vehicle.position.copy())
            self.velocity.append(env.vehicle.velocity.copy())
            self.attitude.append(env.vehicle.attitude.copy())

            if hasattr(env.vehicle, 'actuators'):
                act = env.vehicle.actuators
                if hasattr(act, 'n'):
                    self.actuators.append([act.n, act.delta_r, act.delta_s])
                elif hasattr(act, 'thrust'):
                    self.actuators.append([act.thrust, act.rudder_angle, act.elevator_angle])
                else:
                    self.actuators.append([0, 0, 0])
            else:
                self.actuators.append([0, 0, 0])
        else:
            self.position.append(np.zeros(3))
            self.velocity.append(np.zeros(3))
            self.attitude.append(np.zeros(3))
            self.actuators.append([0, 0, 0])

        # 记录动作
        self.action.append(action.copy() if action is not None else np.zeros(3))

        # 收集误差信息（通过任务可视化器）
        if self._task_visualizer is not None:
            errors = self._task_visualizer.get_error_data(env)
            task_specific_data = self._task_visualizer.collect_step_data(env, action)
        else:
            errors = self._get_default_errors(env)
            task_specific_data = {}

        self.errors.append(errors)
        self.task_data.append(task_specific_data)

        # 记录累积奖励（优先使用 _cumulative_reward，回退到 _episode_return）
        cum_reward = getattr(env, '_cumulative_reward', None)
        if cum_reward is None:
            cum_reward = getattr(env, '_episode_return', 0)
        self.cumulative_reward.append(cum_reward)

    def _get_default_errors(self, env) -> List[float]:
        """获取默认误差数据（无任务可视化器时）。"""
        task_name = getattr(env, 'task_name', '')

        if task_name == 'hover':
            target_pos = getattr(env, '_target_position', None)
            if target_pos is not None and hasattr(env, 'vehicle'):
                pos_error = np.linalg.norm(env.vehicle.position - target_pos)
                vel_mag = np.linalg.norm(env.vehicle.velocity)
                att_error = np.sqrt(env.vehicle.attitude[0]**2 + env.vehicle.attitude[1]**2)
                return [pos_error, vel_mag, att_error]
        elif hasattr(env, 'path_follower') and env.path_follower is not None:
            return [
                getattr(env.path_follower, 'cross_track_error', 0.0),
                getattr(env.path_follower, 'heading_error', 0.0),
                getattr(env.path_follower, 'pitch_error', 0.0),
            ]

        return [0.0, 0.0, 0.0]

    def to_arrays(self) -> Dict[str, Any]:
        """将历史数据转换为 numpy 数组。"""
        return {
            'time': np.array(self.time),
            'position': np.array(self.position),
            'velocity': np.array(self.velocity),
            'attitude': np.array(self.attitude),
            'action': np.array(self.action),
            'actuators': np.array(self.actuators),
            'errors': np.array(self.errors),
            'cumulative_reward': np.array(self.cumulative_reward),
            'task_name': self.task_name,
            'task_data': list(self.task_data),
            'reference_path': self.reference_path,
            'path_waypoints': self.path_waypoints,
            'terrain': self.terrain,
            'obstacles': self.obstacles,
            'bounds': self.bounds,
        }
    
    def __len__(self):
        return len(self.time)
