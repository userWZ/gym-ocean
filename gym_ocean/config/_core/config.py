"""
统一的环境配置系统。

示例:
    config = Config.from_yaml('path_following/default')
    config = Config(task='hover', max_steps=2000,
                    env=EnvironsConfig.create(current='moderate'))
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from .environs_config import EnvironsConfig
from .task_config import resolve_task_config, BaseTaskConfig

@dataclass
class SonarConfig:
    """声纳传感器配置。"""
    horizontal_beams: int = 15
    vertical_beams: int = 15
    horizontal_span: float = 140.0
    vertical_span: float = 140.0
    max_range: float = 25.0
    frequency: float = 1.0
    mode: str = 'raw'
    downsample: bool = False
    downsampled_size: List[int] = field(default_factory=lambda: [8, 8])

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SonarConfig':
        if not data:
            return cls()
        return cls(
            horizontal_beams=data.get('horizontal_beams', 15),
            vertical_beams=data.get('vertical_beams', 15),
            horizontal_span=data.get('horizontal_span', 140.0),
            vertical_span=data.get('vertical_span', 140.0),
            max_range=data.get('max_range', data.get('range', 25.0)),
            frequency=data.get('frequency', 1.0),
            mode=data.get('mode', 'raw'),
            downsample=data.get('downsample', False),
            downsampled_size=data.get('downsampled_size', [8, 8]),
        )


@dataclass
class Config:
    """
    统一的环境配置（顶层，扁平化设计）。
    """

    task: str = 'path_following'
    thrust_mode: str = 'manual'
    vehicle_type: str = 'ntnu'
    step_size: float = 0.1
    max_steps: int = 4000
    min_reward: float = -1000.0
    observe_current: bool = True
    energy_enabled: bool = True

    auto_thrust: Dict[str, float] = field(default_factory=lambda: {
        'Kp': 2.0, 'Ki': 1.5,
    })

    sonar: SonarConfig = field(default_factory=SonarConfig)
    env: Optional['EnvironsConfig'] = None
    task_config: Optional['BaseTaskConfig'] = None

    rewards: List[str] = field(default_factory=lambda: [
        'tracking', 'obstacle_avoidance', 'roll_stability',
        'rudder_usage', 'elevator_usage', 'energy'
    ])
    reward_weights: Dict[str, float] = field(default_factory=dict)
    reward_configs: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Config':
        """
        从字典创建 Config。

        仅在 data 中存在且非 None 的 key 才覆盖默认值。
        """
       

        sonar = SonarConfig.from_dict(data.get('sonar', {}))

        env_data = data.get('env')
        env_config = None
        if isinstance(env_data, EnvironsConfig):
            env_config = env_data
        elif isinstance(env_data, dict):
            env_data = dict(env_data)
            if 'ocean' in env_data and 'current' not in env_data:
                env_data['current'] = env_data.pop('ocean')
            elif 'ocean' in env_data:
                env_data.pop('ocean')
            env_config = EnvironsConfig.create(**env_data)

        task = data.get('task', 'path_following')
        task_config_data = data.get('task_config', {})
        if isinstance(task_config_data, BaseTaskConfig):
            task_config = task_config_data
        elif isinstance(task_config_data, dict):
            task_config = resolve_task_config(task, task_config_data)
        else:
            task_config = resolve_task_config(task, {})

        kwargs: Dict[str, Any] = {
            'sonar': sonar,
            'env': env_config,
            'task_config': task_config,
        }

        simple_fields = {
            'task', 'thrust_mode', 'vehicle_type', 'step_size', 'max_steps',
            'min_reward', 'observe_current', 'energy_enabled', 'auto_thrust',
            'rewards', 'reward_weights', 'reward_configs',
        }
        for key in simple_fields:
            if key in data and data[key] is not None:
                kwargs[key] = data[key]

        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, name: str, **overrides) -> 'Config':
        from .loader import compose_config
        raw = compose_config(name, **overrides)
        return cls.from_dict(raw)

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict
        result = {
            'task': self.task,
            'thrust_mode': self.thrust_mode,
            'vehicle_type': self.vehicle_type,
            'step_size': self.step_size,
            'max_steps': self.max_steps,
            'min_reward': self.min_reward,
            'observe_current': self.observe_current,
            'energy_enabled': self.energy_enabled,
            'auto_thrust': self.auto_thrust,
            'sonar': asdict(self.sonar),
            'rewards': self.rewards,
            'reward_weights': self.reward_weights,
            'reward_configs': self.reward_configs,
        }
        if self.env is not None:
            result['env'] = self.env.to_dict() if hasattr(self.env, 'to_dict') else self.env
        if self.task_config is not None:
            result['task_config'] = self.task_config.to_dict() if hasattr(self.task_config, 'to_dict') else self.task_config
        return result

    def merge(self, overrides: Dict[str, Any]) -> 'Config':
        from .loader import _deep_merge
        current = self.to_dict()
        merged = _deep_merge(current, overrides)
        return Config.from_dict(merged)


__all__ = ['Config', 'SonarConfig']
