"""
统一的环境配置系统。

示例:
    config = Config.from_yaml('path_following/default')
    config = Config(task='hover', max_steps=2000,
                    env=EnvironsConfig.create(current='moderate'))
"""

from dataclasses import dataclass, field, fields, asdict
from typing import Any, Dict, List, Optional
from .environs_config import EnvironsConfig
from .task_config import resolve_task_config, BaseTaskConfig

_SPECIAL_FIELDS = frozenset({'fls', 'env', 'task_config'})


@dataclass
class FLSConfig:
    """Forward-Looking Sonar 配置。"""
    n_beams_h: int = 5
    n_beams_v: int = 5
    h_fov: float = 120.0
    v_fov_min: float = -45.0
    v_fov_max: float = 10.0
    max_range: float = 50.0
    min_range: float = 0.5
    noise_std: float = 0.0
    n_ray_samples: int = 50
    preset: Optional[str] = None

    @property
    def n_beams(self) -> int:
        return self.n_beams_h * self.n_beams_v

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FLSConfig':
        if not data:
            return cls()
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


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

    fls: FLSConfig = field(default_factory=FLSConfig)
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
        fls_data = data.pop('fls', {})
        fls = FLSConfig.from_dict(fls_data if fls_data else {})

        env_data = data.get('env')
        env_config = None
        if isinstance(env_data, EnvironsConfig):
            env_config = env_data
        elif isinstance(env_data, dict):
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
            'fls': fls,
            'env': env_config,
            'task_config': task_config,
        }

        for f in fields(cls):
            if f.name in _SPECIAL_FIELDS:
                continue
            if f.name in data and data[f.name] is not None:
                kwargs[f.name] = data[f.name]

        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, name: str, **overrides) -> 'Config':
        from .loader import compose_config
        raw = compose_config(name, **overrides)
        return cls.from_dict(raw)

    def to_dict(self) -> Dict[str, Any]:
        result = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if f.name == 'fls':
                result[f.name] = asdict(val)
            elif f.name == 'env':
                if val is not None:
                    result[f.name] = val.to_dict() if hasattr(val, 'to_dict') else val
            elif f.name == 'task_config':
                if val is not None:
                    result[f.name] = val.to_dict() if hasattr(val, 'to_dict') else val
            else:
                result[f.name] = val
        return result

    def merge(self, overrides: Dict[str, Any]) -> 'Config':
        from .loader import _deep_merge
        current = self.to_dict()
        merged = _deep_merge(current, overrides)
        return Config.from_dict(merged)


__all__ = ['Config', 'FLSConfig']
