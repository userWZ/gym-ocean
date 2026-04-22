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
from .sensor import FLSConfig, DVLConfig, USBLConfig
from .constraints import ConstraintsConfig

_SPECIAL_FIELDS = frozenset({'fls', 'dvl', 'usbl', 'env', 'task_config', 'constraints'})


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
    dvl: DVLConfig = field(default_factory=DVLConfig)
    usbl: USBLConfig = field(default_factory=USBLConfig)
    env: Optional['EnvironsConfig'] = None
    task_config: Optional['BaseTaskConfig'] = None
    constraints: ConstraintsConfig = field(default_factory=ConstraintsConfig)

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

        dvl_data = data.pop('dvl', {})
        dvl = DVLConfig.from_dict(dvl_data if dvl_data else {})

        usbl_data = data.pop('usbl', {})
        usbl = USBLConfig.from_dict(usbl_data if usbl_data else {})

        constraints_data = data.get('constraints', {})
        legacy_costs = data.get('costs')
        legacy_cost_configs = data.get('cost_configs', {})
        if isinstance(constraints_data, ConstraintsConfig):
            constraints = constraints_data
        elif isinstance(constraints_data, dict):
            constraints = ConstraintsConfig.from_dict(
                constraints_data,
                legacy_costs=legacy_costs,
                legacy_cost_configs=legacy_cost_configs,
            )
        else:
            constraints = ConstraintsConfig.from_dict(
                {},
                legacy_costs=legacy_costs,
                legacy_cost_configs=legacy_cost_configs,
            )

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
            'dvl': dvl,
            'usbl': usbl,
            'env': env_config,
            'task_config': task_config,
            'constraints': constraints,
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
            if f.name in ('fls', 'dvl', 'usbl'):
                result[f.name] = asdict(val)
            elif f.name == 'env':
                if val is not None:
                    result[f.name] = val.to_dict() if hasattr(val, 'to_dict') else val
            elif f.name == 'task_config':
                if val is not None:
                    result[f.name] = val.to_dict() if hasattr(val, 'to_dict') else val
            elif f.name == 'constraints':
                result[f.name] = val.to_dict() if hasattr(val, 'to_dict') else asdict(val)
            else:
                result[f.name] = val
        return result

    def merge(self, overrides: Dict[str, Any]) -> 'Config':
        from .loader import _deep_merge
        current = self.to_dict()
        merged = _deep_merge(current, overrides)
        return Config.from_dict(merged)


__all__ = ['Config', 'FLSConfig', 'DVLConfig', 'USBLConfig', 'ConstraintsConfig']
