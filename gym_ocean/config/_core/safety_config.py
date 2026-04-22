"""
Safe-RL 安全约束配置。

该模块只描述环境层面的安全约束参数，算法层面的 cost_limit、
拉格朗日乘子学习率等仍由 algorithms/safe_rl 下的配置管理。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Optional


def _filter_dataclass_kwargs(cls, raw: Dict[str, Any]) -> Dict[str, Any]:
    """只保留 dataclass 声明过的字段。"""
    valid = {f.name for f in fields(cls)}
    return {k: v for k, v in raw.items() if k in valid}


@dataclass
class TerrainClearanceSafetyConfig:
    """地形净空安全约束。"""

    enabled: bool = True
    min_clearance: float = 3.0
    critical_clearance: float = 1.5
    gradient_gain: float = 0.3
    reaction_time: float = 0.5
    soft_cost_scale: float = 1.0
    hard_cost: float = 10.0
    seafloor_collision_cost: float = 25.0
    gradient_sample_distance: float = 2.0

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> 'TerrainClearanceSafetyConfig':
        if not data:
            return cls()
        raw = dict(data)
        # 常用短名兼容 YAML，内部统一成 explicit 字段。
        if 'critical' in raw and 'critical_clearance' not in raw:
            raw['critical_clearance'] = raw.pop('critical')
        return cls(**_filter_dataclass_kwargs(cls, raw))


@dataclass
class VelocitySafetyConfig:
    """速度安全约束。"""

    enabled: bool = True
    max_linear: Optional[float] = None
    max_angular: Optional[float] = 0.5

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> 'VelocitySafetyConfig':
        if not data:
            return cls()
        raw = dict(data)
        if raw.get('max_linear') == 'auto':
            raw['max_linear'] = None
        if raw.get('max_angular') == 'auto':
            raw['max_angular'] = None
        return cls(**_filter_dataclass_kwargs(cls, raw))


@dataclass
class AttitudeSafetyConfig:
    """姿态安全约束。"""

    enabled: bool = True
    max_roll: Optional[float] = None
    max_pitch: Optional[float] = None

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> 'AttitudeSafetyConfig':
        if not data:
            return cls()
        raw = dict(data)
        if raw.get('max_roll') == 'auto':
            raw['max_roll'] = None
        if raw.get('max_pitch') == 'auto':
            raw['max_pitch'] = None
        return cls(**_filter_dataclass_kwargs(cls, raw))


@dataclass
class EnergySafetyConfig:
    """能量安全约束。"""

    enabled: bool = False
    max_power: Optional[float] = 200.0
    energy_budget: float = 50000.0

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> 'EnergySafetyConfig':
        if not data:
            return cls()
        raw = dict(data)
        if raw.get('max_power') == 'auto':
            raw['max_power'] = None
        return cls(**_filter_dataclass_kwargs(cls, raw))


@dataclass
class SafetyConfig:
    """环境层 Safe-RL 约束配置。"""

    terrain_clearance: TerrainClearanceSafetyConfig = field(
        default_factory=TerrainClearanceSafetyConfig
    )
    velocity: VelocitySafetyConfig = field(default_factory=VelocitySafetyConfig)
    attitude: AttitudeSafetyConfig = field(default_factory=AttitudeSafetyConfig)
    energy: EnergySafetyConfig = field(default_factory=EnergySafetyConfig)
    weights: Dict[str, float] = field(default_factory=lambda: {
        'terrain_clearance_soft': 1.0,
        'terrain_clearance_hard': 1.0,
        'seafloor_collision': 1.0,
        'obstacle_collision': 1.0,
        'velocity': 0.3,
        'attitude': 0.3,
        'energy': 0.1,
    })

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> 'SafetyConfig':
        if not data:
            return cls()
        raw = dict(data)
        return cls(
            terrain_clearance=TerrainClearanceSafetyConfig.from_dict(
                raw.get('terrain_clearance')
            ),
            velocity=VelocitySafetyConfig.from_dict(raw.get('velocity')),
            attitude=AttitudeSafetyConfig.from_dict(raw.get('attitude')),
            energy=EnergySafetyConfig.from_dict(raw.get('energy')),
            weights=dict(raw.get('weights', cls().weights)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


__all__ = [
    'SafetyConfig',
    'TerrainClearanceSafetyConfig',
    'VelocitySafetyConfig',
    'AttitudeSafetyConfig',
    'EnergySafetyConfig',
]
