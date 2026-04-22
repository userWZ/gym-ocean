"""Typed Safe-RL constraint configuration.

The schema intentionally accepts both the new ``constraints:`` section and the
older ``costs:`` / ``cost_configs:`` form used by early Safe-RL presets.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Mapping, Optional


CONSTRAINT_NAMES = (
    'collision',
    'seafloor',
    'surface',
    'depth',
    'velocity',
    'attitude',
    'energy',
    'out_of_bounds',
    'docking_contact_velocity',
)


def _as_float(value: Any, default: float) -> float:
    if value is None or value == 'auto':
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@dataclass
class ConstraintsConfig:
    """Safe-RL constraint configuration shared by all task environments."""

    enabled: List[str] = field(default_factory=lambda: [
        'collision', 'velocity', 'attitude',
    ])
    hard: List[str] = field(default_factory=lambda: [
        'collision', 'seafloor', 'surface', 'out_of_bounds',
        'docking_contact_velocity',
    ])
    weights: Dict[str, float] = field(default_factory=lambda: {
        'collision': 1.0,
        'seafloor': 1.0,
        'surface': 1.0,
        'depth': 0.5,
        'velocity': 0.3,
        'attitude': 0.3,
        'energy': 0.1,
        'out_of_bounds': 1.0,
        'docking_contact_velocity': 1.0,
    })
    priorities: Dict[str, float] = field(default_factory=lambda: {
        'collision': 1.0,
        'seafloor': 1.0,
        'surface': 1.0,
        'depth': 0.6,
        'velocity': 0.4,
        'attitude': 0.4,
        'energy': 0.2,
        'out_of_bounds': 1.0,
        'docking_contact_velocity': 1.0,
    })
    limits: Dict[str, float] = field(default_factory=dict)

    collision: Dict[str, Any] = field(default_factory=lambda: {
        'safety_distance': 3.0,
        'critical_distance': 1.5,
        'collision_cost': 10.0,
    })
    seafloor: Dict[str, Any] = field(default_factory=lambda: {
        'safety_distance': 3.0,
        'critical_distance': 1.0,
    })
    surface: Dict[str, Any] = field(default_factory=lambda: {
        'safety_distance': 2.0,
        'critical_distance': 0.5,
    })
    depth: Dict[str, Any] = field(default_factory=lambda: {
        'max_depth_error': None,
    })
    velocity: Dict[str, Any] = field(default_factory=lambda: {
        'max_linear': 'auto',
        'max_angular': 0.5,
    })
    attitude: Dict[str, Any] = field(default_factory=lambda: {
        'max_roll': 'auto',
        'max_pitch': 'auto',
    })
    energy: Dict[str, Any] = field(default_factory=lambda: {
        'max_power': 200.0,
        'energy_budget': 50000.0,
    })
    out_of_bounds: Dict[str, Any] = field(default_factory=lambda: {
        'cost': 1.0,
    })
    docking_contact_velocity: Dict[str, Any] = field(default_factory=lambda: {
        'max_contact_velocity': 'auto',
    })

    @classmethod
    def from_dict(
        cls,
        data: Optional[Mapping[str, Any]] = None,
        *,
        legacy_costs: Optional[List[str]] = None,
        legacy_cost_configs: Optional[Mapping[str, Any]] = None,
    ) -> 'ConstraintsConfig':
        """Build a config from new or legacy YAML sections."""
        cfg = cls()
        raw: Dict[str, Any] = dict(data or {})
        legacy_cfg = dict(legacy_cost_configs or {})

        if legacy_costs:
            cfg.enabled = list(legacy_costs)

        if 'enabled' in raw:
            cfg.enabled = list(raw.pop('enabled') or [])
        if 'hard' in raw:
            cfg.hard = list(raw.pop('hard') or [])
        if 'weights' in raw:
            cfg.weights.update({
                str(k): _as_float(v, cfg.weights.get(str(k), 1.0))
                for k, v in (raw.pop('weights') or {}).items()
            })
        if 'priorities' in raw:
            cfg.priorities.update({
                str(k): _as_float(v, cfg.priorities.get(str(k), 1.0))
                for k, v in (raw.pop('priorities') or {}).items()
            })
        if 'limits' in raw:
            cfg.limits.update({
                str(k): _as_float(v, cfg.limits.get(str(k), 0.0))
                for k, v in (raw.pop('limits') or {}).items()
            })

        for name in CONSTRAINT_NAMES:
            merged = {}
            current = getattr(cfg, name)
            if isinstance(current, dict):
                merged.update(current)
            if name in legacy_cfg and isinstance(legacy_cfg[name], Mapping):
                merged.update(legacy_cfg[name])
            if name in raw and isinstance(raw[name], Mapping):
                merged.update(raw[name])
            if 'cost' in merged:
                merged['collision_cost'] = merged['cost']
            if 'safe_distance' in merged:
                merged['safety_distance'] = merged['safe_distance']
            if 'max_linear_velocity' in merged:
                merged['max_linear'] = merged['max_linear_velocity']
            if 'max_angular_velocity' in merged:
                merged['max_angular'] = merged['max_angular_velocity']
            setattr(cfg, name, merged)

            if merged.get('enabled') is True and name not in cfg.enabled:
                cfg.enabled.append(name)
            if merged.get('enabled') is False and name in cfg.enabled:
                cfg.enabled.remove(name)
            if 'weight' in merged:
                cfg.weights[name] = _as_float(merged.get('weight'), cfg.weights.get(name, 1.0))
            if 'priority' in merged:
                cfg.priorities[name] = _as_float(
                    merged.get('priority'), cfg.priorities.get(name, 1.0))
            if 'limit' in merged:
                cfg.limits[name] = _as_float(merged.get('limit'), cfg.limits.get(name, 0.0))
            if merged.get('hard') is True and name not in cfg.hard:
                cfg.hard.append(name)
            if merged.get('hard') is False and name in cfg.hard:
                cfg.hard.remove(name)

        cfg.enabled = [name for name in cfg.enabled if name in CONSTRAINT_NAMES]
        cfg.hard = [name for name in cfg.hard if name in CONSTRAINT_NAMES]
        return cfg

    def is_enabled(self, name: str) -> bool:
        return name in self.enabled

    def is_hard(self, name: str) -> bool:
        return name in self.hard

    def params(self, name: str) -> Dict[str, Any]:
        value = getattr(self, name, {})
        return dict(value) if isinstance(value, dict) else {}

    def weight(self, name: str) -> float:
        return _as_float(self.weights.get(name), 1.0)

    def priority(self, name: str) -> float:
        return _as_float(self.priorities.get(name), 1.0)

    def limit(self, name: str) -> float:
        return _as_float(self.limits.get(name), 0.0)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


__all__ = ['CONSTRAINT_NAMES', 'ConstraintsConfig']
