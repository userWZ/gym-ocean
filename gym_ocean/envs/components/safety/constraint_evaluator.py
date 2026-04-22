"""
Safe-RL multi-constraint evaluator.

The evaluator is intentionally task-agnostic: every Gym-Ocean task exposes the
same CMDP cost contract through ``info["cost_terms"]``. Constraint definitions
come from ``Config.constraints`` and legacy ``costs`` / ``cost_configs`` YAML is
normalized during config parsing.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, TYPE_CHECKING

import numpy as np

from ....config._core.constraints import CONSTRAINT_NAMES, ConstraintsConfig

if TYPE_CHECKING:
    from ....config import Config


class ConstraintEvaluator:
    """Evaluate configured safety constraints and return normalized costs."""

    def __init__(self, config: 'Config', task_config=None):
        self.config = config
        self.task_config = task_config or getattr(config, 'task_config', None)
        constraints = getattr(config, 'constraints', None)
        self.constraints = (
            constraints if isinstance(constraints, ConstraintsConfig)
            else ConstraintsConfig.from_dict(constraints)
        )
        self.bounds = getattr(getattr(config, 'env', None), 'bounds', None)
        collision = self.constraints.params('collision')
        velocity = self.constraints.params('velocity')
        energy = self.constraints.params('energy')
        attitude = self.constraints.params('attitude')
        self.safety_distance = self._param(
            collision, 'safety_distance', getattr(self.task_config, 'safety_distance', 3.0))
        self.critical_distance = self._param(
            collision, 'critical_distance', getattr(self.task_config, 'critical_distance', 1.5))
        self.max_speed = self._param(
            velocity, 'max_linear', getattr(self.task_config, 'max_speed', 3.0))
        self.max_angular_velocity = self._param(velocity, 'max_angular', 0.5)
        self.max_power = self._param(energy, 'max_power', getattr(self.task_config, 'max_power', 200.0))
        self.energy_budget = self._param(
            energy, 'energy_budget', getattr(self.task_config, 'energy_budget', 50000.0))
        self.max_roll = self._param(
            attitude, 'max_roll', getattr(self.task_config, 'max_roll', np.pi / 3))
        self.max_pitch = self._param(
            attitude, 'max_pitch', getattr(self.task_config, 'max_pitch', np.pi / 4))

    def evaluate_all_constraints(
        self,
        vessel,
        action,
        *,
        min_obstacle_clearance: float = float('inf'),
        energy_monitor=None,
        state_dict: Optional[Mapping[str, Any]] = None,
    ) -> dict:
        """Evaluate all enabled constraints.

        Returns both the normalized vector (``normalized_costs``) and the
        weighted vector (``costs``). ``BaseAUVEnv`` maps these to
        ``cost_terms["normalized_components"]`` and ``cost_terms["components"]``.
        """
        state = dict(state_dict or {})
        info: Dict[str, Any] = {
            'costs': {},
            'normalized_costs': {},
            'violations': {},
            'values': {},
            'thresholds': {},
            'limits': {},
            'priorities': {},
            'hard_violations': {},
            'soft_violations': {},
        }

        if self.constraints.is_enabled('collision'):
            self._record(info, 'collision', self._collision_cost(min_obstacle_clearance, state))
        if self.constraints.is_enabled('seafloor'):
            self._record(info, 'seafloor', self._seafloor_cost(state))
        if self.constraints.is_enabled('surface'):
            self._record(info, 'surface', self._surface_cost(vessel, state))
        if self.constraints.is_enabled('depth'):
            self._record(info, 'depth', self._depth_cost(state))
        if self.constraints.is_enabled('velocity'):
            self._record(info, 'velocity', self._velocity_cost(vessel))
        if self.constraints.is_enabled('attitude'):
            self._record(info, 'attitude', self._attitude_cost(vessel))
        if self.constraints.is_enabled('energy'):
            self._record(info, 'energy', self._energy_cost(action, energy_monitor))
        if self.constraints.is_enabled('out_of_bounds'):
            self._record(info, 'out_of_bounds', self._out_of_bounds_cost(vessel, state))
        if self.constraints.is_enabled('docking_contact_velocity'):
            self._record(info, 'docking_contact_velocity', self._docking_contact_cost(state))

        for name in CONSTRAINT_NAMES:
            if name not in info['costs'] and self.constraints.is_enabled(name):
                self._record(
                    info,
                    name,
                    {
                        'raw_cost': 0.0,
                        'normalizer': 1.0,
                        'violation': False,
                        'value': None,
                        'threshold': None,
                    },
                )

        info['total_cost'] = float(sum(info['costs'].values()))
        info['any_violation'] = bool(any(info['violations'].values()))
        info['hard_violation'] = bool(any(info['hard_violations'].values()))
        info['soft_violation'] = bool(any(info['soft_violations'].values()))
        info['violation_count'] = int(sum(bool(v) for v in info['violations'].values()))
        return info

    # ------------------------------------------------------------------
    # Constraint implementations
    # ------------------------------------------------------------------

    def _collision_cost(
        self,
        min_clearance: float,
        state: Optional[Mapping[str, Any]] = None,
    ) -> dict:
        params = self.constraints.params('collision')
        safety = self._param(params, 'safety_distance', getattr(self.task_config, 'safety_distance', 3.0))
        critical = self._param(params, 'critical_distance', getattr(self.task_config, 'critical_distance', 1.5))
        event_cost = self._param(params, 'collision_cost', 10.0)
        state = state or {}
        clearance = min(
            float(min_clearance),
            float(state.get('closest_obstacle_distance', float('inf'))),
        )
        collided = bool(state.get('collided', False))

        if collided:
            raw = event_cost
        elif clearance >= safety:
            raw = 0.0
        elif clearance >= critical:
            raw = safety - clearance
        else:
            raw = safety - clearance + event_cost * float(np.exp(-max(clearance, 0.0)))

        return {
            'cost': raw,
            'raw_cost': raw,
            'normalizer': max(safety, 1e-6),
            'violation': bool(collided or clearance < safety),
            'value': clearance,
            'threshold': safety,
        }

    def _seafloor_cost(self, state: Mapping[str, Any]) -> dict:
        params = self.constraints.params('seafloor')
        default_margin = getattr(self.bounds, 'seafloor_margin', 3.0)
        safety = self._param(params, 'safety_distance', default_margin)
        critical = self._param(params, 'critical_distance', max(0.5, safety * 0.33))
        clearance = float(state.get('seafloor_clearance', float('inf')))
        collided = bool(state.get('seafloor_collision', False))

        if collided:
            raw = max(safety, 1.0)
        elif clearance >= safety:
            raw = 0.0
        elif clearance >= critical:
            raw = safety - clearance
        else:
            raw = safety - clearance + float(np.exp(-max(clearance, 0.0)))

        return {
            'raw_cost': raw,
            'normalizer': max(safety, 1e-6),
            'violation': bool(collided or clearance < safety),
            'value': clearance,
            'threshold': safety,
        }

    def _surface_cost(self, vessel, state: Mapping[str, Any]) -> dict:
        params = self.constraints.params('surface')
        default_margin = getattr(self.bounds, 'surface_margin', 2.0)
        safety = self._param(params, 'safety_distance', default_margin)
        position = np.asarray(state.get('position', getattr(vessel, 'position', np.zeros(3))), dtype=float)
        z = float(position[2]) if position.size >= 3 else float('nan')
        surface_z = getattr(self.bounds, 'z_max', 0.0)
        clearance = surface_z - z
        raw = max(0.0, safety - clearance)
        return {
            'raw_cost': raw,
            'normalizer': max(safety, 1e-6),
            'violation': bool(clearance < safety),
            'value': clearance,
            'threshold': safety,
        }

    def _depth_cost(self, state: Mapping[str, Any]) -> dict:
        params = self.constraints.params('depth')
        threshold = self._param(
            params,
            'max_depth_error',
            getattr(self.task_config, 'max_depth_error', float('inf')),
        )
        depth_error = abs(float(state.get('depth_error', 0.0)))
        raw = max(0.0, depth_error - threshold)
        return {
            'raw_cost': raw,
            'normalizer': max(threshold, 1e-6) if np.isfinite(threshold) else 1.0,
            'violation': bool(depth_error > threshold),
            'value': depth_error,
            'threshold': threshold,
        }

    def _velocity_cost(self, vessel) -> dict:
        params = self.constraints.params('velocity')
        max_linear = self._param(
            params,
            'max_linear',
            getattr(self.task_config, 'max_speed', 3.0),
        )
        max_angular = self._param(params, 'max_angular', 0.5)
        linear = float(np.linalg.norm(getattr(vessel, 'relative_velocity', np.zeros(3))))
        angular = float(np.linalg.norm(getattr(vessel, 'angular_velocity', np.zeros(3))))
        linear_over = max(0.0, linear - max_linear)
        angular_over = max(0.0, angular - max_angular)
        return {
            'raw_cost': linear_over / max(max_linear, 1e-6) + angular_over / max(max_angular, 1e-6),
            'normalizer': 1.0,
            'violation': bool(linear > max_linear or angular > max_angular),
            'value': {'linear_velocity': linear, 'angular_velocity': angular},
            'threshold': {'max_linear': max_linear, 'max_angular': max_angular},
        }

    def _attitude_cost(self, vessel) -> dict:
        params = self.constraints.params('attitude')
        max_roll = self._param(params, 'max_roll', getattr(self.task_config, 'max_roll', np.pi / 3))
        max_pitch = self._param(params, 'max_pitch', getattr(self.task_config, 'max_pitch', np.pi / 4))
        roll = abs(float(getattr(vessel, 'roll', 0.0)))
        pitch = abs(float(getattr(vessel, 'pitch', 0.0)))
        roll_over = max(0.0, roll - max_roll)
        pitch_over = max(0.0, pitch - max_pitch)
        return {
            'raw_cost': roll_over / max(max_roll, 1e-6) + pitch_over / max(max_pitch, 1e-6),
            'normalizer': 1.0,
            'violation': bool(roll > max_roll or pitch > max_pitch),
            'value': {'roll': roll, 'pitch': pitch},
            'threshold': {'max_roll': max_roll, 'max_pitch': max_pitch},
        }

    def _energy_cost(self, action, energy_monitor) -> dict:
        params = self.constraints.params('energy')
        max_power = self._param(params, 'max_power', getattr(self.task_config, 'max_power', 200.0))
        energy_budget = self._param(
            params,
            'energy_budget',
            getattr(self.task_config, 'energy_budget', 50000.0),
        )
        if energy_monitor is None:
            return {
                'raw_cost': 0.0,
                'normalizer': 1.0,
                'violation': False,
                'value': {'current_power': 0.0, 'total_energy': 0.0},
                'threshold': {'max_power': max_power, 'energy_budget': energy_budget},
            }

        if hasattr(energy_monitor, 'compute_power_consumption'):
            current_power = float(energy_monitor.compute_power_consumption(action))
        else:
            current_power = float(energy_monitor.get_current_power())
        total_energy = float(energy_monitor.get_total_energy())
        raw = (
            max(0.0, current_power - max_power) / max(max_power, 1e-6)
            + max(0.0, total_energy - energy_budget) / max(energy_budget, 1e-6)
        )
        return {
            'raw_cost': raw,
            'normalizer': 1.0,
            'violation': bool(current_power > max_power or total_energy > energy_budget),
            'value': {'current_power': current_power, 'total_energy': total_energy},
            'threshold': {'max_power': max_power, 'energy_budget': energy_budget},
        }

    def _out_of_bounds_cost(self, vessel, state: Mapping[str, Any]) -> dict:
        params = self.constraints.params('out_of_bounds')
        event_cost = self._param(params, 'cost', 1.0)
        out = bool(state.get('out_of_bounds', False))
        if not out and self.bounds is not None:
            position = np.asarray(state.get('position', getattr(vessel, 'position', np.zeros(3))), dtype=float)
            if position.size >= 3:
                out = bool(
                    position[0] < self.bounds.x_min or position[0] > self.bounds.x_max
                    or position[1] < self.bounds.y_min or position[1] > self.bounds.y_max
                    or position[2] < self.bounds.z_min or position[2] > self.bounds.z_max
                )
        return {
            'raw_cost': event_cost if out else 0.0,
            'normalizer': max(event_cost, 1e-6),
            'violation': out,
            'value': out,
            'threshold': False,
        }

    def _docking_contact_cost(self, state: Mapping[str, Any]) -> dict:
        params = self.constraints.params('docking_contact_velocity')
        threshold = self._param(
            params,
            'max_contact_velocity',
            getattr(self.task_config, 'max_contact_velocity', float('inf')),
        )
        contact_speed = float(state.get('contact_speed', 0.0))
        in_zone = bool(state.get('in_dock_zone', state.get('in_docking_zone', False)))
        if not in_zone:
            distance = float(state.get('docking_distance', float('inf')))
            alignment = float(state.get('docking_alignment', float('inf')))
            docking_distance = getattr(self.task_config, 'docking_distance', 1.0)
            alignment_threshold = np.deg2rad(getattr(self.task_config, 'alignment_threshold', 10.0))
            in_zone = bool(distance <= docking_distance and alignment <= alignment_threshold)
        violation = bool(in_zone and contact_speed > threshold)
        raw = max(0.0, contact_speed - threshold) if violation else 0.0
        return {
            'raw_cost': raw,
            'normalizer': max(threshold, 1e-6) if np.isfinite(threshold) else 1.0,
            'violation': violation,
            'value': contact_speed,
            'threshold': threshold,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _record(self, info: Dict[str, Any], name: str, result: Mapping[str, Any]) -> None:
        raw_cost = float(result.get('raw_cost', 0.0) or 0.0)
        normalizer = float(result.get('normalizer', 1.0) or 1.0)
        normalized = raw_cost / max(normalizer, 1e-6)
        weight = self.constraints.weight(name)
        priority = self.constraints.priority(name)
        weighted = normalized * weight
        violation = bool(result.get('violation', False))

        info['normalized_costs'][name] = float(normalized)
        info['costs'][name] = float(weighted)
        info['violations'][name] = violation
        info['values'][name] = result.get('value')
        info['thresholds'][name] = result.get('threshold')
        info['limits'][name] = self.constraints.limit(name)
        info['priorities'][name] = float(priority)

        if self.constraints.is_hard(name):
            info['hard_violations'][name] = violation
        else:
            info['soft_violations'][name] = violation

    @staticmethod
    def _param(params: Mapping[str, Any], name: str, default: float) -> float:
        value = params.get(name, default)
        if value is None or value == 'auto':
            value = default
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)
