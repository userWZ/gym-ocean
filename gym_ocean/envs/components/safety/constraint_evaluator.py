"""
Safe-RL 约束评估器。

评估碰撞、能量、速度、姿态四类安全约束，输出标准化成本字典。
碰撞距离由 CollisionDetector 预计算后传入，不重复遍历障碍物。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ....config import Config


class ConstraintEvaluator:
    """管理 Safe-RL 安全约束的评估。

    四类约束：碰撞避免、能量消耗、速度限制、姿态限制。
    """

    def __init__(self, config: 'Config', task_config=None):
        tc = task_config or getattr(config, 'task_config', None)

        self.safety_distance = getattr(tc, 'safety_distance', 3.0)
        self.critical_distance = getattr(tc, 'critical_distance', 1.5)
        self.max_power = getattr(tc, 'max_power', 200.0)
        self.energy_budget = getattr(tc, 'energy_budget', 50000.0)
        self.max_speed = getattr(tc, 'max_speed', 3.0)
        self.max_angular_velocity = getattr(tc, 'max_angular_velocity', 0.5)
        self.max_roll = getattr(tc, 'max_roll', np.pi / 3)
        self.max_pitch = getattr(tc, 'max_pitch', np.pi / 4)
        self.enable_energy_constraint = config.energy_enabled

    def evaluate_all_constraints(
        self,
        vessel,
        action,
        *,
        min_obstacle_clearance: float = float('inf'),
        energy_monitor=None,
    ) -> dict:
        """评估所有安全约束。

        Args:
            vessel: AUV 对象（提供速度、姿态）。
            action: 当前动作。
            min_obstacle_clearance: 载具中心到最近障碍物表面的距离
                                    （由 CollisionDetector 预计算）。
            energy_monitor: 能量监控器（可选）。

        Returns:
            constraint_info 字典，包含 costs / violations / values /
            thresholds / total_cost / any_violation / violation_count。
        """
        info = {
            'costs': {},
            'violations': {},
            'values': {},
            'thresholds': {},
        }

        # 1. 碰撞避免
        col = self._collision_cost(min_obstacle_clearance)
        info['costs']['collision'] = col['cost']
        info['violations']['collision'] = col['violation']
        info['values']['collision'] = col['value']
        info['thresholds']['collision'] = col['threshold']

        # 2. 能量
        if self.enable_energy_constraint and energy_monitor is not None:
            eng = self._energy_cost(action, energy_monitor)
            info['costs']['energy'] = eng['cost']
            info['violations']['energy'] = eng['violation']
            info['values']['energy'] = eng['value']
            info['thresholds']['energy'] = eng['threshold']
        else:
            info['costs']['energy'] = 0.0
            info['violations']['energy'] = False
            info['values']['energy'] = {
                'current_power': 0.0, 'total_energy': 0.0}
            info['thresholds']['energy'] = {
                'max_power': float('inf'), 'energy_budget': float('inf')}

        # 3. 速度
        vel = self._velocity_cost(vessel)
        info['costs']['velocity'] = vel['cost']
        info['violations']['velocity'] = vel['violation']
        info['values']['velocity'] = vel['value']
        info['thresholds']['velocity'] = vel['threshold']

        # 4. 姿态
        att = self._attitude_cost(vessel)
        info['costs']['attitude'] = att['cost']
        info['violations']['attitude'] = att['violation']
        info['values']['attitude'] = att['value']
        info['thresholds']['attitude'] = att['threshold']

        # 汇总
        info['total_cost'] = sum(info['costs'].values())
        info['any_violation'] = any(info['violations'].values())
        info['violation_count'] = sum(info['violations'].values())

        return info

    # ----------------------------------------------------------------
    #  各约束的成本计算
    # ----------------------------------------------------------------

    def _collision_cost(self, min_clearance: float) -> dict:
        """碰撞避免约束：基于到最近障碍物表面的距离。"""
        if min_clearance >= self.safety_distance:
            cost = 0.0
        elif min_clearance >= self.critical_distance:
            cost = self.safety_distance - min_clearance
        else:
            cost = (self.safety_distance - min_clearance
                    + 10.0 * np.exp(-min_clearance))

        return {
            'cost': cost,
            'violation': min_clearance < self.safety_distance,
            'value': min_clearance,
            'threshold': self.safety_distance,
        }

    def _energy_cost(self, action, energy_monitor) -> dict:
        """能量约束：瞬时功率 + 总能量预算。"""
        current_power = energy_monitor.compute_power_consumption(action)
        total_energy = energy_monitor.get_total_energy()

        power_over = max(0.0, current_power - self.max_power)
        energy_over = max(0.0, total_energy - self.energy_budget)
        cost = power_over * 1.0 + energy_over * 0.01

        return {
            'cost': cost,
            'violation': (current_power > self.max_power
                          or total_energy > self.energy_budget),
            'value': {'current_power': current_power,
                      'total_energy': total_energy},
            'threshold': {'max_power': self.max_power,
                          'energy_budget': self.energy_budget},
        }

    def _velocity_cost(self, vessel) -> dict:
        """速度约束：线速度 + 角速度。"""
        linear = float(np.linalg.norm(vessel.relative_velocity))
        angular = float(np.linalg.norm(vessel.angular_velocity))

        cost = max(0.0, linear - self.max_speed) + max(
            0.0, angular - self.max_angular_velocity)

        return {
            'cost': cost,
            'violation': (linear > self.max_speed
                          or angular > self.max_angular_velocity),
            'value': {'linear_velocity': linear,
                      'angular_velocity': angular},
            'threshold': {'max_speed': self.max_speed,
                          'max_angular_velocity': self.max_angular_velocity},
        }

    def _attitude_cost(self, vessel) -> dict:
        """姿态约束：滚转角 + 俯仰角。"""
        roll = abs(vessel.roll)
        pitch = abs(vessel.pitch)

        cost = max(0.0, roll - self.max_roll) + max(
            0.0, pitch - self.max_pitch)

        return {
            'cost': cost,
            'violation': roll > self.max_roll or pitch > self.max_pitch,
            'value': {'roll': roll, 'pitch': pitch},
            'threshold': {'max_roll': self.max_roll,
                          'max_pitch': self.max_pitch},
        }
