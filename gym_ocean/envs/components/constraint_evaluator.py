"""
ConstraintEvaluator - Handles safety constraint evaluation for PathColav3d
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ...config import EnvConfig


class ConstraintEvaluator:
    """
    管理安全约束的评估（Safe RL框架）

    负责:
    - 碰撞避免约束
    - 能量约束
    - 速度约束
    - 姿态约束
    """

    def __init__(self, config: 'EnvConfig', task_config: 'TaskConfig' = None):
        """
        初始化约束评估器

        Args:
            config: EnvConfig 实例
            task_config: TaskConfig 实例（可选，优先使用）
        """
        # 从 task_config.extra 读取约束参数，提供默认值
        if task_config is not None:
            extra = task_config.extra
        else:
            extra = getattr(config, 'task_config', {}) or {}
            if hasattr(extra, 'extra'):
                extra = extra.extra
        
        self.safety_distance = extra.get('safety_distance', 3.0)
        self.critical_distance = extra.get('critical_distance', 1.5)
        self.max_power = extra.get('max_power', 200.0)
        self.energy_budget = extra.get('energy_budget', 50000.0)
        self.max_speed = extra.get('max_speed', 3.0)
        self.max_angular_velocity = extra.get('max_angular_velocity', 0.5)
        self.max_roll = extra.get('max_roll', np.pi / 3)
        self.max_pitch = extra.get('max_pitch', np.pi / 4)
        self.enable_energy_constraint = config.energy_enabled

    def evaluate_all_constraints(self, vessel, nearby_obstacles, action, energy_monitor=None):
        """
        评估所有安全约束

        Args:
            vessel: AUV对象
            nearby_obstacles: 附近障碍物列表
            action: 当前动作
            energy_monitor: 能量监控器（可选）

        Returns:
            constraint_info: 约束信息字典
        """
        constraint_info = {
            'costs': {},
            'violations': {},
            'values': {},
            'thresholds': {}
        }

        # 1. 碰撞避免约束
        collision_result = self.evaluate_collision_constraint(vessel, nearby_obstacles)
        constraint_info['costs']['collision'] = collision_result['cost']
        constraint_info['violations']['collision'] = collision_result['violation']
        constraint_info['values']['collision'] = collision_result['value']
        constraint_info['thresholds']['collision'] = collision_result['threshold']

        # 2. 能量约束（可选）
        if self.enable_energy_constraint and energy_monitor is not None:
            energy_result = self.evaluate_energy_constraint(action, energy_monitor)
            constraint_info['costs']['energy'] = energy_result['cost']
            constraint_info['violations']['energy'] = energy_result['violation']
            constraint_info['values']['energy'] = energy_result['value']
            constraint_info['thresholds']['energy'] = energy_result['threshold']
        else:
            constraint_info['costs']['energy'] = 0.0
            constraint_info['violations']['energy'] = False
            constraint_info['values']['energy'] = {'current_power': 0.0, 'total_energy': 0.0}
            constraint_info['thresholds']['energy'] = {
                'max_power': float('inf'),
                'energy_budget': float('inf')
            }

        # 3. 速度约束
        velocity_result = self.evaluate_velocity_constraint(vessel)
        constraint_info['costs']['velocity'] = velocity_result['cost']
        constraint_info['violations']['velocity'] = velocity_result['violation']
        constraint_info['values']['velocity'] = velocity_result['value']
        constraint_info['thresholds']['velocity'] = velocity_result['threshold']

        # 4. 姿态约束
        attitude_result = self.evaluate_attitude_constraint(vessel)
        constraint_info['costs']['attitude'] = attitude_result['cost']
        constraint_info['violations']['attitude'] = attitude_result['violation']
        constraint_info['values']['attitude'] = attitude_result['value']
        constraint_info['thresholds']['attitude'] = attitude_result['threshold']

        # 计算总体约束信息
        constraint_info['total_cost'] = sum(constraint_info['costs'].values())
        constraint_info['any_violation'] = any(constraint_info['violations'].values())
        constraint_info['violation_count'] = sum(constraint_info['violations'].values())

        return constraint_info

    def evaluate_collision_constraint(self, vessel, nearby_obstacles):
        """
        评估碰撞避免约束

        Args:
            vessel: AUV对象
            nearby_obstacles: 附近障碍物列表

        Returns:
            dict: 约束评估结果
        """
        if not nearby_obstacles:
            return {
                'cost': 0.0,
                'violation': False,
                'value': float('inf'),
                'threshold': self.safety_distance
            }

        # 计算到最近障碍物的距离
        min_distance = float('inf')
        for obstacle in nearby_obstacles:
            distance = (np.linalg.norm(obstacle.position - vessel.position) -
                       obstacle.radius)
            min_distance = min(min_distance, distance)

        # 约束函数: 距离应大于安全距离
        constraint_value = self.safety_distance - min_distance

        if min_distance >= self.safety_distance:
            cost = 0.0
        elif min_distance >= self.critical_distance:
            cost = constraint_value
        else:
            cost = constraint_value + 10.0 * np.exp(-min_distance)

        violation = min_distance < self.safety_distance

        return {
            'cost': cost,
            'violation': violation,
            'value': min_distance,
            'threshold': self.safety_distance
        }

    def evaluate_energy_constraint(self, action, energy_monitor):
        """
        评估能量约束

        Args:
            action: 当前动作
            energy_monitor: 能量监控器

        Returns:
            dict: 约束评估结果
        """
        # 计算当前功率消耗
        current_power = energy_monitor.compute_power_consumption(action)

        # 瞬时功率约束
        power_constraint = current_power - self.max_power
        power_violation = current_power > self.max_power

        # 总能量约束
        total_energy = energy_monitor.get_total_energy()
        energy_constraint = total_energy - self.energy_budget
        energy_violation = total_energy > self.energy_budget

        # 组合cost
        total_cost = (max(0, power_constraint) * 1.0 +
                     max(0, energy_constraint) * 0.01)

        total_violation = power_violation or energy_violation

        return {
            'cost': total_cost,
            'violation': total_violation,
            'value': {'current_power': current_power, 'total_energy': total_energy},
            'threshold': {'max_power': self.max_power, 'energy_budget': self.energy_budget}
        }

    def evaluate_velocity_constraint(self, vessel):
        """
        评估速度约束

        Args:
            vessel: AUV对象

        Returns:
            dict: 约束评估结果
        """
        # 线速度
        linear_velocity = np.linalg.norm(vessel.relative_velocity)
        speed_constraint = linear_velocity - self.max_speed
        speed_violation = linear_velocity > self.max_speed

        # 角速度
        angular_velocity = np.linalg.norm(vessel.angular_velocity)
        angular_constraint = angular_velocity - self.max_angular_velocity
        angular_violation = angular_velocity > self.max_angular_velocity

        cost = max(0, speed_constraint) + max(0, angular_constraint)
        violation = speed_violation or angular_violation

        return {
            'cost': cost,
            'violation': violation,
            'value': {'linear_velocity': linear_velocity, 'angular_velocity': angular_velocity},
            'threshold': {'max_speed': self.max_speed, 'max_angular_velocity': self.max_angular_velocity}
        }

    def evaluate_attitude_constraint(self, vessel):
        """
        评估姿态约束

        Args:
            vessel: AUV对象

        Returns:
            dict: 约束评估结果
        """
        roll = abs(vessel.roll)
        pitch = abs(vessel.pitch)

        roll_constraint = roll - self.max_roll
        pitch_constraint = pitch - self.max_pitch

        cost = max(0, roll_constraint) + max(0, pitch_constraint)
        violation = (roll > self.max_roll) or (pitch > self.max_pitch)

        return {
            'cost': cost,
            'violation': violation,
            'value': {'roll': roll, 'pitch': pitch},
            'threshold': {'max_roll': self.max_roll, 'max_pitch': self.max_pitch}
        }