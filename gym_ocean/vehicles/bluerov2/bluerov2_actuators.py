"""
BlueROV2 Heavy actuator model.
"""

from __future__ import annotations

import numpy as np

from .bluerov2_config import BlueROV2HeavyConfig


class BlueROV2HeavyActuators:
    """BlueROV2 Heavy 的 8 推进器一阶执行器模型。"""

    def __init__(self, config: BlueROV2HeavyConfig):
        self.config = config
        self.commands = np.zeros(config.thruster_count, dtype=float)
        self.levels = np.zeros(config.thruster_count, dtype=float)
        self.forces = np.zeros(config.thruster_count, dtype=float)
        self._previous_levels = self.levels.copy()

    def reset(self) -> None:
        self.commands.fill(0.0)
        self.levels.fill(0.0)
        self.forces.fill(0.0)
        self._previous_levels.fill(0.0)

    def set_controls(self, action: np.ndarray) -> np.ndarray:
        """设置归一化推进器命令，范围 [-1, 1]。"""
        action = np.asarray(action, dtype=float)
        if action.shape != (self.config.thruster_count,):
            raise ValueError(
                f"BlueROV2Heavy 需要 {self.config.thruster_count} 维动作，收到 {action.shape}"
            )
        self.commands = np.clip(action, -1.0, 1.0)
        return self.commands.copy()

    def update(self, dt: float) -> np.ndarray:
        """按一阶惯性更新推进器实际输出。"""
        self._previous_levels = self.levels.copy()
        alpha = np.clip(dt / max(self.config.thruster_time_constant, 1e-6), 0.0, 1.0)
        self.levels += alpha * (self.commands - self.levels)
        self.forces = self.levels * self.config.max_thrust_per_thruster
        return self.forces.copy()

    @property
    def control_change(self) -> float:
        """本步控制变化量，用于简化能耗估计。"""
        return float(np.linalg.norm(self.levels - self._previous_levels))
