"""
Auto thrust controller component.

在 AUTO 推力模式下，根据 vehicle.action_spec 中声明的 auto_channels
自动计算对应通道值（当前仅支持 surge/thrust 通道的 PI 巡航速度控制），
并将 agent 输出的低维动作扩展为完整动作向量。

支持任意 action_dim 的 vehicle（鱼雷型 3D、全驱动 6D 等）。

使用场景：
- MANUAL: 策略直接输出车辆完整动作。
- AUTO: 低层 PI 控制器接管 auto_channels（通常是 surge thrust），策略只学习
  舵/升降舵等剩余通道。BaseAUVEnv 会把策略动作交给 augment_action() 补全。
"""

from typing import Any, Dict, List, Optional
import numpy as np

from ...utils.controllers import PI


class AutoThrustController:
    """基于 PI 控制的自动推力控制器。

    使用 vehicle.action_spec['auto_channels'] 确定哪些通道由控制器管理，
    agent 只需输出剩余通道的动作。

    Usage:
        controller = AutoThrustController(config, auto_channels=[0], full_dim=3)
        full_action = controller.augment_action(agent_action_2d, vehicle)
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        auto_channels: Optional[List[int]] = None,
        full_dim: int = 3,
    ):
        """
        Args:
            config: 控制器参数 (cruise_speed, Kp, Ki, step_size)
            auto_channels: 自动管理的通道索引列表，默认 [0]（推力通道）
            full_dim: vehicle 完整动作维度，默认 3
        """
        config = config or {}

        self.cruise_speed = config.get('cruise_speed', 1.5)
        self.Kp = config.get('Kp', 2.0)
        self.Ki = config.get('Ki', 1.5)
        self.step_size = config.get('step_size', 0.1)

        self._auto_channels: List[int] = auto_channels if auto_channels is not None else [0]
        self._full_dim = full_dim
        # agent_channels 是策略实际输出的通道；动作空间维度由它决定。
        self._agent_channels: List[int] = [
            i for i in range(full_dim) if i not in self._auto_channels
        ]

        self._pi_controller = PI(Kp=self.Kp, Ki=self.Ki)

        self._last_thrust = 0.0
        self._last_u_error = 0.0

    def reset(self) -> None:
        """Reset the controller state."""
        self._pi_controller = PI(Kp=self.Kp, Ki=self.Ki)
        self._last_thrust = 0.0
        self._last_u_error = 0.0

    def compute_thrust(self, vehicle: Any) -> float:
        """通过 PI 控制器计算推力指令以维持巡航速度。"""
        if hasattr(vehicle, 'relative_velocity'):
            # 使用 relative_velocity[0]，让巡航速度控制针对相对水速度而非地速。
            current_speed = vehicle.relative_velocity[0]
        else:
            current_speed = 0.0

        # 误差按经验尺度 2 m/s 归一化，避免 PI 输入过大导致 thrust 长期饱和。
        u_error = np.clip((self.cruise_speed - current_speed) / 2.0, -1.0, 1.0)
        self._last_u_error = u_error

        thrust = self._pi_controller.u(u_error)
        thrust = np.clip(thrust, 0.0, 1.0)
        self._last_thrust = thrust

        return thrust

    def augment_action(
        self,
        action: np.ndarray,
        vehicle: Any,
    ) -> np.ndarray:
        """将 agent 低维动作扩展为 vehicle 完整动作。

        根据 auto_channels 将自动计算值插入对应位置，
        agent 输出的值填入剩余通道。

        Args:
            action: agent 输出的低维动作（长度 = full_dim - len(auto_channels)）
            vehicle: Vehicle 实例，用于速度反馈

        Returns:
            完整动作向量（长度 = full_dim）
        """
        action = np.asarray(action, dtype=np.float32)
        expected_agent_dim = len(self._agent_channels)
        if len(action) != expected_agent_dim:
            raise ValueError(
                f"Expected {expected_agent_dim}D agent action, got {len(action)}D"
            )

        thrust = self.compute_thrust(vehicle)

        full_action = np.zeros(self._full_dim, dtype=np.float32)
        for ch in self._auto_channels:
            # 多个 auto channel 共享同一 thrust 值；若未来需要差异控制，可在这里扩展。
            full_action[ch] = thrust
        for dst, src in zip(self._agent_channels, range(expected_agent_dim)):
            full_action[dst] = action[src]

        return full_action

    def get_info(self) -> Dict[str, float]:
        """Get controller state information."""
        return {
            'thrust': float(self._last_thrust),
            'u_error': float(self._last_u_error),
            'cruise_speed': self.cruise_speed,
        }

    @property
    def action_space_size(self) -> int:
        """Agent 需要输出的动作维度。"""
        return len(self._agent_channels)


class ThrustControlMode:
    """Enum-like class for thrust control modes."""
    MANUAL = 'manual'  # PPO controls thrust (3D action space)
    AUTO = 'auto'      # PI controller controls thrust (2D action space)

    @classmethod
    def is_valid(cls, mode: str) -> bool:
        return mode in (cls.MANUAL, cls.AUTO)
