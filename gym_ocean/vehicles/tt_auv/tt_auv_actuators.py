from dataclasses import dataclass
import numpy as np

from .tt_auv_config import TTAUVConfig


@dataclass
class TTAUVActuatorState:
    thrust: float = 0.0
    rudder: float = 0.0
    elevator: float = 0.0


class TTAUVActuators:
    """
    简化执行器模型：一阶滞后 + 速率/幅值限制。

    - 推力直接映射为 surge 力（N）
    - 舵面角度以弧度表示
    """

    def __init__(self, config: TTAUVConfig):
        self.config = config
        self.state = TTAUVActuatorState()
        self._cmd_thrust = 0.0
        self._cmd_rudder = 0.0
        self._cmd_elevator = 0.0

    def reset(self) -> None:
        self.state = TTAUVActuatorState()
        self._cmd_thrust = 0.0
        self._cmd_rudder = 0.0
        self._cmd_elevator = 0.0

    def set_controls(self, action: np.ndarray) -> None:
        """
        记录归一化动作命令。
        action: [thrust 0~1, rudder -1~1, elevator -1~1]
        """
        thrust_cmd = float(np.clip(action[0], 0.0, 1.0))
        rudder_cmd = float(np.clip(action[1], -1.0, 1.0))
        elevator_cmd = float(np.clip(action[2], -1.0, 1.0))

        self._cmd_thrust = self._map_thrust(thrust_cmd)
        self._cmd_rudder = rudder_cmd * self.config.max_rudder
        self._cmd_elevator = elevator_cmd * self.config.max_rudder

    def update(self, dt: float) -> None:
        """应用一阶滞后与速率/幅值限制。"""
        cfg = self.config

        self.state.thrust = self._first_order_with_rate(
            current=self.state.thrust,
            target=self._cmd_thrust,
            time_const=cfg.T_n,
            rate_limit=cfg.thrust_rate_limit,
            dt=dt,
            min_val=cfg.thrust_min,
            max_val=cfg.thrust_max,
        )

        self.state.rudder = self._first_order_with_rate(
            current=self.state.rudder,
            target=self._cmd_rudder,
            time_const=cfg.T_delta,
            rate_limit=cfg.max_rudder_rate,
            dt=dt,
            min_val=-cfg.max_rudder,
            max_val=cfg.max_rudder,
        )

        self.state.elevator = self._first_order_with_rate(
            current=self.state.elevator,
            target=self._cmd_elevator,
            time_const=cfg.T_delta,
            rate_limit=cfg.max_rudder_rate,
            dt=dt,
            min_val=-cfg.max_rudder,
            max_val=cfg.max_rudder,
        )

    def _map_thrust(self, thrust_cmd: float) -> float:
        return self.config.thrust_min + thrust_cmd * (
            self.config.thrust_max - self.config.thrust_min
        )

    @staticmethod
    def _first_order_with_rate(
        current: float,
        target: float,
        time_const: float,
        rate_limit: float,
        dt: float,
        min_val: float,
        max_val: float,
    ) -> float:
        if dt <= 0:
            return float(np.clip(target, min_val, max_val))

        if time_const <= 0:
            desired = target
        else:
            derivative = (target - current) / time_const
            desired = current + derivative * dt

        delta = desired - current
        max_delta = rate_limit * dt if rate_limit > 0 else np.inf
        delta = np.clip(delta, -max_delta, max_delta)
        new_val = current + delta
        return float(np.clip(new_val, min_val, max_val))

    def get_state(self) -> TTAUVActuatorState:
        return self.state

    @property
    def thrust(self) -> float:
        return self.state.thrust

    @property
    def rudder(self) -> float:
        return self.state.rudder

    @property
    def elevator(self) -> float:
        return self.state.elevator
