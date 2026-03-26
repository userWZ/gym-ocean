"""
深度跟踪任务奖励计算

奖励组件：
    - depth_tracking:   深度误差高斯奖励（误差越小越高）
    - pitch_stability:  俯仰角稳定性（小俯仰 → 高奖励）
    - smoothness:       动作平滑度惩罚
    - collision:        碰撞/海床碰撞惩罚
    - success:          跟踪精度达标的额外奖励
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


class DepthTrackingReward:
    """深度跟踪奖励计算器。"""

    def __init__(
        self,
        depth_cfg: Dict[str, Any] = None,
        pitch_cfg: Dict[str, Any] = None,
        max_depth_error: float = 8.0,
    ):
        depth_cfg = depth_cfg or {}
        pitch_cfg = pitch_cfg or {}

        self.sigma_depth = depth_cfg.get('sigma', 3.0)
        self.sigma_pitch = pitch_cfg.get('sigma', 0.3)
        self.max_depth_error = max_depth_error

        self._last_action: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._last_action = None

    def compute(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
        energy_monitor=None,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        reward_components: Dict[str, float] = {}
        info: Dict[str, float] = {}

        depth_error = float(state_dict.get('depth_error', self.max_depth_error))
        pitch = float(state_dict.get('pitch', 0.0))

        # 1. 深度跟踪：高斯核 exp(-e²/2σ²)，误差为 0 时奖励 = 1
        r_depth = float(np.exp(-depth_error ** 2 / (2 * self.sigma_depth ** 2)))
        reward_components['depth_tracking'] = r_depth
        info['depth_error'] = depth_error

        # 2. 俯仰稳定：小俯仰角得高分
        r_pitch = float(np.exp(-pitch ** 2 / (2 * self.sigma_pitch ** 2)))
        reward_components['pitch_stability'] = r_pitch - 0.5  # 中心化到 [-0.5, 0.5]
        info['pitch'] = pitch

        # 3. 动作平滑度
        if self._last_action is not None:
            action_change = float(np.linalg.norm(action - self._last_action))
            r_smoothness = -action_change
        else:
            action_change = 0.0
            r_smoothness = 0.0
        reward_components['smoothness'] = r_smoothness
        info['action_change'] = action_change

        # 4. 碰撞
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward_components['collision'] = -20.0
        else:
            reward_components['collision'] = 0.0

        # 5. 精确跟踪奖励（误差 < 1m 时额外奖励）
        if abs(depth_error) < 1.0:
            reward_components['success'] = 1.0
        else:
            reward_components['success'] = 0.0

        self._last_action = np.array(action, copy=True)
        return reward_components, info
