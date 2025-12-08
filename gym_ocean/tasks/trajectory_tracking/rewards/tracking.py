"""轨迹跟踪奖励别名。

复用 envs/rewards/tracking.py 中的 TrajectoryTrackingReward，避免重复实现。
"""

from ....envs.rewards.tracking import TrajectoryTrackingReward

__all__ = ['TrajectoryTrackingReward']
