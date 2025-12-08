"""Hover任务的定位奖励别名。

直接复用 envs/rewards/tracking.py 中的 PositionTrackingReward，
避免在任务目录维护重复逻辑。
"""

from ....envs.rewards.tracking import PositionTrackingReward

__all__ = ['PositionTrackingReward']
