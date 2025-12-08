"""Path following奖励别名。

保持向后兼容，同时直接复用 envs/rewards/tracking.py 的实现，
避免在多个目录维护重复代码。
"""

from ....envs.rewards.tracking import TrackingReward

__all__ = ['TrackingReward']
