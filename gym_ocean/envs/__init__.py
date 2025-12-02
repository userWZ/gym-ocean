"""
Gym-Ocean 环境模块

提供基于Gymnasium的海洋导航强化学习环境

环境:
    - AUVEnv: 主环境类，支持多种任务和配置

推力控制模式:
    - thrust_mode='manual': 3D动作空间 [thrust, rudder, elevator]（默认）
    - thrust_mode='auto': 2D动作空间 [rudder, elevator]（gym_auv兼容）

推荐使用 thrust_mode='auto' 进行PPO训练，因为它与gym_auv的设计一致，
让PPO只需要学习方向控制，推力由PI控制器自动维持巡航速度。

示例:
    # 标准模式
    env = AUVEnv(task='path_following')

    # gym_auv兼容模式
    env = AUVEnv(task='path_following', thrust_mode='auto')

    # 使用预设配置（或直接使用默认）
    env = AUVEnv()  # 默认就是gym_auv兼容配置
"""

from .auv_env import AUVEnv
from .components import AutoThrustController, ThrustControlMode

__all__ = ['AUVEnv', 'AutoThrustController', 'ThrustControlMode']
