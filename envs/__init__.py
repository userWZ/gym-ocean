"""
AUV Gym环境模块

包含所有AUV相关的强化学习环境：
- PathColav3d: 标准AUV路径跟踪环境
- AUVSafetyGymEnv: Safety Gym兼容的AUV环境
- 各种环境注册和工具函数
"""

from .pathcolav3d import PathColav3d
from .scenarios import ScenarioGenerator, ScenarioConfig

# Try to import safety components, but don't fail if they're not available
try:
    from .safety_gym_adapter import AUVSafetyGymEnv, SafetyGymConfig, make_auv_safety_env
    _safety_available = True
except ImportError as e:
    print(f"Safety Gym components not available: {e}")
    _safety_available = False

# 注册Safety Gym兼容环境
import gymnasium as gym
from gymnasium.envs.registration import register

# Only register safety environments if safety components are available
if _safety_available:
    # 注册各个场景的Safety Gym环境
    _scenarios = ["beginner", "intermediate", "proficient", "advanced", "expert"]

    for scenario in _scenarios:
        # 注册标准Safety Gym环境
        register(
            id=f'AUVSafety-{scenario.capitalize()}-v0',
            entry_point='gym_ocean.envs.safety_gym_adapter:AUVSafetyGymEnv',
            kwargs={
                'safety_config': SafetyGymConfig(scenario=scenario),
                'env_config': None  # 使用默认配置
            },
            max_episode_steps=4000,
        )
    
        # 注册高精度版本 (用于评估)
        register(
            id=f'AUVSafety-{scenario.capitalize()}-Eval-v0',
            entry_point='gym_ocean.envs.safety_gym_adapter:AUVSafetyGymEnv',
            kwargs={
                'safety_config': SafetyGymConfig(
                    scenario=scenario,
                    cost_normalize=False,  # 评估时不标准化cost
                    return_cost_components=True,
                    verbose_safety=True
                ),
                'env_config': None
            },
            max_episode_steps=6000,
        )
    
        # 注册快速训练版本 (用为调试)
        register(
            id=f'AUVSafety-{scenario.capitalize()}-Fast-v0',
            entry_point='gym_ocean.envs.safety_gym_adapter:AUVSafetyGymEnv',
            kwargs={
                'safety_config': SafetyGymConfig(
                    scenario=scenario,
                    max_episode_steps=2000,
                    cost_threshold=10.0,  # 更低的阈值用于快速训练
                ),
                'env_config': None
            },
            max_episode_steps=2000,
        )

# 注册便捷的创建函数
def make_auv_safety_gym_env(scenario: str = "beginner", variant: str = "standard", **kwargs):
    """
    便捷函数：创建AUV Safety Gym环境
    
    Args:
        scenario: 场景名称 (beginner, intermediate, proficient, advanced, expert)
        variant: 变种 (standard, eval, fast)
        **kwargs: 其他参数
        
    Returns:
        AUVSafetyGymEnv: Safety Gym环境实例
    """
    scenario_cap = scenario.capitalize()
    
    if variant == "eval":
        env_id = f'AUVSafety-{scenario_cap}-Eval-v0'
    elif variant == "fast":
        env_id = f'AUVSafety-{scenario_cap}-Fast-v0'
    else:
        env_id = f'AUVSafety-{scenario_cap}-v0'
    
    return gym.make(env_id, **kwargs)

__all__ = [
    'PathColav3d',
    'ScenarioGenerator',
    'ScenarioConfig',
    'AUVSafetyGymEnv',
    'SafetyGymConfig',
    'make_auv_safety_env',
    'make_auv_safety_gym_env',
]

