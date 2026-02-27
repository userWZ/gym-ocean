#!/usr/bin/env python3
"""验证 OmniSafe Wrapper 集成"""

print('验证 OmniSafe Wrapper 集成')
print('=' * 50)

# 1. 从 gym_ocean.envs.wrappers 导入
from gym_ocean.envs.wrappers import (
    OmniSafeWrapper,
    GymOceanCMDP,
    wrap_for_omnisafe,
)
print('✓ gym_ocean.envs.wrappers 导入成功')

# 2. 从 safe_rl 导入
import safe_rl
print(f'✓ safe_rl 模块导入成功')
print(f'  OmniSafeWrapper: {safe_rl.OmniSafeWrapper is not None}')
print(f'  GymOceanCMDP: {safe_rl.GymOceanCMDP is not None}')

# 3. 验证 wrapper 功能
from gym_ocean.envs import TerrainFollowingEnv
from gym_ocean.config import Config

config = Config.from_yaml('terrain_following/curriculum/stage3_rocky')
env = TerrainFollowingEnv(env_config=config)
safe_env = wrap_for_omnisafe(env, cost_limit=25.0)

obs, info = safe_env.reset(seed=42)
obs, reward, cost, term, trunc, info = safe_env.step(safe_env.action_space.sample())
print(f'✓ wrap_for_omnisafe 功能正常')
print(f'  obs shape: {obs.shape}')
print(f'  cost: {cost}, episode_cost: {info.get("episode_cost", 0):.4f}')

safe_env.env.close()

print()
print('=' * 50)
print('所有验证通过！')
