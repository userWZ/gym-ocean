#!/usr/bin/env python3
"""测试 OmniSafe Wrapper"""

print('=' * 60)
print('测试 OmniSafeWrapper')
print('=' * 60)

# 1. 测试导入
from gym_ocean.envs.wrappers import (
    OmniSafeWrapper,
    GymOceanCMDP,
    HAS_OMNISAFE,
    wrap_for_omnisafe,
)
print(f'✓ 导入成功')
print(f'  HAS_OMNISAFE: {HAS_OMNISAFE}')

# 2. 测试基本 Wrapper
from gym_ocean.envs import TerrainFollowingEnv
from gym_ocean.config import Config

config = Config.from_yaml('terrain_following/curriculum/stage1_basic')
base_env = TerrainFollowingEnv(env_config=config)
safe_env = OmniSafeWrapper(base_env, cost_limit=25.0)

obs, info = safe_env.reset(seed=42)
print(f'✓ OmniSafeWrapper reset 成功')
print(f'  obs shape: {obs.shape}')
print(f'  cost: {info.get("cost", "N/A")}, episode_cost: {info.get("episode_cost", "N/A")}')

# 执行几步
total_cost = 0
for i in range(10):
    action = safe_env.action_space.sample()
    obs, reward, cost, term, trunc, info = safe_env.step(action)
    total_cost += cost

print(f'✓ OmniSafeWrapper step 成功 (10 步)')
print(f'  累积 cost: {total_cost:.4f}')
print(f'  episode_cost: {info.get("episode_cost", "N/A"):.4f}')
print(f'  cost_violation: {info.get("cost_violation", "N/A")}')

# 3. 测试便捷函数
safe_env2 = wrap_for_omnisafe(base_env, cost_limit=10.0)
print(f'✓ wrap_for_omnisafe 函数正常')

safe_env.env.close()
safe_env2.env.close()

# 4. 测试 GymOceanCMDP
if HAS_OMNISAFE:
    print()
    print('测试 GymOceanCMDP（OmniSafe CMDP 格式）')
    cmdp_env = GymOceanCMDP('GymOcean-terrain_following/curriculum/stage1_basic')
    obs, info = cmdp_env.reset(seed=42)
    print(f'✓ GymOceanCMDP reset 成功')
    print(f'  obs shape: {obs.shape}, dtype: {obs.dtype}')
    
    import torch
    action = torch.as_tensor(cmdp_env.action_space.sample())
    obs, reward, cost, term, trunc, info = cmdp_env.step(action)
    print(f'✓ GymOceanCMDP step 成功')
    print(f'  reward: {reward.item():.4f}, cost: {cost.item():.4f}')
    
    cmdp_env.close()
else:
    print('⚠ OmniSafe 未安装，跳过 GymOceanCMDP 测试')

print()
print('=' * 60)
print('所有测试通过！')
print('=' * 60)
