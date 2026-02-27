#!/usr/bin/env python3
"""测试环境内置 _compute_cost 方法"""

from gym_ocean.envs import TerrainFollowingEnv
from gym_ocean.config import Config
import numpy as np

print("=" * 60)
print("测试环境内置 _compute_cost 方法")
print("=" * 60)

config = Config.from_yaml('terrain_following/curriculum/stage3_rocky')
env = TerrainFollowingEnv(env_config=config)
obs, info = env.reset(seed=42)

# 检查是否有 _compute_cost 方法
print(f'hasattr(_compute_cost): {hasattr(env, "_compute_cost")}')

# 执行一步
action = env.action_space.sample()
obs, reward, term, trunc, info = env.step(action)

# 获取 collision 信息
collision_info = info.get('collision', {})
print(f'\ncollision_info: {collision_info}')

# 构建 state_dict
state_dict = {
    'collided': collision_info.get('collided', False),
    'seafloor_collision': collision_info.get('seafloor_collision', False),
    'closest_obstacle_distance': collision_info.get('closest_distance', float('inf')),
    'seafloor_clearance': collision_info.get('seafloor_clearance', float('inf')),
}

# 调用 _compute_cost
if hasattr(env, '_compute_cost'):
    cost, cost_info = env._compute_cost(state_dict, action)
    print(f'\nenv._compute_cost 返回:')
    print(f'  cost: {cost}')
    print(f'  cost_info: {cost_info}')
else:
    print('\n环境没有 _compute_cost 方法')

env.close()

print("\n" + "=" * 60)
print("测试使用 OmniSafeWrapper 调用内置 _compute_cost")
print("=" * 60)

from gym_ocean.envs.wrappers import OmniSafeWrapper

env2 = TerrainFollowingEnv(env_config=config)
safe_env = OmniSafeWrapper(env2, cost_limit=25.0)

obs, info = safe_env.reset(seed=42)

# 运行 100 步，记录 cost
total_cost = 0
step_costs = []
for i in range(100):
    action = safe_env.action_space.sample()
    obs, reward, cost, term, trunc, info = safe_env.step(action)
    total_cost += cost
    if cost > 0:
        step_costs.append((i, cost, info.get('costs', {})))
    if term or trunc:
        break

print(f'运行 {i+1} 步')
print(f'累积 cost: {total_cost:.4f}')
print(f'episode_cost: {info.get("episode_cost", "N/A"):.4f}')

if step_costs:
    print(f'\n有 cost 的步骤:')
    for step, cost, costs in step_costs[:5]:
        print(f'  step {step}: cost={cost:.4f}, breakdown={costs}')
else:
    print('\n没有产生 cost（这在 stage1/stage3 早期是正常的）')

safe_env.env.close()
print("\n测试完成!")
