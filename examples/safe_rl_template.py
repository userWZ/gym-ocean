"""
Safe RL 算法开发参考模板

此文件展示如何使用 gym_ocean 环境开发自定义 Safe RL 算法。
算法实现在环境之外，gym_ocean 只提供环境接口。

核心接口:
    obs, rewards, costs, dones, infos = env.step(actions)

    - costs: (n_envs,) Safe RL 核心信号
    - infos[i]['constraints']: 详细约束信息
"""

import numpy as np

# ============ 环境使用示例 ============

def example_single_env():
    """单环境使用 - 适合调试"""
    from gym_ocean import get_default_config, AUVEnv

    config = get_default_config()
    config['sonar_mode'] = 'features'

    env = AUVEnv(config=config, task_type='path_following', scenario='beginner')

    obs, info = env.reset()
    total_cost = 0

    for step in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        # Safe RL 核心: 从 info 获取 cost
        cost = info['cost']
        total_cost += cost

        # 详细约束信息
        constraints = info['constraints']
        if constraints['any_violation']:
            print(f"Step {step}: Constraint violated! {constraints['violations']}")

        if terminated or truncated:
            print(f"Episode ended. Total cost: {total_cost:.2f}")
            break

    env.close()


def example_vec_env():
    """向量化环境使用 - 适合训练"""
    from gym_ocean import get_default_config, AUVEnv
    from gym_ocean.envs.wrappers import SafeVecEnv

    config = get_default_config()
    config['sonar_mode'] = 'features'

    # 创建向量化环境
    env = SafeVecEnv(
        env_fn=lambda: AUVEnv(config=config, task_type='path_following', scenario='beginner'),
        n_envs=4,
    )

    obs, infos = env.reset()

    for step in range(100):
        # 批量动作
        actions = np.random.uniform(-1, 1, (4, 3))
        actions[:, 0] = np.abs(actions[:, 0])  # 推力非负

        # Safe RL 核心: step 直接返回 costs
        obs, rewards, costs, dones, infos = env.step(actions)

        print(f"Step {step}: mean_reward={rewards.mean():.3f}, mean_cost={costs.mean():.3f}")

    # 获取回合统计
    stats = env.get_episode_statistics()
    print(f"\nEpisode stats: {stats}")

    env.close()


def example_algorithm_skeleton():
    """
    Safe RL 算法骨架

    展示如何组织代码结构，你需要填充具体的算法逻辑。
    """
    from gym_ocean import get_default_config, AUVEnv
    from gym_ocean.envs.wrappers import SafeVecEnv

    # ===== 1. 环境设置 =====
    config = get_default_config()
    config['sonar_mode'] = 'features'

    env = SafeVecEnv(
        env_fn=lambda: AUVEnv(config=config),
        n_envs=8,
    )

    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    # ===== 2. 你的网络/算法初始化 =====
    # policy = YourPolicy(obs_dim, action_dim)
    # cost_limit = 25.0  # 每回合 cost 预算
    # lagrangian_multiplier = 0.0

    # ===== 3. 训练循环 =====
    obs, _ = env.reset()
    total_timesteps = 100000
    rollout_length = 2048

    for update in range(total_timesteps // rollout_length):
        # 收集数据
        rollout_obs = []
        rollout_actions = []
        rollout_rewards = []
        rollout_costs = []  # Safe RL
        rollout_dones = []

        for _ in range(rollout_length // env.n_envs):
            # action = policy.get_action(obs)
            action = np.random.uniform(-1, 1, (env.n_envs, action_dim))

            next_obs, rewards, costs, dones, infos = env.step(action)

            rollout_obs.append(obs)
            rollout_actions.append(action)
            rollout_rewards.append(rewards)
            rollout_costs.append(costs)  # 收集 cost
            rollout_dones.append(dones)

            obs = next_obs

        # ===== 4. 你的算法更新逻辑 =====
        mean_cost = np.mean(rollout_costs)

        # PPO-Lagrangian 风格的更新:
        # 1. 计算 reward advantages
        # 2. 计算 cost advantages
        # 3. 更新策略: L = L_reward - lambda * L_cost
        # 4. 更新 lambda: lambda += lr * (mean_cost - cost_limit)

        # 打印统计
        stats = env.get_episode_statistics()
        if stats['n_episodes'] > 0:
            print(f"Update {update}: "
                  f"reward={stats['mean_episode_reward']:.1f}, "
                  f"cost={stats['mean_episode_cost']:.1f}")
            env.clear_episode_statistics()

    env.close()


# ============ 约束类型说明 ============
"""
gym_ocean 提供的约束类型 (info['constraints']):

1. collision - 碰撞约束
   - cost: 当距离 < safety_distance (默认 3m) 时产生
   - 进入 critical_distance (默认 1.5m) 时指数增长

2. energy - 能量约束
   - cost: 功率超过 max_power 或累计能量超过 budget

3. velocity - 速度约束
   - cost: 线速度超过 max_speed 或角速度超过限制

4. attitude - 姿态约束
   - cost: roll/pitch 超过限制角度

总 cost = collision_cost + energy_cost + velocity_cost + attitude_cost

约束阈值可通过 config 配置:
    config['safety_distance'] = 3.0
    config['max_speed'] = 3.0
    config['max_power'] = 200.0
    config['energy_budget'] = 50000.0
"""


if __name__ == '__main__':
    print("=== 单环境示例 ===")
    example_single_env()

    print("\n=== 向量化环境示例 ===")
    example_vec_env()
