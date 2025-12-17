"""
Safe RL 功能演示

展示如何使用 SafeRLWrapper 进行安全约束的强化学习。
"""

import numpy as np


def demo_safe_rl_wrapper():
    """演示 SafeRLWrapper 的基本用法"""
    print("=" * 60)
    print("1. SafeRLWrapper 基本用法")
    print("=" * 60)
    
    from gym_ocean import PathFollowingEnv
    from gym_ocean.envs.wrappers import SafeRLWrapper
    
    # 创建基础环境
    base_env = PathFollowingEnv()
    
    # 用 SafeRLWrapper 包装，添加约束成本
    # SafeRLWrapper 会使用环境的 _compute_cost 方法计算成本
    env = SafeRLWrapper(
        base_env,
        cost_limit=25.0,  # 每个 episode 的成本限制
    )
    
    print(f"基础环境: {base_env.__class__.__name__}")
    print(f"成本限制: {env.cost_limit}")
    
    # 重置并运行
    obs, info = env.reset(seed=42)
    
    total_reward = 0
    
    for step in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        
        if step % 20 == 0:
            episode_cost = info.get('episode_cost', 0)
            print(f"  Step {step}: 累计奖励={total_reward:.2f}, 累计成本={episode_cost:.2f}")
        
        if terminated or truncated:
            break
    
    episode_cost = info.get('episode_cost', 0)
    print(f"\n最终统计:")
    print(f"  总奖励: {total_reward:.2f}")
    print(f"  总成本: {episode_cost:.2f}")
    print(f"  成本是否超限: {'是' if episode_cost > env.cost_limit else '否'}")
    
    env.close()
    print("✓ SafeRLWrapper 测试通过")


def demo_wrap_helper():
    """演示 wrap_safe_rl 辅助函数"""
    print("\n" + "=" * 60)
    print("2. wrap_safe_rl 辅助函数")
    print("=" * 60)
    
    from gym_ocean import PathFollowingEnv
    from gym_ocean.envs.wrappers import wrap_safe_rl
    
    # 使用便捷函数包装环境
    base_env = PathFollowingEnv()
    env = wrap_safe_rl(base_env, cost_limit=50.0)
    
    print(f"使用 wrap_safe_rl() 包装环境")
    print(f"成本限制: {env.cost_limit}")
    
    # 验证可以正常运行
    obs, info = env.reset(seed=42)
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    
    print(f"Step 信息: cost={info.get('cost', 0):.4f}")
    env.close()
    print("✓ wrap_safe_rl 测试通过")


def demo_cost_info():
    """演示成本信息获取"""
    print("\n" + "=" * 60)
    print("3. 成本信息获取")
    print("=" * 60)
    
    from gym_ocean import PathFollowingEnv
    from gym_ocean.envs.wrappers import SafeRLWrapper
    
    # 创建环境
    base_env = PathFollowingEnv()
    env = SafeRLWrapper(base_env, cost_limit=100.0)
    
    obs, info = env.reset(seed=42)
    
    print("运行 50 步并获取成本信息...")
    
    for step in range(50):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        if terminated or truncated:
            break
    
    # 获取成本信息
    cost_info = env.get_cost_info()
    
    print(f"\n成本信息 (共 {step + 1} 步):")
    print(f"  累计成本: {cost_info['episode_cost']:.4f}")
    print(f"  成本限制: {cost_info['cost_limit']:.1f}")
    print(f"  是否超限: {cost_info['cost_limit_exceeded']}")
    print(f"  步数: {cost_info['step_count']}")
    
    # 检查最后一步的成本分解
    if 'costs' in info:
        print(f"\n最后一步的成本分解:")
        for name, value in info['costs'].items():
            print(f"    {name}: {value:.4f}")
    
    env.close()
    print("✓ 成本信息获取测试通过")


def demo_safe_rl_training_setup():
    """演示 Safe RL 训练设置"""
    print("\n" + "=" * 60)
    print("4. Safe RL 训练设置 (概念演示)")
    print("=" * 60)
    
    print("""
Safe RL 训练的典型设置：

1. 使用 SafeRLWrapper 包装环境:
   ```python
   from gym_ocean import PathFollowingEnv
   from gym_ocean.envs.wrappers import SafeRLWrapper
   
   base_env = PathFollowingEnv()
   env = SafeRLWrapper(base_env, cost_limit=25.0)
   ```

2. SafeRLWrapper 信息字段:
   - info['cost']: 当前步的成本
   - info['costs']: 成本分解 (collision, velocity, attitude 等)
   - info['episode_cost']: 累计成本
   - info['cost_limit']: 成本限制
   - info['cost_limit_exceeded']: 是否超限

3. 使用支持约束的 RL 算法 (如 OmniSafe):
   ```python
   from omnisafe.agents import PPOLag
   
   agent = PPOLag(env_id='your-env-id', custom_cfgs={
       'cost_limit': 25.0,
       'lagrangian_multiplier_init': 0.001,
   })
   agent.learn()
   ```

4. 监控训练曲线:
   - 累计奖励
   - 累计成本
   - 约束满足率
   - 拉格朗日乘子
""")
    print("✓ 训练设置介绍完成")


def main():
    """运行所有演示"""
    print("\n" + "=" * 60)
    print("Safe RL 功能演示")
    print("=" * 60)
    
    demo_safe_rl_wrapper()
    demo_wrap_helper()
    demo_cost_info()
    demo_safe_rl_training_setup()
    
    print("\n" + "=" * 60)
    print("✓ Safe RL 演示完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
