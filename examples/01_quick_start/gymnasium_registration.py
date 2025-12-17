"""
Gymnasium 注册环境用法演示

展示如何通过 Gymnasium 标准 API 使用 gym-ocean 环境。
"""

import gymnasium as gym
import numpy as np


def demo_basic_make():
    """基础 gym.make 用法"""
    print("=" * 60)
    print("1. 基础 gym.make 用法")
    print("=" * 60)
    
    # 导入 gym_ocean 以触发环境注册
    import gym_ocean
    
    # 创建环境
    env = gym.make('Ocean-PathFollowing-v0')
    
    print(f"环境: Ocean-PathFollowing-v0")
    print(f"观测空间: {env.observation_space}")
    print(f"动作空间: {env.action_space}")
    
    # 运行一个 episode
    obs, info = env.reset(seed=42)
    total_reward = 0
    
    for step in range(50):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if terminated or truncated:
            break
    
    print(f"运行 {step + 1} 步, 总奖励: {total_reward:.2f}")
    env.close()


def demo_all_envs():
    """列出所有可用的环境"""
    print("\n" + "=" * 60)
    print("2. 所有可用环境")
    print("=" * 60)
    
    import gym_ocean
    
    # 只列出实际注册且有效的环境
    env_ids = [
        # 任务环境
        'Ocean-PathFollowing-v0',
        'Ocean-TrajectoryTracking-v0', 
        'Ocean-Hover-v0',
        'Ocean-Docking-v0',
        'Ocean-DataCollection-v0',
        
        # 通用环境
        'AUV-v0',
    ]
    
    print("\n可用环境列表:")
    for env_id in env_ids:
        try:
            env = gym.make(env_id)
            obs_dim = env.observation_space.shape[0]
            act_dim = env.action_space.shape[0]
            print(f"  ✓ {env_id} (obs={obs_dim}, act={act_dim})")
            env.close()
        except Exception as e:
            print(f"  ✗ {env_id} - {e}")



def demo_with_render():
    """带渲染的环境"""
    print("\n" + "=" * 60)
    print("3. 带渲染的环境")
    print("=" * 60)
    
    import gym_ocean
    
    # rgb_array 模式 - 用于视频录制
    env = gym.make('Ocean-PathFollowing-v0', render_mode='rgb_array')
    obs, info = env.reset(seed=42)
    
    print("render_mode='rgb_array' 用于视频录制")
    
    # 收集帧
    frames = []
    for _ in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        frame = env.render()
        if frame is not None:
            frames.append(frame)
        if terminated or truncated:
            break
    
    print(f"收集了 {len(frames)} 帧")
    if frames:
        print(f"帧尺寸: {frames[0].shape}")
    
    env.close()


def demo_curriculum():
    """课程学习配置"""
    print("\n" + "=" * 60)
    print("4. 课程学习配置（难度递增）")
    print("=" * 60)
    
    from gym_ocean import create_env_from_config
    
    # 使用配置系统实现课程学习
    difficulties = [
        'path_following/curriculum/beginner',
        'path_following/curriculum/intermediate', 
        'path_following/curriculum/advanced',
        'path_following/curriculum/expert',
    ]
    
    print("\n课程学习配置:")
    for config_path in difficulties:
        try:
            env = create_env_from_config(config_path)
            obs, info = env.reset()
            
            # 获取一些环境信息
            n_waypoints = len(env.path.waypoints) if env.path else 'N/A'
            n_obstacles = len(env.obstacles)
            
            name = config_path.split('/')[-1]
            print(f"  ✓ {name:15s} - 航点: {n_waypoints}, 障碍物: {n_obstacles}")
            env.close()
        except Exception as e:
            print(f"  ✗ {config_path.split('/')[-1]:15s} - 错误: {e}")



def demo_vectorized():
    """向量化环境（并行）"""
    print("\n" + "=" * 60)
    print("5. 向量化环境")
    print("=" * 60)
    
    import gym_ocean
    from gymnasium.vector import SyncVectorEnv
    
    # 创建 4 个并行环境
    n_envs = 4
    
    def make_env():
        return gym.make('Ocean-PathFollowing-v0')
    
    # 同步向量化
    vec_env = SyncVectorEnv([make_env for _ in range(n_envs)])
    
    print(f"创建了 {n_envs} 个并行环境")
    print(f"观测空间: {vec_env.observation_space}")
    print(f"动作空间: {vec_env.action_space}")
    
    # 运行一步
    obs, info = vec_env.reset(seed=42)
    print(f"观测 shape: {obs.shape}")  # (n_envs, obs_dim)
    
    actions = vec_env.action_space.sample()
    obs, rewards, terminated, truncated, info = vec_env.step(actions)
    print(f"奖励: {rewards}")
    
    vec_env.close()
    print("✓ 向量化环境正常工作")


def demo_config_based():
    """使用配置创建环境"""
    print("\n" + "=" * 60)
    print("6. 使用配置创建环境")
    print("=" * 60)
    
    from gym_ocean import create_env_from_config, list_configs
    
    # 列出可用配置
    configs = list_configs()
    print(f"可用配置数: {len(configs)}")
    
    # 使用预设配置创建环境
    env = create_env_from_config('path_following/curriculum/beginner')
    obs, info = env.reset(seed=42)
    
    print(f"从 'path_following/curriculum/beginner' 创建环境")
    print(f"  观测维度: {obs.shape[0]}")
    print(f"  航点数: {len(env.path.waypoints) if env.path else 'N/A'}")
    
    env.close()
    print("✓ 配置系统正常工作")


def main():
    """运行所有演示"""
    print("\n" + "=" * 60)
    print("Gymnasium 注册环境用法演示")
    print("=" * 60)
    
    demo_basic_make()
    demo_all_envs()
    demo_with_render()
    demo_curriculum()
    demo_vectorized()
    demo_config_based()
    
    print("\n" + "=" * 60)
    print("✓ 所有演示完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()

