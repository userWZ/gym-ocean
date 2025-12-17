"""
gym-ocean 环境创建指南

本脚本演示 gym-ocean 的三种推荐环境创建方式：

1. Gymnasium 标准接口: gym.make('Ocean-{Task}-v0')
   - 用途：标准 RL 训练管线、与 Stable-Baselines3 等库集成
   - 特点：符合 Gymnasium 规范，易于与其他工具集成

2. 直接实例化任务类: PathFollowingEnv()
   - 用途：快速测试、调试、探索环境行为
   - 特点：简洁，零配置即可运行

3. YAML 配置加载: Config.from_yaml('path_following/curriculum/beginner')
   - 用途：自定义场景、课程学习、实验配置管理
   - 特点：配置与代码分离，易于复现和版本控制

运行方式：
    python examples/01_quick_start/env_creation_guide.py
"""

import numpy as np


def demo_gymnasium_make():
    """方式 1: Gymnasium 标准接口（推荐用于 RL 训练）"""
    print("=" * 60)
    print("方式 1: Gymnasium 标准接口")
    print("=" * 60)
    print("用法: gym.make('Ocean-PathFollowing-v0')")
    print("推荐场景: RL 训练、与 SB3 等库集成")
    print("-" * 60)

    try:
        import gymnasium as gym
        import gym_ocean  # noqa: F401  触发环境注册

        # 创建环境
        env = gym.make('Ocean-PathFollowing-v0')

        print(f"环境创建成功!")
        print(f"  动作空间: {env.action_space}")
        print(f"  观测空间: {env.observation_space}")

        # 简单测试
        obs, info = env.reset(seed=42)
        for step in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

        print(f"  测试运行: {step + 1} 步 ✓")
        env.close()
        return True

    except Exception as e:
        print(f"失败: {e}")
        return False


def demo_direct_instantiation():
    """方式 2: 直接实例化任务类（推荐用于快速测试）"""
    print("\n" + "=" * 60)
    print("方式 2: 直接实例化任务类")
    print("=" * 60)
    print("用法: PathFollowingEnv()")
    print("推荐场景: 快速测试、调试、探索环境行为")
    print("-" * 60)

    try:
        from gym_ocean import PathFollowingEnv

        # 零配置创建环境
        env = PathFollowingEnv()

        print(f"环境创建成功!")
        print(f"  任务: {env.task_name}")
        print(f"  推力模式: {env.thrust_mode}")

        # 简单测试
        obs, info = env.reset(seed=42)
        for step in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

        print(f"  测试运行: {step + 1} 步 ✓")
        env.close()
        return True

    except Exception as e:
        print(f"失败: {e}")
        return False


def demo_yaml_config():
    """方式 3: YAML 配置加载（推荐用于自定义场景）"""
    print("\n" + "=" * 60)
    print("方式 3: YAML 配置加载")
    print("=" * 60)
    print("用法: Config.from_yaml('path_following/curriculum/beginner')")
    print("推荐场景: 自定义场景、课程学习、实验配置管理")
    print("-" * 60)

    try:
        from gym_ocean import PathFollowingEnv
        from gym_ocean.config import Config

        # 从 YAML 预设加载配置
        config = Config.from_yaml('path_following/curriculum/beginner')
        env = PathFollowingEnv(env_config=config)

        print(f"环境创建成功!")
        print(f"  配置预设: path_following/curriculum/beginner")
        print(f"  最大步数: {config.max_steps}")
        print(f"  仿真步长: {config.step_size}s")

        # 简单测试
        obs, info = env.reset(seed=42)
        for step in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

        print(f"  测试运行: {step + 1} 步 ✓")
        env.close()
        return True

    except Exception as e:
        print(f"失败: {e}")
        return False


def demo_programmatic_config():
    """方式 3b: 编程式配置（高级用法）"""
    print("\n" + "=" * 60)
    print("方式 3b: 编程式配置（高级用法）")
    print("=" * 60)
    print("用法: Config(env=EnvironsConfig.create(...))")
    print("推荐场景: 需要动态生成配置、参数扫描实验")
    print("-" * 60)

    try:
        from gym_ocean import PathFollowingEnv
        from gym_ocean.config import Config, EnvironsConfig

        # 编程式创建配置
        environs = EnvironsConfig.create(
            ocean='moderate',   # 洋流预设: calm/moderate/strong
            terrain='complex'   # 地形预设: flat/slope/complex
        )

        config = Config(
            env=environs,
            max_steps=2000,
            step_size=0.1,
            thrust_mode='manual'
        )

        env = PathFollowingEnv(env_config=config)

        print(f"环境创建成功!")
        print(f"  洋流: moderate")
        print(f"  地形: complex")
        print(f"  最大步数: {config.max_steps}")

        # 简单测试
        obs, info = env.reset(seed=42)
        for step in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

        print(f"  测试运行: {step + 1} 步 ✓")
        env.close()
        return True

    except Exception as e:
        print(f"失败: {e}")
        return False


def demo_all_environments():
    """展示所有可用的任务环境"""
    print("\n" + "=" * 60)
    print("所有已注册的 Gymnasium 环境")
    print("=" * 60)

    try:
        import gymnasium as gym
        import gym_ocean  # noqa: F401

        env_ids = [
            'Ocean-PathFollowing-v0',
            'Ocean-Hover-v0',
            'Ocean-TrajectoryTracking-v0',
            'Ocean-Docking-v0',
            'Ocean-DataCollection-v0',
            'Ocean-TerrainFollowing-v0',
        ]

        for env_id in env_ids:
            try:
                env = gym.make(env_id)
                obs_dim = env.observation_space.shape[0]
                act_dim = env.action_space.shape[0]
                print(f"  ✓ {env_id:<30} obs={obs_dim}, act={act_dim}")
                env.close()
            except Exception as e:
                print(f"  ✗ {env_id:<30} {e}")

        return True

    except Exception as e:
        print(f"失败: {e}")
        return False


def demo_list_configs():
    """列出所有可用的配置预设"""
    print("\n" + "=" * 60)
    print("可用配置预设")
    print("=" * 60)

    try:
        from gym_ocean.config import list_configs

        configs = list_configs()
        print(f"共 {len(configs)} 个配置预设:")
        for config in configs[:12]:
            print(f"  - {config}")
        if len(configs) > 12:
            print(f"  ... 还有 {len(configs) - 12} 个")

        return True

    except Exception as e:
        print(f"失败: {e}")
        return False


def main():
    """运行所有演示"""
    print("\n" + "=" * 60)
    print("Gym-Ocean 环境创建指南")
    print("=" * 60)
    print("\n三种推荐的环境创建方式：")
    print("  1. gym.make('Ocean-PathFollowing-v0')  # Gymnasium 标准")
    print("  2. PathFollowingEnv()                  # 直接实例化")
    print("  3. Config.from_yaml('...')             # YAML 配置")

    results = []

    results.append(("Gymnasium 标准接口", demo_gymnasium_make()))
    results.append(("直接实例化", demo_direct_instantiation()))
    results.append(("YAML 配置", demo_yaml_config()))
    results.append(("编程式配置", demo_programmatic_config()))
    results.append(("所有环境", demo_all_environments()))
    results.append(("配置预设", demo_list_configs()))

    # 总结
    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)

    for name, passed in results:
        status = "✓" if passed else "✗"
        print(f"{status} {name}")

    passed_count = sum(1 for _, passed in results if passed)
    print(f"\n{passed_count}/{len(results)} 演示通过")


if __name__ == "__main__":
    main()
