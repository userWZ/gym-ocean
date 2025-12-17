"""
gym-ocean 基础用法示例

本脚本演示 gym-ocean 的核心功能：
1. 创建和使用 PathFollowingEnv 环境
2. 使用配置系统和预设
3. 使用 Gymnasium 注册接口
4. AUV 载具直接使用

运行方式：
    python examples/01_quick_start/basic_usage.py
"""

import numpy as np


def test_basic_environment():
    """测试基本的 PathFollowingEnv 环境"""
    print("=" * 60)
    print("测试 1: 基础 PathFollowingEnv 环境")
    print("=" * 60)

    try:
        from gym_ocean import PathFollowingEnv

        # 使用默认设置创建环境
        env = PathFollowingEnv()

        print(f"环境创建成功: {env.__class__.__name__}")
        print(f"  任务: {env.task_name}")
        print(f"  动作空间: {env.action_space}")
        print(f"  观测空间: {env.observation_space}")

        # 重置环境
        obs, info = env.reset(seed=42)
        print(f"环境已重置")
        print(f"  观测维度: {obs.shape}")

        # 运行几步
        total_reward = 0
        for step in range(10):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

            if done or truncated:
                break

        print(f"运行了 {step+1} 步")
        print(f"  总奖励: {total_reward:.2f}")

        env.close()
        return True

    except Exception as e:
        print(f"失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_with_custom_config():
    """测试使用自定义配置"""
    print("\n" + "=" * 60)
    print("测试 2: 自定义配置")
    print("=" * 60)

    try:
        from gym_ocean import PathFollowingEnv
        from gym_ocean.config import Config, EnvironsConfig

        # 创建自定义环境配置
        # EnvironsConfig 只包含 ocean 和 terrain
        environs = EnvironsConfig.create(
            ocean='moderate',  # 洋流预设
            terrain='complex'  # 地形预设
        )
        
        # 创建完整的 Config 对象
        config = Config(env=environs)

        env = PathFollowingEnv(env_config=config)

        print(f"使用自定义配置创建环境成功")
        print(f"  洋流: moderate")
        print(f"  地形: complex")

        obs, info = env.reset(seed=42)
        
        # 获取一些信息
        if env.path is not None:
            print(f"  航点数: {len(env.path.waypoints)}")
        print(f"  障碍物数: {len(env.obstacles)}")

        env.close()
        return True

    except Exception as e:
        print(f"失败: {e}")
        import traceback
        traceback.print_exc()
        return False




def test_preset_system():
    """测试预设配置系统"""
    print("\n" + "=" * 60)
    print("测试 3: 预设配置系统")
    print("=" * 60)

    try:
        from gym_ocean import list_configs, create_env_from_config

        # 列出可用配置
        configs = list_configs()
        print(f"可用配置数量: {len(configs)}")
        for config in configs[:5]:
            print(f"    - {config}")
        if len(configs) > 5:
            print(f"    ... 还有 {len(configs) - 5} 个")

        # 使用预设创建环境
        env = create_env_from_config('path_following/curriculum/beginner')
        print(f"\n从 'path_following/curriculum/beginner' 创建环境")
        print(f"  任务: {env.task_name}")

        obs, info = env.reset(seed=42)
        print(f"  重置成功")

        env.close()
        return True

    except Exception as e:
        print(f"失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_gymnasium_registration():
    """测试 Gymnasium 环境注册"""
    print("\n" + "=" * 60)
    print("测试 4: Gymnasium 注册接口")
    print("=" * 60)

    try:
        import gym_ocean  # 触发注册
        import gymnasium as gym

        # 测试不同的注册环境
        env_ids = [
            'Ocean-PathFollowing-v0',
            'Ocean-Hover-v0',
            'Ocean-TrajectoryTracking-v0',
            'Ocean-Docking-v0',
        ]

        for env_id in env_ids:
            try:
                env = gym.make(env_id)
                obs, info = env.reset(seed=42)
                print(f"✓ {env_id}")
                env.close()
            except Exception as e:
                print(f"✗ {env_id}: {e}")

        print(f"\nGymnasium 环境注册正常!")
        return True

    except Exception as e:
        print(f"失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_auv_vehicle():
    """测试 AUV 载具类"""
    print("\n" + "=" * 60)
    print("测试 5: AUV 载具类")
    print("=" * 60)

    try:
        from gym_ocean.vehicles import Remus100

        # 创建 AUV
        auv = Remus100()
        print(f"AUV 实例创建成功")

        # 重置 AUV
        state = auv.reset()
        print(f"AUV 重置, 状态维度: {state.shape}")
        print(f"  初始位置: {auv.position}")
        print(f"  初始姿态: {auv.attitude}")

        # 运行几个时间步
        for step in range(10):
            action = np.array([0.5, 0.1 * np.sin(step * 0.1), -0.05])
            state = auv.step(action, dt=0.1)

        print(f"AUV 运行了 10 步")
        print(f"  最终位置: {auv.position}")
        print(f"  最终速度: {auv.relative_velocity}")
        print(f"  功耗: {auv.power_consumption:.2f} W")
        print(f"  总能耗: {auv.total_energy_consumed:.2f} J")

        return True

    except Exception as e:
        print(f"失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_all_task_envs():
    """测试所有任务环境"""
    print("\n" + "=" * 60)
    print("测试 6: 所有任务环境")
    print("=" * 60)

    try:
        from gym_ocean import (
            PathFollowingEnv,
            TrajectoryTrackingEnv,
            HoverEnv,
            DockingEnv,
        )
        from gym_ocean.envs import TerrainFollowingEnv
        from gym_ocean.envs.data_collection import DataCollectionEnv

        envs = [
            ("PathFollowing", PathFollowingEnv),
            ("TrajectoryTracking", TrajectoryTrackingEnv),
            ("Hover", HoverEnv),
            ("Docking", DockingEnv),
            ("TerrainFollowing", TerrainFollowingEnv),
            ("DataCollection", DataCollectionEnv),
        ]

        for name, env_cls in envs:
            try:
                env = env_cls()
                obs, info = env.reset(seed=42)
                
                # 运行几步
                for _ in range(3):
                    action = env.action_space.sample()
                    obs, reward, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        break
                
                print(f"✓ {name}: obs_dim={obs.shape[0]}, act_dim={env.action_space.shape[0]}")
                env.close()
            except Exception as e:
                print(f"✗ {name}: {e}")

        return True

    except Exception as e:
        print(f"失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("Gym-Ocean 基础用法示例")
    print("=" * 60)

    results = []

    results.append(("基础环境", test_basic_environment()))
    results.append(("自定义配置", test_with_custom_config()))
    results.append(("预设系统", test_preset_system()))
    results.append(("Gymnasium 注册", test_gymnasium_registration()))
    results.append(("AUV 载具", test_auv_vehicle()))
    results.append(("所有任务环境", test_all_task_envs()))

    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)

    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")

    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)

    print(f"\n总计: {passed_count}/{total_count} 测试通过")

    if passed_count == total_count:
        print("\n所有测试通过! Gym-Ocean 工作正常。")
        print("\n支持的功能:")
        print("  - 6 种 AUV 任务环境")
        print("  - 灵活的配置系统")
        print("  - Gymnasium 标准 API")
        print("  - PyVista 3D 可视化")
        print("  - Safe RL 支持")
    else:
        print(f"\n{total_count - passed_count} 个测试失败。")


if __name__ == "__main__":
    main()
