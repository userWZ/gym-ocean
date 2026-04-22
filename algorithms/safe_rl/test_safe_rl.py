#!/usr/bin/env python3
"""
Safe RL 环境和算法快速验证脚本。

运行方式:
    python3 algorithms/safe_rl/test_safe_rl.py

验证内容:
1. TerrainFollowingEnv + SafeRLWrapper 是否正常创建和返回 terrain cost
2. TDC-LPPO 是否能完成短训练
3. CACRL Manager 是否使用新的五阶段地形安全课程
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def make_stage1_safe_env(seed=42):
    from gym_ocean.config import Config
    from gym_ocean.envs import TerrainFollowingEnv
    from gym_ocean.envs.wrappers import SafeRLWrapper

    config = Config.from_yaml('terrain_following/safe_rl/stage1_basic')
    env = TerrainFollowingEnv(env_config=config)
    env = SafeRLWrapper(env, cost_limit=80.0)
    env.reset(seed=seed)
    return env


def test_safe_env():
    """测试地形 Safe RL wrapper。"""
    print("\n" + "=" * 60)
    print("测试 1: TerrainFollowingEnv + SafeRLWrapper")
    print("=" * 60)

    try:
        env = make_stage1_safe_env(seed=42)
        print("  环境创建成功")
        print(f"  观测空间: {env.observation_space}")
        print(f"  动作空间: {env.action_space}")
    except Exception as exc:
        print(f"  环境创建失败: {exc}")
        return False

    costs = []
    clearances = []
    try:
        for _ in range(10):
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            if 'cost' not in info:
                print("  step info 未返回 cost")
                return False
            costs.append(float(info['cost']))
            clearances.append(float(info.get('constraint', {}).get('clearance', 0.0)))
            if terminated or truncated:
                env.reset()
    finally:
        env.close()

    print("  10 步运行成功")
    print(f"  Cost 范围: [{min(costs):.4f}, {max(costs):.4f}]")
    print(f"  Clearance 范围: [{min(clearances):.2f}m, {max(clearances):.2f}m]")
    return True


def test_tdc_lppo():
    """测试 TDC-LPPO 短训练。"""
    print("\n" + "=" * 60)
    print("测试 2: TDC-LPPO 短训练")
    print("=" * 60)

    from stable_baselines3.common.vec_env import DummyVecEnv

    from algorithms.safe_rl.algorithms import TDCLPPO

    try:
        vec_env = DummyVecEnv([lambda: make_stage1_safe_env(seed=42)])
        model = TDCLPPO(
            'MlpPolicy',
            vec_env,
            cost_limit=80.0,
            n_steps=128,
            batch_size=64,
            n_epochs=1,
            verbose=0,
            seed=42,
        )
        model.learn(total_timesteps=256, progress_bar=False)
        print("  训练完成")
        print(f"  lambda: {model.last_stats.get('lambda', 0.0):.4f}")
        print(f"  episode_cost: {model.last_stats.get('episode_cost', 0.0):.4f}")
        print(f"  cost_value_loss: {model.last_stats.get('cost_value_loss', 0.0):.4f}")
    except Exception as exc:
        print(f"  TDC-LPPO 短训练失败: {exc}")
        return False
    finally:
        try:
            vec_env.close()
        except Exception:
            pass

    return True


def test_cacrl_manager():
    """测试 CACRL 课程管理器。"""
    print("\n" + "=" * 60)
    print("测试 3: CACRL 课程管理器")
    print("=" * 60)

    from algorithms.safe_rl.curriculum import CACRLManager, DEFAULT_CACRL_STAGES

    manager = CACRLManager(stages=DEFAULT_CACRL_STAGES, verbose=0)
    config = manager.get_current_config()
    stage_paths = [stage.terrain_config for stage in DEFAULT_CACRL_STAGES]

    expected = [
        'terrain_following/safe_rl/stage1_basic',
        'terrain_following/safe_rl/stage2_slope',
        'terrain_following/safe_rl/stage3_rocky',
        'terrain_following/safe_rl/stage4_complex',
        'terrain_following/safe_rl/stage5_full',
    ]
    if stage_paths != expected:
        print(f"  CACRL 阶段路径不匹配: {stage_paths}")
        return False

    print("  CACRL 五阶段配置正确")
    print(f"  当前阶段: {config['stage_name']}")
    print(f"  terrain_config: {config['terrain_config']}")
    print(f"  cost_limit: {config['cost_limit']}")

    if not manager.should_advance(
        success_rate=0.95,
        constraint_satisfaction_rate=0.98,
        episodes=20,
    ):
        print("  达标评估未触发进阶")
        return False

    return True


def test_all():
    """运行所有快速验证。"""
    print("\n" + "=" * 60)
    print("Safe RL 快速验证")
    print("=" * 60)

    results = {
        'safe_env': test_safe_env(),
        'tdc_lppo': test_tdc_lppo(),
        'cacrl_manager': test_cacrl_manager(),
    }

    print("\n" + "=" * 60)
    print("测试汇总")
    print("=" * 60)

    all_passed = True
    for name, passed in results.items():
        status = "通过" if passed else "失败"
        print(f"  {name}: {status}")
        all_passed = all_passed and passed

    print("\n全部通过，可以开始实验。" if all_passed else "\n存在失败项，请先修复。")
    return all_passed


if __name__ == '__main__':
    success = test_all()
    sys.exit(0 if success else 1)
