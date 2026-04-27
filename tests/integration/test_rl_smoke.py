"""
RL 训练冒烟测试。

使用 SB3 PPO 对每个环境做超短训练（2048 步），验证：
1. 环境能被 DummyVecEnv 正常包装
2. 训练循环不崩溃、不产生 NaN
3. model.predict() 返回合法动作
4. 随机策略 baseline vs 训练后策略 的回报对比（informational）

标记 @pytest.mark.slow 以避免常规 CI 阻塞。
"""

import warnings

import numpy as np
import pytest

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv

    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False

import gym_ocean  # noqa: F401  触发环境注册

ALL_ENV_IDS = [
    "Ocean-PathFollowing-v0",
    "Ocean-Hover-v0",
    "Ocean-TrajectoryTracking-v0",
    "Ocean-Docking-v0",
    "Ocean-DataCollection-v0",
    "Ocean-TerrainFollowing-v0",
    "Ocean-TerrainFollowing-v2",
    "Ocean-TidalNav-v0",
    "Ocean-WaypointNav-v0",
    "Ocean-DepthTracking-v0",
    "Ocean-TargetTracking-v0",
]

TRAIN_TOTAL_TIMESTEPS = 2048
EVAL_EPISODES = 5
EVAL_MAX_STEPS = 200


def _evaluate_policy(env, model, n_episodes=EVAL_EPISODES, max_steps=EVAL_MAX_STEPS):
    """在环境上评估策略，返回每个 episode 的累计奖励列表。"""
    returns = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep + 1000)
        ep_reward = 0.0
        for _ in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(action)
            ep_reward += r
            if term or trunc:
                break
        returns.append(ep_reward)
    return returns


def _random_baseline(env, n_episodes=EVAL_EPISODES, max_steps=EVAL_MAX_STEPS):
    """随机策略 baseline 回报。"""
    returns = []
    for ep in range(n_episodes):
        env.reset(seed=ep + 2000)
        ep_reward = 0.0
        for _ in range(max_steps):
            action = env.action_space.sample()
            _, r, term, trunc, _ = env.step(action)
            ep_reward += r
            if term or trunc:
                break
        returns.append(ep_reward)
    return returns


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.skipif(not SB3_AVAILABLE, reason="stable-baselines3 未安装")
class TestRLSmoke:
    """SB3 PPO 短期训练冒烟测试。"""

    @pytest.mark.parametrize("env_id", ALL_ENV_IDS)
    def test_ppo_train_no_crash(self, env_id):
        """PPO 训练循环不崩溃。"""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            vec_env = make_vec_env(env_id, n_envs=1, seed=42)
            model = PPO(
                "MlpPolicy",
                vec_env,
                n_steps=256,
                batch_size=64,
                n_epochs=2,
                learning_rate=3e-4,
                verbose=0,
                seed=42,
            )
            model.learn(total_timesteps=TRAIN_TOTAL_TIMESTEPS)
            vec_env.close()

    @pytest.mark.parametrize("env_id", ALL_ENV_IDS)
    def test_ppo_predict_valid_action(self, env_id):
        """训练后 model.predict() 返回合法动作。"""
        import gymnasium as gym

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            vec_env = make_vec_env(env_id, n_envs=1, seed=42)
            model = PPO(
                "MlpPolicy",
                vec_env,
                n_steps=256,
                batch_size=64,
                n_epochs=2,
                verbose=0,
                seed=42,
            )
            model.learn(total_timesteps=TRAIN_TOTAL_TIMESTEPS)
            vec_env.close()

            env = gym.make(env_id)
            obs, _ = env.reset(seed=99)
            for _ in range(20):
                action, _ = model.predict(obs, deterministic=True)
                assert env.action_space.contains(action), (
                    f"Predicted action {action} 不在 action_space 内"
                )
                assert np.isfinite(action).all(), "Predicted action 包含 NaN/Inf"
                obs, _, term, trunc, _ = env.step(action)
                if term or trunc:
                    break
            env.close()

    @pytest.mark.parametrize("env_id", ALL_ENV_IDS)
    def test_ppo_vs_random_baseline(self, env_id):
        """
        对比 PPO 训练后 vs 随机策略 baseline（informational）。

        此测试仅打印结果，不做硬性断言（2048 步训练不足以保证超过随机）。
        仅断言训练后策略回报为有限值。
        """
        import gymnasium as gym

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            vec_env = make_vec_env(env_id, n_envs=1, seed=42)
            model = PPO(
                "MlpPolicy",
                vec_env,
                n_steps=256,
                batch_size=64,
                n_epochs=2,
                verbose=0,
                seed=42,
            )
            model.learn(total_timesteps=TRAIN_TOTAL_TIMESTEPS)
            vec_env.close()

            env = gym.make(env_id)

            random_returns = _random_baseline(env)
            ppo_returns = _evaluate_policy(env, model)

            random_mean = np.mean(random_returns)
            ppo_mean = np.mean(ppo_returns)
            name = env_id.replace("Ocean-", "").replace("-v0", "")
            improvement = ppo_mean - random_mean

            print(
                f"\n  [{name}] "
                f"Random={random_mean:.1f} | PPO={ppo_mean:.1f} | "
                f"Delta={improvement:+.1f}"
            )

            assert np.isfinite(ppo_mean), "PPO 回报包含 NaN/Inf"
            env.close()
