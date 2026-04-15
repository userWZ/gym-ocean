"""TargetTrackingEnv 单元测试。"""

import gymnasium as gym
import numpy as np
import pytest


class TestTargetTrackingEnv:
    """动态目标追踪环境测试。"""

    @pytest.fixture
    def env(self):
        from gym_ocean.envs import TargetTrackingEnv

        env = TargetTrackingEnv(render_mode=None)
        yield env
        env.close()

    @pytest.mark.unit
    def test_creation(self, env):
        assert env is not None
        assert env.task_name == 'target_tracking'

    @pytest.mark.unit
    def test_reset(self, env):
        obs, info = env.reset(seed=42)

        assert isinstance(obs, np.ndarray)
        assert env.observation_space.contains(obs)
        assert info['task']['task_name'] == 'target_tracking'

    @pytest.mark.unit
    def test_step(self, env):
        env.reset(seed=42)

        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        assert isinstance(obs, np.ndarray)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert 'reward_terms' in info

    @pytest.mark.unit
    def test_target_state_initialized(self, env):
        env.reset(seed=42)

        assert np.isfinite(env._target_position).all()
        assert np.isfinite(env._target_velocity).all()

    @pytest.mark.unit
    def test_target_moves_after_step(self, env):
        env.reset(seed=42)
        target_before = env._target_position.copy()

        env.step(env.action_space.sample())

        assert not np.allclose(target_before, env._target_position)

    @pytest.mark.unit
    def test_gymnasium_registration(self):
        env = gym.make('Ocean-TargetTracking-v0')
        assert env is not None
        env.close()
