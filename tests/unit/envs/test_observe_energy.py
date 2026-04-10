"""能量观测开关测试。"""

import pytest


class TestObserveEnergy:
    """验证 observe_energy 对 observation 的影响。"""

    @pytest.mark.unit
    def test_path_following_observe_energy_adds_three_dims(self):
        from gym_ocean.config import Config
        from gym_ocean.envs import PathFollowingEnv

        config_off = Config(task='path_following', observe_energy=False, energy_enabled=True)
        config_on = Config(task='path_following', observe_energy=True, energy_enabled=True)

        env_off = PathFollowingEnv(env_config=config_off)
        env_on = PathFollowingEnv(env_config=config_on)

        try:
            obs_off, _ = env_off.reset(seed=0)
            obs_on, _ = env_on.reset(seed=0)

            assert obs_off.shape == env_off.observation_space.shape
            assert obs_on.shape == env_on.observation_space.shape
            assert env_on.observation_space.shape[0] == env_off.observation_space.shape[0] + 3
        finally:
            env_off.close()
            env_on.close()

    @pytest.mark.unit
    def test_hover_observe_energy_can_disable_energy_obs(self):
        from gym_ocean.config import Config
        from gym_ocean.envs import HoverEnv

        config_off = Config(task='hover', observe_energy=False, energy_enabled=True)
        config_on = Config(task='hover', observe_energy=True, energy_enabled=True)

        env_off = HoverEnv(env_config=config_off)
        env_on = HoverEnv(env_config=config_on)

        try:
            obs_off, _ = env_off.reset(seed=0)
            obs_on, _ = env_on.reset(seed=0)

            assert obs_off.shape == env_off.observation_space.shape
            assert obs_on.shape == env_on.observation_space.shape
            assert env_on.observation_space.shape[0] == env_off.observation_space.shape[0] + 3
        finally:
            env_off.close()
            env_on.close()

    @pytest.mark.unit
    def test_observe_energy_without_monitor_does_not_expand_obs(self):
        from gym_ocean.config import Config
        from gym_ocean.envs import PathFollowingEnv

        config = Config(task='path_following', observe_energy=True, energy_enabled=False)
        env = PathFollowingEnv(env_config=config)

        try:
            obs, _ = env.reset(seed=0)

            assert obs.shape == env.observation_space.shape
            assert env.energy_monitor is None
        finally:
            env.close()
