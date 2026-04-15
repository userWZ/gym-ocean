"""能量观测开关测试：由 energy_enabled 统一控制。"""

import pytest


class TestObserveEnergy:
    """验证 energy_enabled 对 observation 的影响。"""

    @pytest.mark.unit
    def test_energy_enabled_adds_three_dims(self):
        from gym_ocean.config import Config
        from gym_ocean.envs import PathFollowingEnv

        config_off = Config(task='path_following', energy_enabled=False)
        config_on = Config(task='path_following', energy_enabled=True)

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
    def test_hover_energy_enabled_adds_three_dims(self):
        from gym_ocean.config import Config
        from gym_ocean.envs import HoverEnv

        config_off = Config(task='hover', energy_enabled=False)
        config_on = Config(task='hover', energy_enabled=True)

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
    def test_energy_disabled_no_monitor(self):
        from gym_ocean.config import Config
        from gym_ocean.envs import PathFollowingEnv

        config = Config(task='path_following', energy_enabled=False)
        env = PathFollowingEnv(env_config=config)

        try:
            obs, _ = env.reset(seed=0)
            assert obs.shape == env.observation_space.shape
            assert env.energy_monitor is None
        finally:
            env.close()
