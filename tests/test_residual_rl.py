"""
Unit tests for Residual RL wrapper and baseline adapters.

Tests:
1. ResidualRLWrapper action composition
2. Observation augmentation
3. Baseline controller adapter interfaces
4. Episode-level residual statistics
5. Compatibility with different thrust modes
"""

import pytest
import numpy as np
import gymnasium as gym


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def terrain_env():
    """Create a basic TerrainFollowing environment."""
    from gym_ocean.config import Config
    from gym_ocean.envs import TerrainFollowingEnv

    config = Config.from_yaml('terrain_following/curriculum/stage1_basic')
    env = TerrainFollowingEnv(env_config=config)
    yield env
    env.close()


@pytest.fixture
def path_env():
    """Create a basic PathFollowing environment."""
    from gym_ocean.config import Config
    from gym_ocean.envs import PathFollowingEnv

    config = Config.from_yaml('path_following/curriculum/beginner')
    env = PathFollowingEnv(env_config=config)
    yield env
    env.close()


# ---------------------------------------------------------------------------
# Baseline adapter tests
# ---------------------------------------------------------------------------

class TestBaselineAdapters:

    def test_create_los_pid(self):
        from gym_ocean.envs.wrappers.residual import create_baseline_controller

        ctrl = create_baseline_controller('los_pid')
        assert ctrl is not None
        ctrl.reset()

    def test_create_pid(self):
        from gym_ocean.envs.wrappers.residual import create_baseline_controller

        ctrl = create_baseline_controller('pid')
        assert ctrl is not None
        ctrl.reset()

    def test_create_unknown_raises(self):
        from gym_ocean.envs.wrappers.residual import create_baseline_controller

        with pytest.raises(ValueError, match="Unknown baseline"):
            create_baseline_controller('unknown_controller')

    def test_los_pid_action_shape(self, terrain_env):
        from gym_ocean.envs.wrappers.residual import create_baseline_controller

        ctrl = create_baseline_controller('los_pid')
        terrain_env.reset(seed=42)
        ctrl.reset()
        action = ctrl.compute_action(terrain_env)
        assert action.shape == terrain_env.action_space.shape
        assert action.dtype == np.float32

    def test_pid_action_shape(self, path_env):
        from gym_ocean.envs.wrappers.residual import create_baseline_controller

        ctrl = create_baseline_controller('pid')
        path_env.reset(seed=42)
        ctrl.reset()
        action = ctrl.compute_action(path_env)
        assert action.shape == path_env.action_space.shape


# ---------------------------------------------------------------------------
# Wrapper tests
# ---------------------------------------------------------------------------

class TestResidualRLWrapper:

    def test_wrap_terrain_following(self, terrain_env):
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        env = wrap_residual_rl(terrain_env, baseline_name='los_pid', residual_scale=0.3)
        obs, info = env.reset(seed=42)

        assert obs is not None
        assert 'baseline_action' in info

    def test_action_space_shape(self, terrain_env):
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        env = wrap_residual_rl(terrain_env, baseline_name='los_pid')
        assert env.action_space.shape == terrain_env.action_space.shape

    def test_obs_augmentation(self, terrain_env):
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        orig_obs_dim = terrain_env.observation_space.shape[0]
        act_dim = terrain_env.action_space.shape[0]

        env = wrap_residual_rl(terrain_env, augment_obs=True)
        assert env.observation_space.shape[0] == orig_obs_dim + act_dim

        obs, _ = env.reset(seed=42)
        assert obs.shape[0] == orig_obs_dim + act_dim

    def test_obs_no_augmentation(self, terrain_env):
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        orig_obs_dim = terrain_env.observation_space.shape[0]
        env = wrap_residual_rl(terrain_env, augment_obs=False)
        assert env.observation_space.shape[0] == orig_obs_dim

    def test_zero_residual_equals_baseline(self, terrain_env):
        """With zero residual the combined action should equal the baseline."""
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        env = wrap_residual_rl(terrain_env, residual_scale=0.3)
        env.reset(seed=42)

        zero_residual = np.zeros(env.action_space.shape, dtype=np.float32)
        _, _, _, _, info = env.step(zero_residual)

        np.testing.assert_allclose(
            info['combined_action'], info['baseline_action'], atol=1e-6
        )
        assert info['residual_norm'] == pytest.approx(0.0)

    def test_residual_scale_limits_action(self, terrain_env):
        """Max residual should shift action by at most scale × range."""
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        scale = 0.2
        env = wrap_residual_rl(terrain_env, residual_scale=scale)
        env.reset(seed=42)

        max_residual = np.ones(env.action_space.shape, dtype=np.float32)
        _, _, _, _, info = env.step(max_residual)

        action_range = terrain_env.action_space.high - terrain_env.action_space.low
        max_shift = scale * action_range
        diff = np.abs(info['combined_action'] - info['baseline_action'])
        assert np.all(diff <= max_shift + 1e-6)

    def test_step_returns_correct_info_keys(self, terrain_env):
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        env = wrap_residual_rl(terrain_env)
        env.reset(seed=42)

        action = env.action_space.sample()
        _, _, _, _, info = env.step(action)

        assert 'baseline_action' in info
        assert 'residual_action' in info
        assert 'combined_action' in info
        assert 'residual_norm' in info
        assert 'residual_scale' in info
        assert 'baseline_info' in info

    def test_residual_penalty(self, terrain_env):
        """Positive residual_penalty should reduce reward."""
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        env_no_pen = wrap_residual_rl(terrain_env, residual_penalty=0.0)
        env_no_pen.reset(seed=42)
        action = np.array([0.5, 0.5], dtype=np.float32)
        _, r_no, _, _, _ = env_no_pen.step(action)

        # Re-create from scratch for fair comparison
        from gym_ocean.config import Config
        from gym_ocean.envs import TerrainFollowingEnv
        config = Config.from_yaml('terrain_following/curriculum/stage1_basic')
        env2 = TerrainFollowingEnv(env_config=config)
        env_pen = wrap_residual_rl(env2, residual_penalty=0.1)
        env_pen.reset(seed=42)
        _, r_pen, _, _, _ = env_pen.step(action)

        assert r_pen < r_no

    def test_multi_step_episode(self, terrain_env):
        """Run a short episode and check episode-level stats."""
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        env = wrap_residual_rl(terrain_env, residual_scale=0.3)
        obs, _ = env.reset(seed=42)

        for _ in range(50):
            action = env.action_space.sample() * 0.1  # small residual
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

        # If episode ended, check stats
        if terminated or truncated:
            assert 'mean_residual_norm' in info.get('episode', {})
            assert 'residual_active_ratio' in info.get('episode', {})
