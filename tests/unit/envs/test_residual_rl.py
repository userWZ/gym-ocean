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
        action = env_no_pen.action_space.sample()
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


# ---------------------------------------------------------------------------
# Adaptive wrapper tests
# ---------------------------------------------------------------------------

class TestAdaptiveResidualRLWrapper:

    def test_wrap_adaptive_mode(self, terrain_env):
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        env = wrap_residual_rl(
            terrain_env, baseline_name='los_pid', mode='adaptive'
        )
        obs, info = env.reset(seed=42)

        assert obs is not None
        assert 'baseline_action' in info
        assert 'gate_value' in info

    def test_adaptive_action_space_equals_env(self, terrain_env):
        """Adaptive mode 策略输出完整动作 + 1 个 gate_raw。"""
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        env = wrap_residual_rl(terrain_env, mode='adaptive')
        assert env.action_space.shape[0] == terrain_env.action_space.shape[0] + 1
        np.testing.assert_array_equal(env.action_space.low[:-1], terrain_env.action_space.low)
        np.testing.assert_array_equal(env.action_space.high[:-1], terrain_env.action_space.high)
        assert env.action_space.low[-1] == pytest.approx(-1.0)
        assert env.action_space.high[-1] == pytest.approx(1.0)

    def test_adaptive_obs_augmentation(self, terrain_env):
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        orig_dim = terrain_env.observation_space.shape[0]
        act_dim = terrain_env.action_space.shape[0]

        env = wrap_residual_rl(terrain_env, mode='adaptive', augment_obs=True)
        assert env.observation_space.shape[0] == orig_dim + act_dim

    def test_adaptive_step_info_keys(self, terrain_env):
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        env = wrap_residual_rl(terrain_env, mode='adaptive')
        env.reset(seed=42)

        action = env.action_space.sample()
        _, _, _, _, info = env.step(action)

        assert 'baseline_action' in info
        assert 'rl_action' in info
        assert 'combined_action' in info
        assert 'gate_raw' in info
        assert 'gate_value' in info
        assert 'residual_action' in info
        assert 'residual_norm' in info

    def test_adaptive_gate_in_range(self, terrain_env):
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        env = wrap_residual_rl(terrain_env, mode='adaptive')
        env.reset(seed=42)

        for _ in range(10):
            action = env.action_space.sample()
            _, _, terminated, truncated, info = env.step(action)
            assert -1.0 <= info['gate_raw'] <= 1.0
            assert 0.0 <= info['gate_value'] <= 1.0
            if terminated or truncated:
                break

    def test_adaptive_low_gate_matches_baseline(self, terrain_env):
        """gate_raw=-1 时 gate 接近 0，执行动作应几乎等于 baseline。"""
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        env = wrap_residual_rl(terrain_env, mode='adaptive')
        env.reset(seed=42)

        action = np.concatenate([
            env.env.action_space.high,
            np.array([-1.0], dtype=np.float32),
        ]).astype(np.float32)
        _, _, _, _, info = env.step(action)

        np.testing.assert_allclose(
            info['combined_action'], info['baseline_action'], atol=2e-5
        )
        assert info['gate_value'] < 1e-4

    def test_adaptive_high_gate_matches_rl_action(self, terrain_env):
        """gate_raw=1 时 gate 接近 1，执行动作应几乎等于 RL 动作。"""
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        env = wrap_residual_rl(terrain_env, mode='adaptive')
        env.reset(seed=42)

        rl_action = env.env.action_space.high.astype(np.float32)
        action = np.concatenate([
            rl_action,
            np.array([1.0], dtype=np.float32),
        ]).astype(np.float32)
        _, _, _, _, info = env.step(action)

        np.testing.assert_allclose(info['combined_action'], rl_action, atol=1e-3)
        assert info['gate_value'] > 0.999

    def test_adaptive_gate_depends_on_policy_output(self, terrain_env):
        """同一初始化下，gate 应随 policy 输出的 gate_raw 改变。"""
        from gym_ocean.config import Config
        from gym_ocean.envs import TerrainFollowingEnv
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        env_low = wrap_residual_rl(terrain_env, mode='adaptive')
        env_low.reset(seed=42)
        action_low = np.concatenate([
            np.zeros(env_low.env.action_space.shape, dtype=np.float32),
            np.array([-1.0], dtype=np.float32),
        ])
        _, _, _, _, info_low = env_low.step(action_low)

        config = Config.from_yaml('terrain_following/curriculum/stage1_basic')
        env2 = TerrainFollowingEnv(env_config=config)
        env_high = wrap_residual_rl(env2, mode='adaptive')
        env_high.reset(seed=42)
        action_high = np.concatenate([
            np.zeros(env_high.env.action_space.shape, dtype=np.float32),
            np.array([1.0], dtype=np.float32),
        ])
        _, _, _, _, info_high = env_high.step(action_high)

        assert info_high['gate_value'] > info_low['gate_value']
        env_high.close()

    def test_adaptive_episode_stats(self, terrain_env):
        """Adaptive wrapper 在回合结束时应写入 gate 统计。"""
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        env = wrap_residual_rl(terrain_env, mode='adaptive')
        env.reset(seed=42)

        for _ in range(200):
            action = env.action_space.sample()
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

        if terminated or truncated:
            ep = info.get('episode', {})
            assert 'mean_gate_value' in ep
            assert 'max_gate_value' in ep
            assert 'mean_residual_norm' in ep

    def test_episode_info_not_overwritten(self, terrain_env):
        """wrapper 的 setdefault 不应覆盖 base_env 写入的 episode 数据。"""
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        env = wrap_residual_rl(terrain_env, mode='additive')
        env.reset(seed=42)

        for _ in range(2000):
            action = env.action_space.sample()
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

        if terminated or truncated:
            ep = info.get('episode', {})
            assert 'success' in ep, "base_env 的 success 字段不应被覆盖"
            assert 'steps' in ep or 'reward' in ep, \
                "base_env 的 episode 信息应保留"


# ---------------------------------------------------------------------------
# GatingNetwork tests
# ---------------------------------------------------------------------------

class TestGatingNetwork:

    def test_output_range(self):
        """GatingNetwork 输出应在 [0, 1]。"""
        torch = pytest.importorskip('torch')
        from gym_ocean.envs.wrappers.residual.gating import GatingNetwork

        gate = GatingNetwork(input_dim=10, hidden_dim=32, init_beta=-2.0)
        state = torch.randn(5, 10)
        values = gate(state)
        assert values.shape == (5, 1)
        assert (values >= 0.0).all()
        assert (values <= 1.0).all()

    def test_negative_beta_biases_low(self):
        """负的 init_beta 应使初始 gate 偏向 0（偏好基线）。"""
        torch = pytest.importorskip('torch')
        from gym_ocean.envs.wrappers.residual.gating import GatingNetwork

        gate = GatingNetwork(input_dim=10, init_beta=-3.0)
        state = torch.zeros(1, 10)
        g = gate(state).item()
        assert g < 0.2, f"负 beta 初始 gate 应偏低，实际 g={g:.3f}"

    def test_positive_beta_biases_high(self):
        """正的 init_beta 应使初始 gate 偏向 1。"""
        torch = pytest.importorskip('torch')
        from gym_ocean.envs.wrappers.residual.gating import GatingNetwork

        gate = GatingNetwork(input_dim=10, init_beta=3.0)
        state = torch.zeros(1, 10)
        g = gate(state).item()
        assert g > 0.8, f"正 beta 初始 gate 应偏高，实际 g={g:.3f}"

    def test_numpy_convenience(self):
        """get_gate_value 应返回标量 float。"""
        pytest.importorskip('torch')
        from gym_ocean.envs.wrappers.residual.gating import GatingNetwork

        gate = GatingNetwork(input_dim=5)
        val = gate.get_gate_value(np.zeros(5, dtype=np.float32))
        assert isinstance(val, float)
        assert 0.0 <= val <= 1.0


# ---------------------------------------------------------------------------
# AdaptiveResidualExtractor tests
# ---------------------------------------------------------------------------

class TestAdaptiveResidualExtractor:

    def test_features_dim(self):
        torch = pytest.importorskip('torch')
        from gym_ocean.envs.wrappers.residual.gating import (
            AdaptiveResidualExtractor,
        )

        obs_space = gym.spaces.Box(
            low=-np.ones(15), high=np.ones(15), dtype=np.float32
        )
        extractor = AdaptiveResidualExtractor(
            obs_space, baseline_action_dim=3, feature_dim=32
        )
        assert extractor.features_dim == 33  # 32 + 1 (gate)

    def test_forward_shape(self):
        torch = pytest.importorskip('torch')
        from gym_ocean.envs.wrappers.residual.gating import (
            AdaptiveResidualExtractor,
        )

        obs_space = gym.spaces.Box(
            low=-np.ones(20), high=np.ones(20), dtype=np.float32
        )
        extractor = AdaptiveResidualExtractor(
            obs_space, baseline_action_dim=3, feature_dim=64
        )
        batch = torch.randn(8, 20)
        out = extractor(batch)
        assert out.shape == (8, 65)  # 64 + 1

    def test_sb3_ppo_smoke(self):
        """AR-PPO action space 含 gate_raw，PPO 应能完成短训。"""
        torch = pytest.importorskip('torch')
        pytest.importorskip('stable_baselines3')
        from stable_baselines3 import PPO
        from gym_ocean.config import Config
        from gym_ocean.envs import PathFollowingEnv
        from gym_ocean.envs.wrappers.residual import wrap_residual_rl

        config = Config.from_yaml('path_following/curriculum/beginner')
        base_env = PathFollowingEnv(env_config=config)
        wrapped = wrap_residual_rl(
            base_env, baseline_name='pid', mode='adaptive', augment_obs=True
        )

        assert wrapped.action_space.shape[0] == base_env.action_space.shape[0] + 1
        model = PPO(
            'MlpPolicy',
            wrapped,
            n_steps=64,
            batch_size=32,
            n_epochs=2,
            policy_kwargs=dict(net_arch=dict(pi=[32], vf=[32])),
            seed=0,
        )
        model.learn(total_timesteps=128)

        obs, _ = wrapped.reset(seed=1)
        action, _ = model.predict(obs, deterministic=True)
        _, _, _, _, info = wrapped.step(action)
        assert 'gate_raw' in info
        assert 'gate_value' in info
        assert 0.0 <= info['gate_value'] <= 1.0
        wrapped.close()
