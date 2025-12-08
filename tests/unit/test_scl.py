"""
Unit tests for Safe Curriculum Learning (SCL) components.
"""

import pytest
import numpy as np
from pathlib import Path
import tempfile
import yaml

from gym_ocean.algorithms.safe_curriculum import (
    ProgressiveConstraintTightening,
    AdaptiveTighteningRate,
    SCLWrapper,
    SCLConfig,
    PCTConfig,
    ATRConfig,
)


class TestPCTConfig:
    """Tests for PCT configuration."""

    def test_default_config(self):
        """Test default PCT configuration."""
        config = PCTConfig()
        assert config.decay_type == 'quadratic'
        assert 'collision' in config.d_init
        assert 'velocity' in config.d_init
        assert 'attitude' in config.d_init

    def test_custom_config(self):
        """Test custom PCT configuration."""
        config = PCTConfig(
            d_init={'collision': 0.3, 'velocity': 0.3},
            d_final={'collision': 0.0, 'velocity': 0.01},
            decay_type='linear',
        )
        assert config.d_init['collision'] == 0.3
        assert config.d_final['velocity'] == 0.01
        assert config.decay_type == 'linear'

    def test_invalid_decay_type(self):
        """Test that invalid decay type raises error."""
        with pytest.raises(ValueError):
            PCTConfig(decay_type='invalid')


class TestProgressiveConstraintTightening:
    """Tests for Progressive Constraint Tightening."""

    @pytest.fixture
    def pct(self):
        """Create a PCT instance for testing."""
        config = PCTConfig(
            d_init={'collision': 0.20, 'velocity': 0.20, 'attitude': 0.20},
            d_final={'collision': 0.00, 'velocity': 0.02, 'attitude': 0.02},
            decay_type='quadratic',
        )
        return ProgressiveConstraintTightening(config, total_steps=1_000_000)

    def test_initialization(self, pct):
        """Test PCT initialization."""
        assert pct.n_constraints == 3
        assert 'collision' in pct.constraint_names
        assert pct.total_steps == 1_000_000

    def test_threshold_at_start(self, pct):
        """Test threshold at step 0 equals d_init."""
        threshold = pct.get_threshold(0)
        np.testing.assert_array_almost_equal(threshold, [0.20, 0.20, 0.20])

    def test_threshold_at_end(self, pct):
        """Test threshold at final step equals d_final."""
        threshold = pct.get_threshold(1_000_000)
        np.testing.assert_array_almost_equal(threshold, [0.00, 0.02, 0.02])

    def test_threshold_monotonic_decrease(self, pct):
        """Test that thresholds decrease monotonically."""
        steps = [0, 100_000, 300_000, 500_000, 700_000, 1_000_000]
        thresholds = [pct.get_threshold(s) for s in steps]

        for i in range(len(thresholds) - 1):
            assert np.all(thresholds[i] >= thresholds[i + 1]), \
                f"Threshold should decrease: {thresholds[i]} -> {thresholds[i+1]}"

    def test_alpha_at_boundaries(self, pct):
        """Test alpha values at boundaries."""
        assert pct.compute_alpha(0) == 1.0
        assert pct.compute_alpha(1_000_000) == 0.0

    def test_alpha_in_range(self, pct):
        """Test alpha stays in [0, 1]."""
        for step in range(0, 1_000_001, 100_000):
            alpha = pct.compute_alpha(step)
            assert 0.0 <= alpha <= 1.0

    def test_threshold_dict(self, pct):
        """Test get_threshold_dict returns correct format."""
        threshold_dict = pct.get_threshold_dict(500_000)
        assert isinstance(threshold_dict, dict)
        assert 'collision' in threshold_dict
        assert 'velocity' in threshold_dict
        assert 'attitude' in threshold_dict

    def test_rate_multiplier(self, pct):
        """Test rate multiplier affects threshold."""
        # With rate=2.0, we should reach final threshold faster
        threshold_normal = pct.get_threshold(500_000, rate_multiplier=1.0)
        threshold_fast = pct.get_threshold(500_000, rate_multiplier=2.0)

        # Fast should be closer to final (lower) than normal
        assert np.all(threshold_fast <= threshold_normal)

    def test_decay_functions(self):
        """Test different decay functions."""
        decay_types = ['linear', 'quadratic', 'exponential', 'cosine']

        for decay_type in decay_types:
            config = PCTConfig(
                d_init={'collision': 0.20},
                d_final={'collision': 0.00},
                decay_type=decay_type,
            )
            pct = ProgressiveConstraintTightening(config, total_steps=1000)

            # All should start at d_init and end at d_final
            assert pct.get_threshold(0)[0] == pytest.approx(0.20, rel=1e-5)
            # Use absolute tolerance for values close to 0
            assert pct.get_threshold(1000)[0] == pytest.approx(0.00, abs=0.01)


class TestATRConfig:
    """Tests for ATR configuration."""

    def test_default_config(self):
        """Test default ATR configuration."""
        config = ATRConfig()
        assert config.enabled == True
        assert config.base_rate == 1.0
        assert config.speedup_threshold == 0.95
        assert config.slowdown_threshold == 0.50

    def test_invalid_thresholds(self):
        """Test that invalid thresholds raise error."""
        with pytest.raises(ValueError):
            ATRConfig(speedup_threshold=0.3, slowdown_threshold=0.5)

    def test_invalid_rate_limits(self):
        """Test that invalid rate limits raise error."""
        with pytest.raises(ValueError):
            ATRConfig(min_rate=3.0, max_rate=1.0)


class TestAdaptiveTighteningRate:
    """Tests for Adaptive Tightening Rate."""

    @pytest.fixture
    def atr(self):
        """Create an ATR instance for testing."""
        config = ATRConfig(
            speedup_threshold=0.95,
            slowdown_threshold=0.50,
            speedup_factor=1.5,
            slowdown_factor=0.5,
        )
        return AdaptiveTighteningRate(config)

    def test_initialization(self, atr):
        """Test ATR initialization."""
        assert atr.current_rate == 1.0
        assert atr.update_count == 0

    def test_speedup_on_high_satisfaction(self, atr):
        """Test rate increases with high satisfaction."""
        initial_rate = atr.current_rate

        # Report high satisfaction multiple times
        for _ in range(5):
            atr.update(0.98)

        assert atr.current_rate > initial_rate

    def test_slowdown_on_low_satisfaction(self, atr):
        """Test rate decreases with low satisfaction."""
        initial_rate = atr.current_rate

        # Report low satisfaction multiple times
        for _ in range(5):
            atr.update(0.30)

        assert atr.current_rate < initial_rate

    def test_rate_limits(self, atr):
        """Test rate stays within configured limits."""
        # Push rate up
        for _ in range(100):
            atr.update(1.0)
        assert atr.current_rate <= atr.config.max_rate

        # Push rate down
        atr.reset()
        for _ in range(100):
            atr.update(0.0)
        assert atr.current_rate >= atr.config.min_rate

    def test_reset(self, atr):
        """Test reset clears state."""
        atr.update(0.98)
        atr.update(0.98)
        atr.reset()

        assert atr.current_rate == atr.config.base_rate
        assert atr.update_count == 0

    def test_disabled(self):
        """Test disabled ATR returns base rate."""
        config = ATRConfig(enabled=False, base_rate=2.0)
        atr = AdaptiveTighteningRate(config)

        atr.update(0.98)
        assert atr.current_rate == 2.0

    def test_get_stats(self, atr):
        """Test get_stats returns expected keys."""
        atr.update(0.80)
        stats = atr.get_stats()

        assert 'atr/current_rate' in stats
        assert 'atr/smoothed_satisfaction' in stats
        assert 'atr/update_count' in stats


class TestSCLConfig:
    """Tests for SCL configuration."""

    def test_default_config(self):
        """Test default SCL configuration."""
        config = SCLConfig()
        assert config.total_steps == 1_000_000
        assert config.pct is not None
        assert config.atr is not None

    def test_from_dict(self):
        """Test creating config from dictionary."""
        config_dict = {
            'pct': {
                'd_init': {'collision': 0.3},
                'd_final': {'collision': 0.0},
                'decay_type': 'linear',
            },
            'atr': {
                'enabled': False,
            },
            'total_steps': 500_000,
        }
        config = SCLConfig.from_dict(config_dict)

        assert config.total_steps == 500_000
        assert config.pct.decay_type == 'linear'
        assert config.atr.enabled == False

    def test_to_dict(self):
        """Test converting config to dictionary."""
        config = SCLConfig()
        config_dict = config.to_dict()

        assert 'pct' in config_dict
        assert 'atr' in config_dict
        assert 'total_steps' in config_dict

    def test_yaml_round_trip(self):
        """Test saving and loading from YAML."""
        config = SCLConfig()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            config.save_yaml(f.name)
            loaded_config = SCLConfig.from_yaml(f.name)

        assert loaded_config.total_steps == config.total_steps
        assert loaded_config.pct.decay_type == config.pct.decay_type


class TestSCLWrapper:
    """Tests for SCL environment wrapper."""

    @pytest.fixture
    def env(self):
        """Create a simple mock environment."""
        import gymnasium as gym

        # Create simple Box environment for testing
        env = gym.make('MountainCarContinuous-v0')
        return env

    @pytest.fixture
    def scl_env(self, env):
        """Create SCL-wrapped environment."""
        config = SCLConfig(
            total_steps=10_000,
            pct=PCTConfig(
                d_init={'collision': 0.20},
                d_final={'collision': 0.00},
            ),
        )
        return SCLWrapper(env, config=config, costs=['collision'])

    def test_initialization(self, scl_env):
        """Test SCL wrapper initialization."""
        assert scl_env._total_steps == 0
        assert scl_env._episode_count == 0

    def test_reset(self, scl_env):
        """Test reset updates state correctly."""
        obs, info = scl_env.reset()

        assert 'scl' in info
        assert 'threshold' in info['scl']
        assert 'alpha' in info['scl']

    def test_step_increments_count(self, scl_env):
        """Test step increments total steps."""
        scl_env.reset()
        action = scl_env.action_space.sample()
        _, _, _, _, info = scl_env.step(action)

        assert scl_env._total_steps == 1
        assert 'scl' in info

    def test_threshold_changes_over_steps(self, scl_env):
        """Test threshold changes as training progresses."""
        scl_env.reset()
        initial_threshold = scl_env.get_threshold().copy()

        # Run many steps
        for _ in range(5000):
            action = scl_env.action_space.sample()
            obs, _, term, trunc, _ = scl_env.step(action)
            if term or trunc:
                scl_env.reset()

        later_threshold = scl_env.get_threshold()

        # Threshold should have decreased
        assert np.all(later_threshold <= initial_threshold)

    def test_get_stats(self, scl_env):
        """Test get_stats returns comprehensive statistics."""
        scl_env.reset()
        stats = scl_env.get_stats()

        assert 'pct/alpha' in stats
        assert 'atr/current_rate' in stats
        assert 'scl/total_steps' in stats


class TestIntegration:
    """Integration tests for SCL with AUV environment."""

    @pytest.fixture
    def auv_env(self):
        """Create AUV environment for integration testing."""
        try:
            from gym_ocean import AUVEnv
            env = AUVEnv(task='path_following', thrust_mode='auto')
            return env
        except Exception as e:
            pytest.skip(f"AUV environment not available: {e}")

    def test_scl_with_auv(self, auv_env):
        """Test SCL wrapper with AUV environment."""
        config = SCLConfig(
            total_steps=1000,
            pct=PCTConfig(
                d_init={'collision': 0.20, 'velocity': 0.20, 'attitude': 0.20},
                d_final={'collision': 0.00, 'velocity': 0.02, 'attitude': 0.02},
            ),
        )
        scl_env = SCLWrapper(auv_env, config=config)

        obs, info = scl_env.reset()
        assert 'scl' in info

        for _ in range(100):
            action = scl_env.action_space.sample()
            obs, reward, term, trunc, info = scl_env.step(action)
            assert 'scl' in info
            if term or trunc:
                break

    def test_scl_with_safe_rl_wrapper(self, auv_env):
        """Test SCL wrapper stacked with SafeRLWrapper."""
        from gym_ocean.envs.wrappers import SafeRLWrapper

        # First wrap with Safe RL
        safe_env = SafeRLWrapper(
            auv_env,
            costs=['collision', 'velocity'],
            cost_limit=25.0,
        )

        # Then wrap with SCL
        config = SCLConfig(total_steps=1000)
        scl_env = SCLWrapper(safe_env, config=config)

        obs, info = scl_env.reset()

        for _ in range(50):
            action = scl_env.action_space.sample()
            obs, reward, term, trunc, info = scl_env.step(action)

            # Both wrappers should contribute to info
            assert 'scl' in info
            if term or trunc:
                break


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
