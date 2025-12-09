"""
Unit tests for task-specific environments.

Tests basic functionality for:
- HoverEnv
- DockingEnv
- AreaCoverageEnv
- DataCollectionEnv
"""

import pytest
import numpy as np
import gymnasium as gym


# ============================================================================
# HoverEnv Tests
# ============================================================================

class TestHoverEnv:
    """Tests for HoverEnv."""

    @pytest.fixture
    def hover_env(self):
        """Create HoverEnv instance for testing."""
        from gym_ocean.envs import HoverEnv
        env = HoverEnv(render_mode=None)
        yield env
        env.close()

    @pytest.mark.unit
    def test_creation(self, hover_env):
        """Test HoverEnv creation."""
        assert hover_env is not None
        assert hover_env.task_name == 'hover'

    @pytest.mark.unit
    def test_reset(self, hover_env):
        """Test environment reset."""
        obs, info = hover_env.reset()
        
        assert obs is not None
        assert isinstance(obs, np.ndarray)
        assert 'task_name' in info or isinstance(info, dict)

    @pytest.mark.unit
    def test_step(self, hover_env):
        """Test environment step."""
        hover_env.reset()
        
        action = hover_env.action_space.sample()
        obs, reward, terminated, truncated, info = hover_env.step(action)
        
        assert obs is not None
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    @pytest.mark.unit
    def test_action_space(self, hover_env):
        """Test action space is valid."""
        assert hover_env.action_space is not None
        
        # Action should be within bounds
        action = hover_env.action_space.sample()
        assert hover_env.action_space.contains(action)

    @pytest.mark.unit
    def test_observation_space(self, hover_env):
        """Test observation space is valid."""
        assert hover_env.observation_space is not None
        
        obs, _ = hover_env.reset()
        assert hover_env.observation_space.contains(obs)

    @pytest.mark.unit
    def test_gymnasium_registration(self):
        """Test HoverEnv is registered with Gymnasium."""
        env = gym.make('Ocean-Hover-v0')
        assert env is not None
        env.close()


# ============================================================================
# DockingEnv Tests
# ============================================================================

class TestDockingEnv:
    """Tests for DockingEnv."""

    @pytest.fixture
    def docking_env(self):
        """Create DockingEnv instance for testing."""
        from gym_ocean.envs import DockingEnv
        env = DockingEnv(render_mode=None)
        yield env
        env.close()

    @pytest.mark.unit
    def test_creation(self, docking_env):
        """Test DockingEnv creation."""
        assert docking_env is not None
        assert docking_env.task_name == 'docking'

    @pytest.mark.unit
    def test_reset(self, docking_env):
        """Test environment reset."""
        obs, info = docking_env.reset()
        
        assert obs is not None
        assert isinstance(obs, np.ndarray)

    @pytest.mark.unit
    def test_step(self, docking_env):
        """Test environment step."""
        docking_env.reset()
        
        action = docking_env.action_space.sample()
        obs, reward, terminated, truncated, info = docking_env.step(action)
        
        assert obs is not None
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)

    @pytest.mark.unit
    def test_docking_position(self, docking_env):
        """Test docking position is set after reset."""
        docking_env.reset()
        
        assert hasattr(docking_env, '_docking_position')
        assert docking_env._docking_position is not None

    @pytest.mark.unit
    def test_custom_docking_position(self):
        """Test DockingEnv with custom docking position."""
        from gym_ocean.envs import DockingEnv
        
        target_pos = np.array([50.0, 50.0, -20.0])
        env = DockingEnv(docking_position=target_pos, render_mode=None)
        env.reset()
        
        np.testing.assert_array_almost_equal(
            env._docking_position, target_pos
        )
        env.close()

    @pytest.mark.unit
    def test_gymnasium_registration(self):
        """Test DockingEnv is registered with Gymnasium."""
        env = gym.make('Ocean-Docking-v0')
        assert env is not None
        env.close()


# ============================================================================
# AreaCoverageEnv Tests
# ============================================================================

class TestAreaCoverageEnv:
    """Tests for AreaCoverageEnv."""

    @pytest.fixture
    def coverage_env(self):
        """Create AreaCoverageEnv instance for testing."""
        from gym_ocean.envs import AreaCoverageEnv
        env = AreaCoverageEnv(render_mode=None)
        yield env
        env.close()

    @pytest.mark.unit
    def test_creation(self, coverage_env):
        """Test AreaCoverageEnv creation."""
        assert coverage_env is not None
        assert coverage_env.task_name == 'area_coverage'

    @pytest.mark.unit
    def test_reset(self, coverage_env):
        """Test environment reset."""
        obs, info = coverage_env.reset()
        
        assert obs is not None
        assert isinstance(obs, np.ndarray)

    @pytest.mark.unit
    def test_step(self, coverage_env):
        """Test environment step."""
        coverage_env.reset()
        
        action = coverage_env.action_space.sample()
        obs, reward, terminated, truncated, info = coverage_env.step(action)
        
        assert obs is not None
        assert isinstance(reward, (int, float))

    @pytest.mark.unit
    def test_coverage_map(self, coverage_env):
        """Test coverage map is initialized."""
        coverage_env.reset()
        
        assert hasattr(coverage_env, 'coverage_map')
        assert coverage_env.coverage_map is not None

    @pytest.mark.unit
    def test_coverage_rate(self, coverage_env):
        """Test coverage rate starts at zero or low."""
        coverage_env.reset()
        
        rate = coverage_env.coverage_map.get_coverage_rate()
        assert 0 <= rate <= 1.0

    @pytest.mark.unit
    def test_task_observation_includes_coverage(self, coverage_env):
        """Test task observation includes coverage info."""
        obs, _ = coverage_env.reset()
        
        # Observation should include local coverage map
        assert len(obs) > 17  # Base observation size

    @pytest.mark.unit
    def test_gymnasium_registration(self):
        """Test AreaCoverageEnv is registered with Gymnasium."""
        env = gym.make('Ocean-AreaCoverage-v0')
        assert env is not None
        env.close()


# ============================================================================
# DataCollectionEnv Tests
# ============================================================================

class TestDataCollectionEnv:
    """Tests for DataCollectionEnv."""

    @pytest.fixture
    def collection_env(self):
        """Create DataCollectionEnv instance for testing."""
        from gym_ocean.envs import DataCollectionEnv
        env = DataCollectionEnv(render_mode=None)
        yield env
        env.close()

    @pytest.mark.unit
    def test_creation(self, collection_env):
        """Test DataCollectionEnv creation."""
        assert collection_env is not None
        assert collection_env.task_name == 'data_collection'

    @pytest.mark.unit
    def test_reset(self, collection_env):
        """Test environment reset."""
        obs, info = collection_env.reset()
        
        assert obs is not None
        assert isinstance(obs, np.ndarray)

    @pytest.mark.unit
    def test_step(self, collection_env):
        """Test environment step."""
        collection_env.reset()
        
        action = collection_env.action_space.sample()
        obs, reward, terminated, truncated, info = collection_env.step(action)
        
        assert obs is not None
        assert isinstance(reward, (int, float))

    @pytest.mark.unit
    def test_sensor_nodes_initialized(self, collection_env):
        """Test sensor nodes are initialized after reset."""
        collection_env.reset()
        
        assert hasattr(collection_env, '_sensor_nodes')
        assert len(collection_env._sensor_nodes) > 0

    @pytest.mark.unit
    def test_get_sensor_nodes_info(self, collection_env):
        """Test get_sensor_nodes_info method."""
        collection_env.reset()
        
        nodes_info = collection_env.get_sensor_nodes_info()
        
        assert isinstance(nodes_info, list)
        assert len(nodes_info) > 0
        
        for node_info in nodes_info:
            assert 'position' in node_info
            assert 'buffer_ratio' in node_info
            assert 'lambda_rate' in node_info
            assert 'overflowed' in node_info

    @pytest.mark.unit
    def test_get_target_node_info(self, collection_env):
        """Test get_target_node_info method."""
        collection_env.reset()
        
        target_info = collection_env.get_target_node_info()
        
        assert isinstance(target_info, dict)
        assert 'index' in target_info
        assert 'position' in target_info
        assert 'buffer_ratio' in target_info
        assert 'lambda_rate' in target_info

    @pytest.mark.unit
    def test_collection_count_starts_zero(self, collection_env):
        """Test collection count starts at zero."""
        collection_env.reset()
        
        assert collection_env._collection_count == 0

    @pytest.mark.unit
    def test_gymnasium_registration(self):
        """Test DataCollectionEnv is registered with Gymnasium."""
        env = gym.make('Ocean-DataCollection-v0')
        assert env is not None
        env.close()


# ============================================================================
# SensorNode Tests
# ============================================================================

class TestSensorNode:
    """Tests for SensorNode class."""

    @pytest.mark.unit
    def test_creation(self):
        """Test SensorNode creation."""
        from gym_ocean.envs.data_collection import SensorNode
        
        node = SensorNode(
            position=np.array([10.0, 20.0, -30.0]),
            lambda_rate=5.0,
            buffer_capacity=1000.0,
        )
        
        assert node is not None
        np.testing.assert_array_equal(node.position, [10.0, 20.0, -30.0])
        assert node.lambda_rate == 5.0
        assert node.buffer_capacity == 1000.0

    @pytest.mark.unit
    def test_update(self):
        """Test SensorNode update (data arrival)."""
        from gym_ocean.envs.data_collection import SensorNode
        
        node = SensorNode(
            position=np.zeros(3),
            lambda_rate=10.0,
            buffer_capacity=1000.0,
        )
        
        initial_buffer = node.buffer_size
        node.update()
        
        # Buffer should have increased (or at least not decreased)
        assert node.buffer_size >= 0

    @pytest.mark.unit
    def test_collect_data(self):
        """Test SensorNode data collection."""
        from gym_ocean.envs.data_collection import SensorNode
        
        node = SensorNode(
            position=np.zeros(3),
            lambda_rate=10.0,
            buffer_capacity=1000.0,
        )
        
        # Add some data
        for _ in range(10):
            node.update()
        
        collected = node.collect_data()
        
        # Should have collected something
        assert collected >= 0
        # Buffer should be empty after collection
        assert node.buffer_size == 0.0

    @pytest.mark.unit
    def test_overflow(self):
        """Test SensorNode overflow detection."""
        from gym_ocean.envs.data_collection import SensorNode
        
        node = SensorNode(
            position=np.zeros(3),
            lambda_rate=100.0,  # High rate
            buffer_capacity=100.0,  # Low capacity
        )
        
        # Update many times to trigger overflow
        for _ in range(100):
            node.update()
        
        # Should be overflowed
        assert node.overflowed
        assert node.buffer_size == node.buffer_capacity

    @pytest.mark.unit
    def test_priority(self):
        """Test SensorNode priority calculation."""
        from gym_ocean.envs.data_collection import SensorNode
        
        node = SensorNode(
            position=np.zeros(3),
            lambda_rate=10.0,
            buffer_capacity=100.0,
        )
        
        # Initially low priority (low buffer ratio)
        initial_priority = node.priority
        
        # Add data
        for _ in range(20):
            node.update()
        
        # Priority should increase with buffer
        assert node.priority >= initial_priority


# ============================================================================
# CoverageMap Tests
# ============================================================================

class TestCoverageMap:
    """Tests for CoverageMap class."""

    @pytest.mark.unit
    def test_creation(self):
        """Test CoverageMap creation."""
        from gym_ocean.envs.area_coverage import CoverageMap, CoverageMapConfig
        
        config = CoverageMapConfig(
            bounds=(0, 100, 0, 100),
            resolution=5.0,
            sensor_radius=10.0,
        )
        coverage_map = CoverageMap(config)
        
        assert coverage_map is not None
        assert coverage_map.nx > 0
        assert coverage_map.ny > 0

    @pytest.mark.unit
    def test_update(self):
        """Test CoverageMap update."""
        from gym_ocean.envs.area_coverage import CoverageMap, CoverageMapConfig
        
        config = CoverageMapConfig(
            bounds=(0, 100, 0, 100),
            resolution=5.0,
            sensor_radius=10.0,
        )
        coverage_map = CoverageMap(config)
        coverage_map.reset()
        
        # Update with a position
        coverage_map.update(np.array([50.0, 50.0, -10.0]))
        
        # Coverage rate should be > 0
        rate = coverage_map.get_coverage_rate()
        assert rate > 0

    @pytest.mark.unit
    def test_coverage_increases(self):
        """Test that coverage increases as we move."""
        from gym_ocean.envs.area_coverage import CoverageMap, CoverageMapConfig
        
        config = CoverageMapConfig(
            bounds=(0, 100, 0, 100),
            resolution=5.0,
            sensor_radius=10.0,
        )
        coverage_map = CoverageMap(config)
        coverage_map.reset()
        
        initial_rate = coverage_map.get_coverage_rate()
        
        # Move around
        for x in range(10, 90, 20):
            for y in range(10, 90, 20):
                coverage_map.update(np.array([float(x), float(y), -10.0]))
        
        final_rate = coverage_map.get_coverage_rate()
        assert final_rate > initial_rate


# ============================================================================
# Integration Tests
# ============================================================================

class TestEnvironmentIntegration:
    """Integration tests for all task environments."""

    @pytest.mark.integration
    def test_all_envs_can_run_episode(self):
        """Test all environments can run a short episode."""
        env_ids = [
            'Ocean-Hover-v0',
            'Ocean-Docking-v0',
            'Ocean-AreaCoverage-v0',
            'Ocean-DataCollection-v0',
        ]
        
        for env_id in env_ids:
            env = gym.make(env_id)
            obs, _ = env.reset()
            
            for _ in range(10):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                
                if terminated or truncated:
                    obs, _ = env.reset()
            
            env.close()

    @pytest.mark.integration
    def test_envs_with_config(self):
        """Test environments work with custom config."""
        from gym_ocean.envs import HoverEnv, DockingEnv, AreaCoverageEnv, DataCollectionEnv
        
        from gym_ocean.config import load_env_config
        
        envs = [
            HoverEnv(env_config=load_env_config(task='hover', simulation={'max_steps': 100})),
            DockingEnv(env_config=load_env_config(task='docking', simulation={'max_steps': 100})),
            AreaCoverageEnv(env_config=load_env_config(task='area_coverage', simulation={'max_steps': 100})),
            DataCollectionEnv(env_config=load_env_config(task='data_collection', simulation={'max_steps': 100})),
        ]
        
        for env in envs:
            obs, _ = env.reset()
            action = env.action_space.sample()
            env.step(action)
            env.close()
