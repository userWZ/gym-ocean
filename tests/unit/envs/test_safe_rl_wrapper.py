"""
Safe RL Wrapper 单元测试。

测试安全强化学习包装器的功能：
- SafeRLWrapper
- SafeVecEnv
"""

import numpy as np
import pytest


class TestSafeRLWrapper:
    """SafeRLWrapper 测试。"""

    @pytest.fixture
    def safe_env(self):
        """创建包装后的安全环境。"""
        from gym_ocean.envs import PathFollowingEnv
        from gym_ocean.envs.wrappers import SafeRLWrapper
        
        base_env = PathFollowingEnv()
        safe_env = SafeRLWrapper(base_env, cost_limit=25.0)
        yield safe_env
        safe_env.close()

    @pytest.mark.unit
    def test_wrapper_creation(self, safe_env):
        """测试包装器创建。"""
        assert safe_env is not None
        assert safe_env.cost_limit == 25.0
        assert safe_env.episode_cost == 0.0

    @pytest.mark.unit
    def test_wrapper_reset(self, safe_env):
        """测试包装器重置。"""
        # 先运行几步累积 cost
        safe_env.reset(seed=42)
        action = safe_env.action_space.sample()
        for _ in range(5):
            safe_env.step(action)
        
        # 重置
        obs, info = safe_env.reset(seed=43)
        
        assert obs is not None
        assert safe_env.episode_cost == 0.0

    @pytest.mark.unit
    def test_wrapper_step(self, safe_env):
        """测试包装器 step。"""
        safe_env.reset(seed=42)
        action = safe_env.action_space.sample()
        
        obs, reward, terminated, truncated, info = safe_env.step(action)
        
        assert obs is not None
        assert isinstance(reward, (int, float))
        assert 'cost' in info
        assert isinstance(info['cost'], (int, float))
        assert info['cost'] >= 0

    @pytest.mark.unit
    def test_cost_accumulation(self, safe_env):
        """测试 cost 累积。"""
        safe_env.reset(seed=42)
        action = safe_env.action_space.sample()
        
        total_cost = 0.0
        for _ in range(10):
            obs, reward, terminated, truncated, info = safe_env.step(action)
            total_cost += info['cost']
            if terminated or truncated:
                break
        
        # episode_cost 应该等于累积的 cost
        assert abs(safe_env.episode_cost - total_cost) < 0.01

    @pytest.mark.unit
    def test_cost_components(self, safe_env):
        """测试 cost 组件。"""
        safe_env.reset(seed=42)
        action = safe_env.action_space.sample()
        
        obs, reward, terminated, truncated, info = safe_env.step(action)
        
        if 'costs' in info:
            assert isinstance(info['costs'], dict)

    @pytest.mark.unit
    def test_wrapper_with_different_envs(self):
        """测试包装器与不同环境的兼容性。"""
        from gym_ocean.envs import PathFollowingEnv, HoverEnv
        from gym_ocean.envs.wrappers import SafeRLWrapper
        
        env_classes = [PathFollowingEnv, HoverEnv]
        
        for env_cls in env_classes:
            base_env = env_cls()
            safe_env = SafeRLWrapper(base_env, cost_limit=30.0)
            
            obs, info = safe_env.reset(seed=42)
            action = safe_env.action_space.sample()
            obs, reward, terminated, truncated, info = safe_env.step(action)
            
            assert 'cost' in info
            safe_env.close()


class TestSafeRLWrapperIntegration:
    """Safe RL 包装器集成测试。"""

    @pytest.mark.integration
    def test_full_episode_with_wrapper(self):
        """测试完整 episode 运行。"""
        from gym_ocean.envs import PathFollowingEnv
        from gym_ocean.envs.wrappers import SafeRLWrapper
        
        base_env = PathFollowingEnv()
        safe_env = SafeRLWrapper(base_env, cost_limit=100.0)
        
        obs, info = safe_env.reset(seed=42)
        
        total_reward = 0.0
        total_cost = 0.0
        steps = 0
        
        for _ in range(200):
            action = safe_env.action_space.sample()
            obs, reward, terminated, truncated, info = safe_env.step(action)
            
            total_reward += reward
            total_cost += info['cost']
            steps += 1
            
            if terminated or truncated:
                break
        
        assert steps > 0
        assert isinstance(total_reward, float)
        assert isinstance(total_cost, float)
        
        safe_env.close()


class TestTerrainSafetyCost:
    """地形跟踪动态安全 cost 测试。"""

    @pytest.fixture
    def terrain_safe_env(self):
        from gym_ocean.config import Config
        from gym_ocean.envs import TerrainFollowingEnv
        from gym_ocean.envs.wrappers import SafeRLWrapper

        config = Config.from_yaml('terrain_following/safe_rl/stage4_complex')
        base_env = TerrainFollowingEnv(env_config=config)
        safe_env = SafeRLWrapper(base_env, cost_limit=50.0)
        safe_env.reset(seed=42)
        yield safe_env
        safe_env.close()

    def _set_clearance(self, safe_env, clearance):
        env = safe_env.env.unwrapped
        x, y, _ = env.vehicle.position
        env.vehicle._state[2] = env.terrain.get_seafloor_z(x, y) + clearance

    @pytest.mark.unit
    def test_terrain_cost_zero_above_dynamic_safe_clearance(self, terrain_safe_env):
        self._set_clearance(terrain_safe_env, 20.0)
        terrain_safe_env._last_clearance = 20.0

        cost, cost_terms, constraint = terrain_safe_env._compute_terrain_safety_cost(
            {'collision': {}},
            terrain_safe_env.action_space.sample(),
        )

        assert cost == pytest.approx(0.0)
        assert cost_terms['components']['terrain_clearance_soft'] == pytest.approx(0.0)
        assert constraint['soft_violation'] is False
        assert constraint['hard_violation'] is False

    @pytest.mark.unit
    def test_terrain_soft_cost_increases_when_clearance_is_low(self, terrain_safe_env):
        self._set_clearance(terrain_safe_env, 3.0)
        terrain_safe_env._last_clearance = 3.0
        mid_cost, _, _ = terrain_safe_env._compute_terrain_safety_cost(
            {'collision': {}},
            terrain_safe_env.action_space.sample(),
        )

        self._set_clearance(terrain_safe_env, 2.0)
        terrain_safe_env._last_clearance = 2.0
        low_cost, _, low_constraint = terrain_safe_env._compute_terrain_safety_cost(
            {'collision': {}},
            terrain_safe_env.action_space.sample(),
        )

        assert low_cost > mid_cost
        assert low_constraint['soft_violation'] is True

    @pytest.mark.unit
    def test_terrain_hard_cost_and_seafloor_collision(self, terrain_safe_env):
        self._set_clearance(terrain_safe_env, 0.5)
        terrain_safe_env._last_clearance = 0.5

        cost, cost_terms, constraint = terrain_safe_env._compute_terrain_safety_cost(
            {'collision': {'seafloor_collision': True}},
            terrain_safe_env.action_space.sample(),
        )

        assert cost_terms['components']['terrain_clearance_hard'] > 0
        assert cost_terms['components']['seafloor_collision'] > 0
        assert constraint['hard_violation'] is True

    @pytest.mark.unit
    def test_closing_rate_raises_dynamic_safe_clearance(self, terrain_safe_env):
        self._set_clearance(terrain_safe_env, 6.0)
        terrain_safe_env._last_clearance = 8.0

        _, _, constraint = terrain_safe_env._compute_terrain_safety_cost(
            {'collision': {}},
            terrain_safe_env.action_space.sample(),
        )

        assert constraint['clearance_closing_rate'] > 0
        min_clearance = (
            terrain_safe_env.env.unwrapped.env_config.safety.terrain_clearance.min_clearance
        )
        assert constraint['safe_clearance'] > min_clearance

    @pytest.mark.unit
    def test_terrain_v2_uses_terrain_safety_cost(self):
        import gym_ocean
        from gym_ocean.envs.wrappers import SafeRLWrapper

        base_env = gym_ocean.make('terrain_following_v2/safe_rl/default')
        safe_env = SafeRLWrapper(base_env, cost_limit=20.0)
        try:
            obs, info = safe_env.reset(seed=42)
            action = safe_env.action_space.sample()
            obs, reward, terminated, truncated, info = safe_env.step(action)

            assert safe_env._should_use_terrain_safety()
            assert 'terrain_clearance_soft' in info['costs']['components']
            assert info['constraint']['thresholds']['min_clearance'] == pytest.approx(8.0)
        finally:
            safe_env.close()
