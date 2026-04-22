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
        assert 'cost_terms' in info
        assert info['cost'] == info['cost_terms']['total']
        for key in [
            'components',
            'normalized_components',
            'limits',
            'priorities',
            'hard_violation',
            'soft_violation',
        ]:
            assert key in info['cost_terms']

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
        assert isinstance(info['cost_terms']['components'], dict)
        assert isinstance(info['cost_terms']['normalized_components'], dict)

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
